from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from tokenizers import Tokenizer

from engine.inference.embedder import _create_cpu_session


def sigmoid(logits: NDArray[np.float32]) -> NDArray[np.float32]:
    clipped = np.clip(logits, -50.0, 50.0)
    return np.asarray(1.0 / (1.0 + np.exp(-clipped)), dtype=np.float32)


class OnnxReranker:
    def __init__(
        self,
        model_dir: Path,
        model_filename: str = "model_int8.onnx",
        max_length: int = 512,
        intra_op_num_threads: int = 4,
    ) -> None:
        tokenizer_path = model_dir / "tokenizer.json"
        if not tokenizer_path.exists():
            raise FileNotFoundError(f"Tokenizer artifact not found: {tokenizer_path}")

        self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
        pad_id = self._tokenizer.token_to_id("[PAD]") or 0
        self._tokenizer.enable_truncation(max_length=max_length)
        self._tokenizer.enable_padding(pad_id=pad_id, pad_token="[PAD]")

        self._session = _create_cpu_session(model_dir / model_filename, intra_op_num_threads)
        self._input_names = {inp.name for inp in self._session.get_inputs()}

    def score(
        self,
        query: str,
        documents: Sequence[str],
        batch_size: int = 16,
    ) -> NDArray[np.float32]:
        if not documents:
            return np.empty((0,), dtype=np.float32)

        all_scores: list[NDArray[np.float32]] = []
        for start in range(0, len(documents), batch_size):
            batch_docs = documents[start : start + batch_size]
            pairs = [(query, doc) for doc in batch_docs]
            encodings = self._tokenizer.encode_batch(pairs)

            input_ids = np.asarray([e.ids for e in encodings], dtype=np.int64)
            attention_mask = np.asarray([e.attention_mask for e in encodings], dtype=np.int64)
            token_type_ids = np.asarray([e.type_ids for e in encodings], dtype=np.int64)

            feeds: dict[str, NDArray[np.int64]] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if "token_type_ids" in self._input_names:
                feeds["token_type_ids"] = token_type_ids

            raw_outputs = self._session.run(None, feeds)
            logits = np.asarray(raw_outputs[0], dtype=np.float32).reshape(-1)
            all_scores.append(logits)

        return np.concatenate(all_scores).astype(np.float32, copy=False)

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        top_k: int = 5,
        batch_size: int = 16,
    ) -> list[tuple[int, float]]:
        scores = self.score(query, documents, batch_size=batch_size)
        if scores.size == 0:
            return []
        ranked_indices = np.argsort(-scores)[:top_k]
        return [(int(idx), float(scores[idx])) for idx in ranked_indices]
