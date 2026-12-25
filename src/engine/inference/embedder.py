from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray
from tokenizers import Tokenizer


def pool_embeddings(
    last_hidden_state: NDArray[np.float32],
    attention_mask: NDArray[np.int64],
    pooling: Literal["cls", "mean"] = "cls",
) -> NDArray[np.float32]:
    if pooling == "cls":
        return np.asarray(last_hidden_state[:, 0, :], dtype=np.float32)

    mask = attention_mask[:, :, np.newaxis].astype(np.float32)
    summed = np.sum(last_hidden_state * mask, axis=1)
    counts = np.clip(np.sum(mask, axis=1), a_min=1e-9, a_max=None)
    return np.asarray(summed / counts, dtype=np.float32)


def l2_normalize(vectors: NDArray[np.float32]) -> NDArray[np.float32]:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.asarray(vectors / np.maximum(norms, 1e-12), dtype=np.float32)


def _create_cpu_session(model_path: Path, intra_op_num_threads: int) -> ort.InferenceSession:
    if not model_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = intra_op_num_threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


class OnnxEmbedder:
    def __init__(
        self,
        model_dir: Path,
        model_filename: str = "model_int8.onnx",
        max_length: int = 512,
        pooling: Literal["cls", "mean"] = "cls",
        query_prefix: str = "Represent this sentence for searching relevant passages: ",
        intra_op_num_threads: int = 4,
    ) -> None:
        tokenizer_path = model_dir / "tokenizer.json"
        if not tokenizer_path.exists():
            raise FileNotFoundError(f"Tokenizer artifact not found: {tokenizer_path}")

        self._pooling: Literal["cls", "mean"] = pooling
        self._query_prefix = query_prefix

        self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
        pad_id = self._tokenizer.token_to_id("[PAD]") or 0
        self._tokenizer.enable_truncation(max_length=max_length)
        self._tokenizer.enable_padding(pad_id=pad_id, pad_token="[PAD]")

        self._session = _create_cpu_session(model_dir / model_filename, intra_op_num_threads)
        self._input_names = {inp.name for inp in self._session.get_inputs()}
        out_shape = self._session.get_outputs()[0].shape
        self.embedding_dim: int = out_shape[-1] if isinstance(out_shape[-1], int) else 384

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> NDArray[np.float32]:
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        batches: list[NDArray[np.float32]] = []
        for start in range(0, len(texts), batch_size):
            batch_texts = list(texts[start : start + batch_size])
            encodings = self._tokenizer.encode_batch(batch_texts)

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
            hidden = np.asarray(raw_outputs[0], dtype=np.float32)
            pooled = pool_embeddings(hidden, attention_mask, pooling=self._pooling)
            batches.append(l2_normalize(pooled))

        return np.vstack(batches).astype(np.float32, copy=False)

    def encode_query(self, query: str) -> NDArray[np.float32]:
        prefixed = f"{self._query_prefix}{query}" if self._query_prefix else query
        return np.asarray(self.encode([prefixed], batch_size=1)[0], dtype=np.float32)
