from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from numpy.typing import NDArray

from engine.retrieval.schemas import SearchHit


class FaissVectorStore:
    def __init__(
        self,
        dim: int,
        index: Any | None = None,
        chunk_ids: list[str] | None = None,
    ) -> None:
        if dim <= 0:
            raise ValueError("Embedding dimension must be positive")

        self.dim = dim
        self._index: Any = index if index is not None else faiss.IndexFlatIP(dim)
        self._chunk_ids: list[str] = list(chunk_ids) if chunk_ids is not None else []

        if int(self._index.d) != self.dim:
            raise ValueError(
                f"FAISS index dimension {self._index.d} does not match expected {self.dim}"
            )
        if int(self._index.ntotal) != len(self._chunk_ids):
            raise ValueError(
                f"FAISS vector count ({self._index.ntotal}) != chunk_ids ({len(self._chunk_ids)})"
            )

    @property
    def size(self) -> int:
        return len(self._chunk_ids)

    def add(self, chunk_ids: Sequence[str], vectors: NDArray[np.float32]) -> None:
        if len(chunk_ids) == 0:
            return
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"Expected vectors shape (N, {self.dim}), got {vectors.shape}")
        if vectors.shape[0] != len(chunk_ids):
            raise ValueError(
                f"Vector count ({vectors.shape[0]}) != chunk_ids count ({len(chunk_ids)})"
            )

        contiguous = np.ascontiguousarray(vectors, dtype=np.float32)
        self._index.add(contiguous)
        self._chunk_ids.extend(chunk_ids)

    def search(
        self,
        query_vector: NDArray[np.float32],
        top_k: int = 10,
    ) -> list[SearchHit]:
        if self.size == 0 or top_k <= 0:
            return []

        query_2d = np.ascontiguousarray(query_vector.reshape(1, -1), dtype=np.float32)
        if query_2d.shape[1] != self.dim:
            raise ValueError(f"Expected query vector dim {self.dim}, got {query_2d.shape[1]}")

        k = min(top_k, self.size)
        raw_scores, raw_indices = self._index.search(query_2d, k)

        hits: list[SearchHit] = []
        for idx_val, score_val in zip(raw_indices[0], raw_scores[0], strict=True):
            idx = int(idx_val)
            if idx < 0 or idx >= self.size:
                continue
            hits.append(
                SearchHit(
                    chunk_id=self._chunk_ids[idx],
                    score=float(score_val),
                    rank=len(hits) + 1,
                    source="vector",
                )
            )
        return hits

    def save(self, index_dir: Path) -> tuple[Path, Path]:
        index_dir.mkdir(parents=True, exist_ok=True)
        faiss_path = index_dir / "faiss.index"
        meta_path = index_dir / "vector_meta.json"

        faiss.write_index(self._index, str(faiss_path))
        meta_payload = {"dim": self.dim, "chunk_ids": self._chunk_ids}
        meta_path.write_text(json.dumps(meta_payload, ensure_ascii=False), encoding="utf-8")
        return faiss_path, meta_path

    @classmethod
    def load(cls, index_dir: Path) -> FaissVectorStore:
        faiss_path = index_dir / "faiss.index"
        meta_path = index_dir / "vector_meta.json"
        if not faiss_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"FAISS artifacts missing in {index_dir} (need faiss.index & vector_meta.json)"
            )

        index = faiss.read_index(str(faiss_path))
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        dim = int(raw["dim"])
        chunk_ids = [str(cid) for cid in raw["chunk_ids"]]
        return cls(dim=dim, index=index, chunk_ids=chunk_ids)
