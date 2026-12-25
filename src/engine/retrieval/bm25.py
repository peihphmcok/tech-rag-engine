from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from engine.ingestion.schemas import Chunk
from engine.retrieval.schemas import SearchHit

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")


def tokenize_technical(text: str) -> list[str]:
    """Tokenize technical text, keeping both original identifiers and split sub-tokens."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        lowered = raw.lower()
        tokens.append(lowered)

        # Split snake_case (e.g., chunk_overlap -> chunk, overlap)
        if "_" in lowered:
            parts = [p for p in lowered.split("_") if p]
            if len(parts) > 1:
                tokens.extend(parts)

        # Split camelCase / PascalCase (e.g., BaseModel -> base, model)
        camel_split = _CAMEL_RE.sub(r"\1 \2", raw).lower().split()
        if len(camel_split) > 1:
            tokens.extend(camel_split)

    return tokens


class BM25Index:
    def __init__(
        self,
        chunk_ids: list[str],
        doc_lens: list[int],
        inverted_index: dict[str, list[tuple[int, int]]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if len(chunk_ids) != len(doc_lens):
            raise ValueError("chunk_ids and doc_lens must have identical length")

        self._chunk_ids = chunk_ids
        self._doc_lens = doc_lens
        self._inverted_index = inverted_index
        self.k1 = k1
        self.b = b
        self.doc_count = len(chunk_ids)
        self.avg_doc_len = sum(doc_lens) / self.doc_count if self.doc_count > 0 else 0.0

        self._idf: dict[str, float] = {}
        for term, postings in inverted_index.items():
            df = len(postings)
            self._idf[term] = math.log((self.doc_count - df + 0.5) / (df + 0.5) + 1.0)

    @classmethod
    def build(
        cls,
        chunks: Sequence[Chunk],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> BM25Index:
        chunk_ids: list[str] = []
        doc_lens: list[int] = []
        inverted_index: dict[str, list[tuple[int, int]]] = {}

        for doc_idx, chunk in enumerate(chunks):
            tokens = tokenize_technical(chunk.text)
            chunk_ids.append(chunk.chunk_id)
            doc_lens.append(len(tokens))

            term_freqs = Counter(tokens)
            for term, tf in term_freqs.items():
                inverted_index.setdefault(term, []).append((doc_idx, tf))

        return cls(
            chunk_ids=chunk_ids,
            doc_lens=doc_lens,
            inverted_index=inverted_index,
            k1=k1,
            b=b,
        )

    def search(self, query: str, top_k: int = 10) -> list[SearchHit]:
        if self.doc_count == 0 or top_k <= 0:
            return []

        query_tokens = tokenize_technical(query)
        if not query_tokens or self.avg_doc_len <= 0.0:
            return []

        scores: dict[int, float] = {}
        for term in query_tokens:
            postings = self._inverted_index.get(term)
            if not postings:
                continue
            idf = self._idf[term]
            for doc_idx, tf in postings:
                doc_len = self._doc_lens[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_doc_len))
                scores[doc_idx] = scores.get(doc_idx, 0.0) + idf * ((tf * (self.k1 + 1.0)) / denom)

        if not scores:
            return []

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
        return [
            SearchHit(
                chunk_id=self._chunk_ids[doc_idx],
                score=float(score),
                rank=rank,
                source="bm25",
            )
            for rank, (doc_idx, score) in enumerate(ranked, start=1)
        ]

    def save(self, index_dir: Path) -> Path:
        index_dir.mkdir(parents=True, exist_ok=True)
        path = index_dir / "bm25_index.json"
        payload = {
            "k1": self.k1,
            "b": self.b,
            "chunk_ids": self._chunk_ids,
            "doc_lens": self._doc_lens,
            "inverted_index": {
                term: [[doc_idx, tf] for doc_idx, tf in postings]
                for term, postings in self._inverted_index.items()
            },
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, index_dir: Path) -> BM25Index:
        path = index_dir / "bm25_index.json"
        if not path.exists():
            raise FileNotFoundError(f"BM25 index not found: {path}")

        raw = json.loads(path.read_text(encoding="utf-8"))
        chunk_ids = [str(cid) for cid in raw["chunk_ids"]]
        doc_lens = [int(length) for length in raw["doc_lens"]]
        inverted_index: dict[str, list[tuple[int, int]]] = {
            str(term): [(int(pair[0]), int(pair[1])) for pair in postings]
            for term, postings in raw["inverted_index"].items()
        }
        return cls(
            chunk_ids=chunk_ids,
            doc_lens=doc_lens,
            inverted_index=inverted_index,
            k1=float(raw["k1"]),
            b=float(raw["b"]),
        )
