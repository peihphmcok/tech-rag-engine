from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
from numpy.typing import NDArray

from engine.ingestion.loader import compute_sha256
from engine.ingestion.schemas import Chunk
from engine.retrieval.bm25 import BM25Index
from engine.retrieval.fusion import reciprocal_rank_fusion
from engine.retrieval.hybrid import HybridRetriever
from engine.retrieval.schemas import SearchHit
from engine.retrieval.vector_store import FaissVectorStore


def _make_chunk(doc_id: str, idx: int, text: str) -> Chunk:
    content_hash = compute_sha256(text)
    chunk_id = compute_sha256(f"{doc_id}:{idx}:{content_hash}")[:16]
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        source_path=f"{doc_id}.md",
        section_path="Section",
        chunk_index=idx,
        text=text,
        char_count=len(text),
        content_hash=content_hash,
    )


class _StubEmbedder:
    def encode_query(self, query: str) -> NDArray[np.float32]:
        if "session" in query.lower():
            return np.array([0.0, 1.0, 0.0], dtype=np.float32)
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)


class _StubReranker:
    """Assign the highest score to documents containing the word 'yield'."""

    def score(
        self,
        query: str,
        documents: Sequence[str],
        batch_size: int = 16,
    ) -> NDArray[np.float32]:
        del query, batch_size
        return np.asarray(
            [10.0 if "yield" in doc.lower() else 1.0 for doc in documents],
            dtype=np.float32,
        )


def test_rrf_boosts_documents_present_in_both_lists() -> None:
    bm25_hits = [
        SearchHit(chunk_id="only_bm25", score=15.0, rank=1, source="bm25"),
        SearchHit(chunk_id="both", score=12.0, rank=2, source="bm25"),
    ]
    vector_hits = [
        SearchHit(chunk_id="only_vec", score=0.95, rank=1, source="vector"),
        SearchHit(chunk_id="both", score=0.90, rank=2, source="vector"),
    ]

    fused = reciprocal_rank_fusion(bm25_hits, vector_hits, k=60, top_k=3)
    assert [h.chunk_id for h in fused] == ["both", "only_bm25", "only_vec"]
    assert fused[0].bm25_rank == 2
    assert fused[0].vector_rank == 2
    assert fused[0].rrf_score == pytest.approx(2.0 / 62.0, abs=1e-9)


def test_rrf_tie_breaking_is_deterministic_and_deduplicates() -> None:
    bm25_hits = [
        SearchHit(chunk_id="cid_b", score=10.0, rank=1, source="bm25"),
        SearchHit(chunk_id="cid_b", score=5.0, rank=2, source="bm25"),
    ]
    vector_hits = [
        SearchHit(chunk_id="cid_a", score=0.9, rank=1, source="vector"),
    ]

    fused = reciprocal_rank_fusion(bm25_hits, vector_hits, k=60, top_k=5)
    assert len(fused) == 2
    # Equal score (1/61) and equal best_rank (1) -> tie-break lexicographically by chunk_id
    assert [h.chunk_id for h in fused] == ["cid_a", "cid_b"]


def test_hybrid_retriever_modes_and_reranker_reordering() -> None:
    chunks = [
        _make_chunk("kw", 0, "Dependency injection shares concurrency limit between routes."),
        _make_chunk("sem", 1, "Database session lifecycle is managed via dependencies with yield."),
        _make_chunk("other", 2, "Docker builds layers from a Dockerfile."),
    ]
    bm25 = BM25Index.build(chunks)
    store = FaissVectorStore(dim=3)
    store.add(
        [c.chunk_id for c in chunks],
        np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        ),
    )

    retriever = HybridRetriever(
        bm25_index=bm25,
        vector_store=store,
        embedder=_StubEmbedder(),
        chunks_by_id={c.chunk_id: c for c in chunks},
        reranker=_StubReranker(),
        bm25_top_k=3,
        vector_top_k=3,
        rrf_candidates=3,
        rerank_top_k=2,
    )

    res_bm25 = retriever.retrieve("dependency shares routes", mode="bm25", top_k=2)
    assert res_bm25.hits[0].chunk.doc_id == "kw"
    assert res_bm25.timings.rerank_ms == 0.0

    res_vec = retriever.retrieve("database session", mode="vector", top_k=2)
    assert res_vec.hits[0].chunk.doc_id == "sem"

    res_hybrid = retriever.retrieve("dependency session", mode="hybrid", top_k=2)
    assert len(res_hybrid.hits) == 2
    assert all(h.rrf_score is not None for h in res_hybrid.hits)

    res_reranked = retriever.retrieve("dependency session", mode="hybrid_rerank", top_k=2)
    assert res_reranked.hits[0].chunk.doc_id == "sem"
    assert res_reranked.hits[0].rerank_score == pytest.approx(10.0)
    assert res_reranked.hits[0].final_rank == 1


def test_hybrid_rerank_without_reranker_raises() -> None:
    chunks = [_make_chunk("doc", 0, "FastAPI query parameters.")]
    retriever = HybridRetriever(
        bm25_index=BM25Index.build(chunks),
        vector_store=FaissVectorStore(dim=3),
        embedder=_StubEmbedder(),
        chunks_by_id={c.chunk_id: c for c in chunks},
        reranker=None,
    )
    with pytest.raises(ValueError, match="Reranker is not loaded"):
        retriever.retrieve("FastAPI", mode="hybrid_rerank")
