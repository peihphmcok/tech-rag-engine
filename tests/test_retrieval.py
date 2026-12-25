from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from engine.ingestion.loader import compute_sha256
from engine.ingestion.schemas import Chunk
from engine.retrieval.bm25 import BM25Index, tokenize_technical
from engine.retrieval.vector_store import FaissVectorStore


def _make_chunk(doc_id: str, idx: int, text: str) -> Chunk:
    content_hash = compute_sha256(text)
    chunk_id = compute_sha256(f"{doc_id}:{idx}:{content_hash}")[:16]
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        source_path=f"{doc_id}.md",
        section_path="Guide",
        chunk_index=idx,
        text=text,
        char_count=len(text),
        content_hash=content_hash,
    )


def test_technical_tokenizer_preserves_identifiers_and_subtokens() -> None:
    tokens = tokenize_technical("Set chunk_overlap in RetrievalConfig using HTTP_422.")
    assert "chunk_overlap" in tokens
    assert "chunk" in tokens
    assert "overlap" in tokens
    assert "retrievalconfig" in tokens
    assert "retrieval" in tokens
    assert "config" in tokens
    assert "http_422" in tokens


def test_bm25_ranks_exact_technical_match_first_and_roundtrips(tmp_path: Path) -> None:
    chunks = [
        _make_chunk("doc1", 0, "FastAPI uses Query() to validate URL query parameters."),
        _make_chunk("doc2", 1, "Docker Compose starts multi-container services cleanly."),
        _make_chunk("doc3", 2, "Pydantic BaseSettings loads env vars with HTTP_422 errors."),
    ]
    index = BM25Index.build(chunks)
    hits = index.search("HTTP_422 BaseSettings", top_k=2)

    assert len(hits) >= 1
    assert hits[0].chunk_id == chunks[2].chunk_id
    assert hits[0].source == "bm25"
    assert hits[0].rank == 1

    index.save(tmp_path)
    reloaded = BM25Index.load(tmp_path)
    reloaded_hits = reloaded.search("HTTP_422 BaseSettings", top_k=2)
    assert reloaded_hits == hits


def test_bm25_handles_empty_and_unmatched_queries() -> None:
    chunks = [_make_chunk("doc1", 0, "FastAPI async endpoints.")]
    index = BM25Index.build(chunks)
    assert index.search("", top_k=5) == []
    assert index.search("nonexistent_token_xyz", top_k=5) == []
    assert index.search("FastAPI", top_k=0) == []


def test_faiss_vector_store_cosine_ranking_and_persistence(tmp_path: Path) -> None:
    store = FaissVectorStore(dim=3)
    ids = ["chunk_a", "chunk_b", "chunk_c"]
    vecs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.6, 0.8, 0.0],
        ],
        dtype=np.float32,
    )
    store.add(ids, vecs)

    query = np.array([0.8, 0.6, 0.0], dtype=np.float32)
    hits = store.search(query, top_k=2)

    assert len(hits) == 2
    assert hits[0].chunk_id == "chunk_c"
    assert hits[0].score == pytest.approx(0.96, abs=1e-5)
    assert hits[1].chunk_id == "chunk_a"
    assert hits[1].score == pytest.approx(0.80, abs=1e-5)
    assert hits[0].source == "vector"

    store.save(tmp_path)
    reloaded = FaissVectorStore.load(tmp_path)
    assert reloaded.size == 3
    reloaded_hits = reloaded.search(query, top_k=2)
    assert [h.chunk_id for h in reloaded_hits] == ["chunk_c", "chunk_a"]


def test_faiss_vector_store_validates_dimension_mismatch() -> None:
    store = FaissVectorStore(dim=4)
    bad_vecs = np.ones((2, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="Expected vectors shape"):
        store.add(["a", "b"], bad_vecs)
