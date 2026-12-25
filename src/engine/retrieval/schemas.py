from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from engine.ingestion.schemas import Chunk

RetrievalMode = Literal["bm25", "vector", "hybrid", "hybrid_rerank"]


class SearchHit(BaseModel):
    chunk_id: str = Field(..., min_length=1)
    score: float
    rank: int = Field(..., ge=1)
    source: Literal["bm25", "vector", "hybrid"]


class IndexManifest(BaseModel):
    created_at: str = Field(default_factory=lambda: datetime.now(tz=UTC).isoformat())
    chunks_path: str
    total_chunks: int = Field(..., ge=0)
    embedding_dim: int = Field(..., ge=1)
    embedder_model: str
    bm25_k1: float
    bm25_b: float
    indexing_seconds: float = Field(..., ge=0.0)


def load_chunks_list(chunks_path: Path) -> list[Chunk]:
    if not chunks_path.exists():
        raise FileNotFoundError(
            f"Chunks file not found at {chunks_path}. Run scripts/ingest.py first."
        )
    chunks: list[Chunk] = []
    with chunks_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                chunks.append(Chunk.model_validate_json(line))
    return chunks


def load_chunks_by_id(chunks_path: Path) -> dict[str, Chunk]:
    return {chunk.chunk_id: chunk for chunk in load_chunks_list(chunks_path)}


class FusedHit(BaseModel):
    chunk_id: str = Field(..., min_length=1)
    rrf_score: float = Field(..., ge=0.0)
    rank: int = Field(..., ge=1)
    bm25_rank: int | None = Field(default=None, ge=1)
    bm25_score: float | None = None
    vector_rank: int | None = Field(default=None, ge=1)
    vector_score: float | None = None


class RetrievedChunk(BaseModel):
    chunk: Chunk
    final_rank: int = Field(..., ge=1)
    final_score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


class StageTimings(BaseModel):
    bm25_ms: float = 0.0
    embed_ms: float = 0.0
    vector_ms: float = 0.0
    fusion_ms: float = 0.0
    rerank_ms: float = 0.0
    total_ms: float = 0.0


class RetrievalResult(BaseModel):
    query: str
    mode: RetrievalMode
    candidate_count: int = Field(..., ge=0)
    hits: list[RetrievedChunk]
    timings: StageTimings
