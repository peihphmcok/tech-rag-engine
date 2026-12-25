from __future__ import annotations

from collections.abc import Sequence

from engine.retrieval.schemas import FusedHit, SearchHit


def reciprocal_rank_fusion(
    bm25_hits: Sequence[SearchHit],
    vector_hits: Sequence[SearchHit],
    k: int = 60,
    bm25_weight: float = 1.0,
    vector_weight: float = 1.0,
    top_k: int = 20,
) -> list[FusedHit]:
    """Merge BM25 and vector hits using Reciprocal Rank Fusion with deterministic tie-breaking."""
    if k <= 0:
        raise ValueError("rrf_k must be strictly positive")
    if top_k <= 0:
        return []

    scores: dict[str, float] = {}
    bm25_info: dict[str, tuple[int, float]] = {}
    vector_info: dict[str, tuple[int, float]] = {}

    for hit in bm25_hits:
        if hit.chunk_id not in bm25_info:
            bm25_info[hit.chunk_id] = (hit.rank, hit.score)
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + bm25_weight / (k + hit.rank)

    for hit in vector_hits:
        if hit.chunk_id not in vector_info:
            vector_info[hit.chunk_id] = (hit.rank, hit.score)
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + vector_weight / (k + hit.rank)

    if not scores:
        return []

    def sort_key(chunk_id: str) -> tuple[float, int, str]:
        ranks: list[int] = []
        if chunk_id in bm25_info:
            ranks.append(bm25_info[chunk_id][0])
        if chunk_id in vector_info:
            ranks.append(vector_info[chunk_id][0])
        best_rank = min(ranks)
        return (-scores[chunk_id], best_rank, chunk_id)

    ordered_ids = sorted(scores.keys(), key=sort_key)[:top_k]

    fused: list[FusedHit] = []
    for rank, cid in enumerate(ordered_ids, start=1):
        b_rank, b_score = bm25_info.get(cid, (None, None))
        v_rank, v_score = vector_info.get(cid, (None, None))
        fused.append(
            FusedHit(
                chunk_id=cid,
                rrf_score=float(scores[cid]),
                rank=rank,
                bm25_rank=b_rank,
                bm25_score=b_score,
                vector_rank=v_rank,
                vector_score=v_score,
            )
        )
    return fused
