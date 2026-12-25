from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from engine.config import Settings
from engine.inference.embedder import OnnxEmbedder
from engine.inference.reranker import OnnxReranker
from engine.ingestion.schemas import Chunk
from engine.retrieval.bm25 import BM25Index
from engine.retrieval.fusion import reciprocal_rank_fusion
from engine.retrieval.schemas import (
    FusedHit,
    RetrievalMode,
    RetrievalResult,
    RetrievedChunk,
    SearchHit,
    StageTimings,
    load_chunks_by_id,
)
from engine.retrieval.vector_store import FaissVectorStore


class QueryEmbedder(Protocol):
    def encode_query(self, query: str) -> NDArray[np.float32]: ...


class DocumentReranker(Protocol):
    def score(
        self,
        query: str,
        documents: Sequence[str],
        batch_size: int = 16,
    ) -> NDArray[np.float32]: ...


class HybridRetriever:
    def __init__(
        self,
        bm25_index: BM25Index,
        vector_store: FaissVectorStore,
        embedder: QueryEmbedder,
        chunks_by_id: Mapping[str, Chunk],
        reranker: DocumentReranker | None = None,
        bm25_top_k: int = 20,
        vector_top_k: int = 20,
        rrf_k: int = 60,
        rrf_candidates: int = 20,
        rerank_top_k: int = 5,
        bm25_weight: float = 1.0,
        vector_weight: float = 1.0,
    ) -> None:
        self._bm25 = bm25_index
        self._vector_store = vector_store
        self._embedder = embedder
        self._chunks_by_id = chunks_by_id
        self._reranker = reranker
        self._bm25_top_k = bm25_top_k
        self._vector_top_k = vector_top_k
        self._rrf_k = rrf_k
        self._rrf_candidates = rrf_candidates
        self._rerank_top_k = rerank_top_k
        self._bm25_weight = bm25_weight
        self._vector_weight = vector_weight

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        load_reranker: bool = True,
    ) -> HybridRetriever:
        index_dir = settings.paths.index_dir
        chunks_path = settings.paths.processed_data_dir / "chunks.jsonl"
        inf = settings.inference
        ret = settings.retrieval

        bm25 = BM25Index.load(index_dir)
        vector_store = FaissVectorStore.load(index_dir)
        chunks_by_id = load_chunks_by_id(chunks_path)

        embedder = OnnxEmbedder(
            model_dir=inf.embedder_onnx_dir,
            model_filename=inf.embedder_model_file,
            max_length=inf.max_length,
            pooling=inf.embedder_pooling,
            query_prefix=inf.embedder_query_prefix,
            intra_op_num_threads=inf.intra_op_num_threads,
        )

        reranker: OnnxReranker | None = None
        if load_reranker:
            reranker = OnnxReranker(
                model_dir=inf.reranker_onnx_dir,
                model_filename=inf.reranker_model_file,
                max_length=inf.max_length,
                intra_op_num_threads=inf.intra_op_num_threads,
            )

        return cls(
            bm25_index=bm25,
            vector_store=vector_store,
            embedder=embedder,
            chunks_by_id=chunks_by_id,
            reranker=reranker,
            bm25_top_k=ret.bm25_top_k,
            vector_top_k=ret.vector_top_k,
            rrf_k=ret.rrf_k,
            rrf_candidates=ret.rrf_candidates,
            rerank_top_k=ret.rerank_top_k,
            bm25_weight=ret.bm25_weight,
            vector_weight=ret.vector_weight,
        )

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int | None = None,
    ) -> RetrievalResult:
        cleaned = query.strip()
        final_k = top_k if top_k is not None else self._rerank_top_k
        t_total = time.perf_counter()

        if not cleaned or final_k <= 0:
            return RetrievalResult(
                query=query,
                mode=mode,
                candidate_count=0,
                hits=[],
                timings=StageTimings(),
            )

        if mode == "hybrid_rerank" and self._reranker is None:
            raise ValueError("Reranker is not loaded; cannot run 'hybrid_rerank' mode")

        bm25_ms = 0.0
        embed_ms = 0.0
        vector_ms = 0.0
        fusion_ms = 0.0
        rerank_ms = 0.0

        bm25_hits: list[SearchHit] = []
        vector_hits: list[SearchHit] = []

        if mode in ("bm25", "hybrid", "hybrid_rerank"):
            t0 = time.perf_counter()
            k_bm25 = final_k if mode == "bm25" else max(self._bm25_top_k, final_k)
            bm25_hits = self._bm25.search(cleaned, top_k=k_bm25)
            bm25_ms = (time.perf_counter() - t0) * 1000.0

        if mode in ("vector", "hybrid", "hybrid_rerank"):
            t_emb = time.perf_counter()
            q_vec = self._embedder.encode_query(cleaned)
            embed_ms = (time.perf_counter() - t_emb) * 1000.0

            t_vec = time.perf_counter()
            k_vec = final_k if mode == "vector" else max(self._vector_top_k, final_k)
            vector_hits = self._vector_store.search(q_vec, top_k=k_vec)
            vector_ms = (time.perf_counter() - t_vec) * 1000.0

        hits: list[RetrievedChunk] = []
        candidate_count = 0

        if mode == "bm25":
            candidate_count = len(bm25_hits)
            hits = self._hydrate_single_source(bm25_hits[:final_k], is_bm25=True)
        elif mode == "vector":
            candidate_count = len(vector_hits)
            hits = self._hydrate_single_source(vector_hits[:final_k], is_bm25=False)
        else:
            t_fuse = time.perf_counter()
            cand_limit = max(self._rrf_candidates, final_k) if mode == "hybrid_rerank" else final_k
            fused = reciprocal_rank_fusion(
                bm25_hits=bm25_hits,
                vector_hits=vector_hits,
                k=self._rrf_k,
                bm25_weight=self._bm25_weight,
                vector_weight=self._vector_weight,
                top_k=cand_limit,
            )
            fusion_ms = (time.perf_counter() - t_fuse) * 1000.0

            valid_fused = [f for f in fused if f.chunk_id in self._chunks_by_id]
            candidate_count = len(valid_fused)

            if mode == "hybrid":
                hits = self._hydrate_fused(valid_fused[:final_k])
            else:
                t_rr = time.perf_counter()
                hits = self._rerank_candidates(cleaned, valid_fused, final_k)
                rerank_ms = (time.perf_counter() - t_rr) * 1000.0

        total_ms = (time.perf_counter() - t_total) * 1000.0
        timings = StageTimings(
            bm25_ms=round(bm25_ms, 2),
            embed_ms=round(embed_ms, 2),
            vector_ms=round(vector_ms, 2),
            fusion_ms=round(fusion_ms, 2),
            rerank_ms=round(rerank_ms, 2),
            total_ms=round(total_ms, 2),
        )
        return RetrievalResult(
            query=cleaned,
            mode=mode,
            candidate_count=candidate_count,
            hits=hits,
            timings=timings,
        )

    def _hydrate_single_source(
        self,
        raw_hits: Sequence[SearchHit],
        *,
        is_bm25: bool,
    ) -> list[RetrievedChunk]:
        results: list[RetrievedChunk] = []
        for hit in raw_hits:
            chunk = self._chunks_by_id.get(hit.chunk_id)
            if chunk is None:
                continue
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    final_rank=len(results) + 1,
                    final_score=hit.score,
                    bm25_rank=hit.rank if is_bm25 else None,
                    vector_rank=None if is_bm25 else hit.rank,
                )
            )
        return results

    def _hydrate_fused(self, fused_hits: Sequence[FusedHit]) -> list[RetrievedChunk]:
        results: list[RetrievedChunk] = []
        for item in fused_hits:
            chunk = self._chunks_by_id[item.chunk_id]
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    final_rank=len(results) + 1,
                    final_score=item.rrf_score,
                    bm25_rank=item.bm25_rank,
                    vector_rank=item.vector_rank,
                    rrf_score=item.rrf_score,
                )
            )
        return results

    def _rerank_candidates(
        self,
        query: str,
        fused_hits: Sequence[FusedHit],
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not fused_hits or self._reranker is None:
            return []

        docs = [self._chunks_by_id[item.chunk_id].text for item in fused_hits]
        scores = self._reranker.score(query, docs)
        scored_pairs = list(zip(fused_hits, scores.tolist(), strict=True))
        scored_pairs.sort(key=lambda pair: (-float(pair[1]), pair[0].rank, pair[0].chunk_id))

        results: list[RetrievedChunk] = []
        for rank, (item, rr_score) in enumerate(scored_pairs[:top_k], start=1):
            score_val = float(rr_score)
            results.append(
                RetrievedChunk(
                    chunk=self._chunks_by_id[item.chunk_id],
                    final_rank=rank,
                    final_score=score_val,
                    bm25_rank=item.bm25_rank,
                    vector_rank=item.vector_rank,
                    rrf_score=item.rrf_score,
                    rerank_score=score_val,
                )
            )
        return results
