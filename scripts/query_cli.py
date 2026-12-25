from __future__ import annotations

import argparse

from engine.config import get_settings
from engine.retrieval.hybrid import HybridRetriever
from engine.retrieval.schemas import RetrievalMode
from engine.telemetry.logging import set_request_id, setup_logging

_DEFAULT_QUERIES = [
    "How do I validate query parameters with Query() in FastAPI?",
    "How does dependency injection work for sharing database sessions?",
    "How do I return a custom HTTP status code or raise HTTPException?",
]


def _fmt_rank(rank: int | None) -> str:
    return f"#{rank}" if rank is not None else "-"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare retrieval modes on tech-rag-engine.")
    parser.add_argument("--query", "-q", type=str, default=None, help="Single query to run")
    parser.add_argument("--top-k", "-k", type=int, default=3, help="Results to display per mode")
    args = parser.parse_args()

    settings = get_settings()
    setup_logging(settings.log_level)
    set_request_id("query-cli")

    retriever = HybridRetriever.from_settings(settings, load_reranker=True)
    queries = [args.query] if args.query else _DEFAULT_QUERIES
    modes: list[RetrievalMode] = ["bm25", "vector", "hybrid", "hybrid_rerank"]

    for query in queries:
        print("=" * 92)
        print(f"QUERY: {query}")
        for mode in modes:
            res = retriever.retrieve(query, mode=mode, top_k=args.top_k)
            t = res.timings
            print(
                f"\n  [{mode.upper():13s}] total={t.total_ms:.1f}ms "
                f"(bm25={t.bm25_ms:.1f}, emb={t.embed_ms:.1f}, vec={t.vector_ms:.1f}, "
                f"rrf={t.fusion_ms:.1f}, rerank={t.rerank_ms:.1f}) | cands={res.candidate_count}"
            )
            for item in res.hits:
                c = item.chunk
                print(
                    f"    #{item.final_rank} score={item.final_score:7.4f} "
                    f"(bm25={_fmt_rank(item.bm25_rank):>3s}, vec={_fmt_rank(item.vector_rank):>3s})"
                    f" | {c.source_path} :: {c.section_path[:65]}"
                )


if __name__ == "__main__":
    main()
