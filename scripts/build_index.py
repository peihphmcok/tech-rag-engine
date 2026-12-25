from __future__ import annotations

import json
import time

from engine.config import get_settings
from engine.inference.embedder import OnnxEmbedder
from engine.retrieval.bm25 import BM25Index
from engine.retrieval.schemas import IndexManifest, load_chunks_list
from engine.retrieval.vector_store import FaissVectorStore
from engine.telemetry.logging import get_logger, set_request_id, setup_logging


def build_all_indexes() -> IndexManifest:
    settings = get_settings()
    setup_logging(settings.log_level)
    set_request_id("build-index")
    logger = get_logger("engine.indexing")

    chunks_path = settings.paths.processed_data_dir / "chunks.jsonl"
    index_dir = settings.paths.index_dir
    index_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    chunks = load_chunks_list(chunks_path)
    if not chunks:
        raise ValueError(f"No chunks found in {chunks_path}")

    # 1. Build & save BM25 inverted index
    t_bm25 = time.perf_counter()
    bm25 = BM25Index.build(
        chunks=chunks,
        k1=settings.retrieval.bm25_k1,
        b=settings.retrieval.bm25_b,
    )
    bm25.save(index_dir)
    bm25_ms = (time.perf_counter() - t_bm25) * 1000.0

    # 2. Encode all chunks with ONNX INT8 embedder & build FAISS IndexFlatIP
    inf = settings.inference
    embedder = OnnxEmbedder(
        model_dir=inf.embedder_onnx_dir,
        model_filename=inf.embedder_model_file,
        max_length=inf.max_length,
        pooling=inf.embedder_pooling,
        query_prefix=inf.embedder_query_prefix,
        intra_op_num_threads=inf.intra_op_num_threads,
    )

    t_emb = time.perf_counter()
    texts = [chunk.text for chunk in chunks]
    vectors = embedder.encode(texts, batch_size=inf.batch_size)
    emb_seconds = time.perf_counter() - t_emb

    vector_store = FaissVectorStore(dim=embedder.embedding_dim)
    vector_store.add([chunk.chunk_id for chunk in chunks], vectors)
    vector_store.save(index_dir)

    total_seconds = time.perf_counter() - t_start
    manifest = IndexManifest(
        chunks_path=chunks_path.as_posix(),
        total_chunks=len(chunks),
        embedding_dim=embedder.embedding_dim,
        embedder_model=f"{inf.embedder_onnx_dir.name}/{inf.embedder_model_file}",
        bm25_k1=settings.retrieval.bm25_k1,
        bm25_b=settings.retrieval.bm25_b,
        indexing_seconds=round(total_seconds, 3),
    )

    manifest_path = index_dir / "index_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest.model_dump(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    logger.info(
        "indexes built successfully",
        extra={
            "total_chunks": manifest.total_chunks,
            "bm25_build_ms": round(bm25_ms, 2),
            "embed_seconds": round(emb_seconds, 2),
            "chunks_per_sec": round(len(chunks) / max(emb_seconds, 1e-6), 2),
            "index_dir": index_dir.as_posix(),
        },
    )

    # 3. Quick side-by-side sanity check: BM25 vs Vector Search
    chunks_by_id = {c.chunk_id: c for c in chunks}
    sample_queries = [
        "How do I validate query parameters with Query() in FastAPI?",
        "How does dependency injection work for sharing database sessions?",
    ]
    for query in sample_queries:
        t0 = time.perf_counter()
        bm25_hits = bm25.search(query, top_k=3)
        bm25_q_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        q_vec = embedder.encode_query(query)
        vec_hits = vector_store.search(q_vec, top_k=3)
        vec_q_ms = (time.perf_counter() - t1) * 1000.0

        print(f"\nQuery: {query}")
        print(f"  [BM25   | {bm25_q_ms:.2f} ms]")
        for hit in bm25_hits:
            ch = chunks_by_id[hit.chunk_id]
            print(f"    #{hit.rank} ({hit.score:.3f}) {ch.source_path} :: {ch.section_path}")
        print(f"  [Vector | {vec_q_ms:.2f} ms]")
        for hit in vec_hits:
            ch = chunks_by_id[hit.chunk_id]
            print(f"    #{hit.rank} ({hit.score:.3f}) {ch.source_path} :: {ch.section_path}")

    return manifest


if __name__ == "__main__":
    build_all_indexes()
