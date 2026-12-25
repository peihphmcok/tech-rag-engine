# tech-rag-engine

Production-ready hybrid RAG engine (no black-box wrappers) built on CPU: ONNX INT8 inference, BM25 + FAISS hybrid retrieval, RRF fusion, cross-encoder reranking, strict JSON generation, automated evals, and FastAPI serving.

---

## Daily Progress Log

### Day 0 — 20/12/2026 (Setup & Artifacts)
- Initialized repository (`b0894b1`), installed `uv` and `git`, and locked dependencies in `uv.lock` (`d8b5015`).
- Prepared raw corpus in `data/raw/` (43 FastAPI Markdown documentation files).
- Downloaded local models into `models/`:
  - Embedder: `bge-small-en-v1.5`
  - Reranker: `ms-marco-MiniLM-L-6-v2`

### Day 1 — 21/12/2026 (Core Foundation)
- Set up `src/engine/` package layout (`ingestion`, `inference`, `retrieval`, `generation`, `evaluation`, `api`, `telemetry`).
- Configured `pyproject.toml` with `uv_build`, `ruff`, `mypy` (`strict = true`), `pytest`, and `pyrefly`.
- Built `src/engine/config.py` (`pydantic-settings`): `PathsConfig`, `RetrievalConfig`, `LLMConfig`, nested `.env` overrides (`env_nested_delimiter="__"`), `SecretStr` for `api_key`, cross-field validators, and cached singleton `get_settings()`.
- Built `src/engine/telemetry/logging.py`: structured JSON logging with `ContextVar`-scoped `request_id` (thread- and async-safe).
- Added unit tests: `tests/test_config.py`, `tests/test_logging.py`.

### Day 2 — 22/12/2026 (Ingestion Pipeline)
- Defined Pydantic validation schemas in `src/engine/ingestion/schemas.py` (`RawDocument`, `Chunk`, `IngestionManifest`).
- Built `src/engine/ingestion/loader.py` to load Markdown files, reject empty/invalid files, and compute SHA-256 hashes.
- Built `src/engine/ingestion/chunker.py`: heading-aware Markdown chunker preserving fenced code blocks, overlap, and metadata (`section_path`, `chunk_id`, `content_hash`).
- Added CLI `scripts/ingest.py` producing `data/processed/chunks.jsonl` and `data/processed/manifest.json`.
- Added unit tests: `tests/test_ingestion.py`.
- **Ingestion output (`data/processed/manifest.json`):** 43/43 valid files, `chunk_size=512`, `chunk_overlap=64`, **1,061 chunks** (**2 deduplicated**).

### Day 3 — 23/12/2026 (ONNX Export, INT8 Quantization & CPU Benchmarks)
- Added `InferenceConfig` to `src/engine/config.py` and the `export` dependency group (`torch`, `transformers`, `onnx`, `psutil`) in `pyproject.toml`.
- Built `scripts/export_onnx.py`: FP32 ONNX export → pre-processing → dynamic INT8 quantization (`QUInt8` for `MatMul`/`Gemm`).
- Built pure `onnxruntime` wrappers (no high-level wrappers):
  - `src/engine/inference/embedder.py` (`OnnxEmbedder`, `pool_embeddings`, `l2_normalize`)
  - `src/engine/inference/reranker.py` (`OnnxReranker`, `sigmoid`)
- Added `scripts/benchmark_onnx.py` and recorded results in `docs/BENCHMARKS.md`.
- Added unit tests: `tests/test_inference.py` (**13/13 tests pass**; `ruff`, `mypy`, and `pyrefly` clean).
- **Benchmark summary (`INFERENCE__INTRA_OP_NUM_THREADS=8`, see [docs/BENCHMARKS.md](docs/BENCHMARKS.md)):**
  - **Embedder** (`bge-small-en-v1.5`, batch 32 chunks):
    - PyTorch FP32: `254.6 MB` | P50 `992.9 ms` | P95 `1029.5 ms`
    - ONNX FP32: `126.9 MB` | P50 `896.7 ms` | P95 `943.0 ms` (`1.11x`, cosine mean `1.0000`)
    - ONNX INT8: `66.2 MB` | P50 `649.2 ms` | P95 `674.6 ms` (`1.53x`, cosine mean `0.9890`, min `0.9806`)
  - **Reranker** (`ms-marco-MiniLM-L-6-v2`, 20 pairs):
    - PyTorch FP32: `173.4 MB` | P50 `336.7 ms` | P95 `355.4 ms` | Top-5 `5/5`
    - ONNX FP32: `86.8 MB` | P50 `302.9 ms` | P95 `314.1 ms` (`1.11x`, Top-5 `5/5`)
    - ONNX INT8: `56.0 MB` | P50 `211.6 ms` | P95 `235.2 ms` (`1.59x`, max abs err `0.4191`, Top-5 `5/5`)

### Day 4 — 24/12/2026 (BM25 & FAISS Vector Indexing)
- Added `SearchHit` and `IndexManifest` schemas in `src/engine/retrieval/schemas.py`.
- Implemented `src/engine/retrieval/bm25.py` with `tokenize_technical()` (splits `snake_case` and `camelCase`/`PascalCase` while keeping original tokens) and JSON save/load.
- Built `src/engine/retrieval/vector_store.py` wrapping `faiss.IndexFlatIP` on L2-normalized vectors with persisted metadata.
- Added CLI `scripts/build_index.py` to build both BM25 and FAISS indexes and run side-by-side query checks.
- Added unit tests: `tests/test_retrieval.py`.

### Day 5 — 25/12/2026 (RRF Fusion & Cross-Encoder Reranking)
- Extended `src/engine/retrieval/schemas.py` with `FusedHit`, `StageTimings`, `RetrievedChunk`, `RetrievalResult`, and `RetrievalMode`.
- Implemented hand-written Reciprocal Rank Fusion (`k=60`) in `src/engine/retrieval/fusion.py` with deterministic tie-breaking (`-rrf_score`, `best_rank`, `chunk_id`).
- Built `src/engine/retrieval/hybrid.py` (`HybridRetriever`) connecting BM25 + FAISS vector search → RRF fusion → ONNX INT8 cross-encoder reranking with per-stage latency timings and `bm25`/`vector`/`hybrid`/`hybrid_rerank` modes.
- Added CLI `scripts/query_cli.py` to compare retrieval modes and rankings side by side.
- Added unit tests: `tests/test_hybrid.py`.
