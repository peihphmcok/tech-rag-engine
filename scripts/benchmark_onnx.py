from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import psutil
import torch
from numpy.typing import NDArray
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from engine.config import get_settings
from engine.inference.embedder import OnnxEmbedder, l2_normalize
from engine.inference.reranker import OnnxReranker


def _load_sample_texts(chunks_path: Path, limit: int = 32) -> list[str]:
    if not chunks_path.exists():
        raise FileNotFoundError(
            f"Processed chunks not found at {chunks_path}. Run scripts/ingest.py first."
        )
    texts: list[str] = []
    with chunks_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            texts.append(str(json.loads(line)["text"]))
            if len(texts) >= limit:
                break
    return texts


def _measure_latency_ms(
    fn: Callable[[], NDArray[np.float32]],
    warmup: int = 3,
    runs: int = 15,
) -> tuple[NDArray[np.float32], float, float]:
    out = fn()
    for _ in range(warmup - 1):
        out = fn()

    latencies: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        out = fn()
        latencies.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies, dtype=np.float64)
    return out, float(np.percentile(arr, 50)), float(np.percentile(arr, 95))


def _rss_mb() -> float:
    return float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)


def _model_size_mb(path: Path) -> float:
    if path.is_file():
        return path.stat().st_size / (1024.0 * 1024.0)
    total = sum(
        p.stat().st_size for p in path.glob("*") if p.suffix in {".safetensors", ".bin", ".onnx"}
    )
    return total / (1024.0 * 1024.0)


def main() -> None:
    settings = get_settings()
    threads = settings.inference.intra_op_num_threads
    torch.set_num_threads(threads)

    chunks_path = settings.paths.processed_data_dir / "chunks.jsonl"
    texts = _load_sample_texts(chunks_path, limit=32)
    rerank_docs = texts[:20]
    sample_query = (
        "How do I declare query parameters with default values and validation in FastAPI?"
    )

    # --- 1. EMBEDDER BENCHMARK (Batch 32 chunks) ---
    emb_pt_dir = settings.paths.models_dir / "bge-small-en-v1.5"
    emb_onnx_dir = settings.inference.embedder_onnx_dir

    pt_tok = AutoTokenizer.from_pretrained(emb_pt_dir)
    if pt_tok is None:
        raise RuntimeError(f"Failed to load tokenizer from {emb_pt_dir}")
    pt_emb = AutoModel.from_pretrained(emb_pt_dir).eval()

    def run_pt_embed() -> NDArray[np.float32]:
        enc = pt_tok(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
        with torch.inference_mode():
            out = pt_emb(**enc).last_hidden_state[:, 0, :].cpu().numpy().astype(np.float32)
        return l2_normalize(out)

    pt_vecs, pt_p50, pt_p95 = _measure_latency_ms(run_pt_embed)
    pt_rss = _rss_mb()

    ort_fp32 = OnnxEmbedder(
        emb_onnx_dir, model_filename="model_fp32.onnx", intra_op_num_threads=threads
    )
    fp32_vecs, fp32_p50, fp32_p95 = _measure_latency_ms(
        lambda: ort_fp32.encode(texts, batch_size=32)
    )

    ort_int8 = OnnxEmbedder(
        emb_onnx_dir, model_filename="model_int8.onnx", intra_op_num_threads=threads
    )
    int8_vecs, int8_p50, int8_p95 = _measure_latency_ms(
        lambda: ort_int8.encode(texts, batch_size=32)
    )

    cos_fp32 = np.sum(pt_vecs * fp32_vecs, axis=1)
    cos_int8 = np.sum(pt_vecs * int8_vecs, axis=1)

    print("\n### Day 3 Benchmark — Embedder (bge-small-en-v1.5, batch=32 chunks)")
    print("| Backend | Disk (MB) | P50 (ms) | P95 (ms) | Speedup vs PT | Mean / Min Cosine |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: |")
    print(
        f"| PyTorch FP32 | {_model_size_mb(emb_pt_dir):.1f} | {pt_p50:.1f} | {pt_p95:.1f} "
        f"| 1.00x | 1.0000 / 1.0000 |"
    )
    print(
        f"| ONNX FP32 | {_model_size_mb(emb_onnx_dir / 'model_fp32.onnx'):.1f} "
        f"| {fp32_p50:.1f} | {fp32_p95:.1f} | {pt_p50 / fp32_p50:.2f}x "
        f"| {float(cos_fp32.mean()):.4f} / {float(cos_fp32.min()):.4f} |"
    )
    print(
        f"| ONNX INT8 | {_model_size_mb(emb_onnx_dir / 'model_int8.onnx'):.1f} "
        f"| {int8_p50:.1f} | {int8_p95:.1f} | {pt_p50 / int8_p50:.2f}x "
        f"| {float(cos_int8.mean()):.4f} / {float(cos_int8.min()):.4f} |"
    )

    # --- 2. RERANKER BENCHMARK (20 query-doc pairs) ---
    rr_pt_dir = settings.paths.models_dir / "ms-marco-MiniLM-L-6-v2"
    rr_onnx_dir = settings.inference.reranker_onnx_dir

    rr_tok = AutoTokenizer.from_pretrained(rr_pt_dir)
    if rr_tok is None:
        raise RuntimeError(f"Failed to load tokenizer from {rr_pt_dir}")
    rr_pt = AutoModelForSequenceClassification.from_pretrained(rr_pt_dir).eval()

    def run_pt_rerank() -> NDArray[np.float32]:
        enc = rr_tok(
            [sample_query] * len(rerank_docs),
            rerank_docs,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        with torch.inference_mode():
            logits = rr_pt(**enc).logits.squeeze(-1).cpu().numpy().astype(np.float32)
        return np.asarray(logits, dtype=np.float32)

    rr_pt_scores, rr_pt_p50, rr_pt_p95 = _measure_latency_ms(run_pt_rerank)

    rr_fp32 = OnnxReranker(
        rr_onnx_dir, model_filename="model_fp32.onnx", intra_op_num_threads=threads
    )
    rr_fp32_scores, rr_fp32_p50, rr_fp32_p95 = _measure_latency_ms(
        lambda: rr_fp32.score(sample_query, rerank_docs, batch_size=20)
    )

    rr_int8 = OnnxReranker(
        rr_onnx_dir, model_filename="model_int8.onnx", intra_op_num_threads=threads
    )
    rr_int8_scores, rr_int8_p50, rr_int8_p95 = _measure_latency_ms(
        lambda: rr_int8.score(sample_query, rerank_docs, batch_size=20)
    )

    pt_top5 = set(np.argsort(-rr_pt_scores)[:5].tolist())
    fp32_top5_overlap = len(pt_top5 & set(np.argsort(-rr_fp32_scores)[:5].tolist()))
    int8_top5_overlap = len(pt_top5 & set(np.argsort(-rr_int8_scores)[:5].tolist()))

    print("\n### Day 3 Benchmark — Reranker (ms-marco-MiniLM-L-6-v2, 20 pairs)")
    print(
        "| Backend | Disk (MB) | P50 (ms) | P95 (ms) | Speedup vs PT | Max Abs Err | Top-5 Match |"
    )
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    print(
        f"| PyTorch FP32 | {_model_size_mb(rr_pt_dir):.1f} | {rr_pt_p50:.1f} | {rr_pt_p95:.1f} "
        f"| 1.00x | 0.0000 | 5/5 |"
    )
    print(
        f"| ONNX FP32 | {_model_size_mb(rr_onnx_dir / 'model_fp32.onnx'):.1f} "
        f"| {rr_fp32_p50:.1f} | {rr_fp32_p95:.1f} | {rr_pt_p50 / rr_fp32_p50:.2f}x "
        f"| {float(np.max(np.abs(rr_pt_scores - rr_fp32_scores))):.4f} | {fp32_top5_overlap}/5 |"
    )
    print(
        f"| ONNX INT8 | {_model_size_mb(rr_onnx_dir / 'model_int8.onnx'):.1f} "
        f"| {rr_int8_p50:.1f} | {rr_int8_p95:.1f} | {rr_pt_p50 / rr_int8_p50:.2f}x "
        f"| {float(np.max(np.abs(rr_pt_scores - rr_int8_scores))):.4f} | {int8_top5_overlap}/5 |"
    )
    print(f"\nProcess RSS peak snapshot (all models loaded): {max(pt_rss, _rss_mb()):.1f} MB")


if __name__ == "__main__":
    main()
