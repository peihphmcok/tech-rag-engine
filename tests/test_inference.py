from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from engine.inference.embedder import OnnxEmbedder, l2_normalize, pool_embeddings
from engine.inference.reranker import OnnxReranker, sigmoid

_EMB_DIR = Path("models/onnx/bge-small-en-v1.5")
_RR_DIR = Path("models/onnx/ms-marco-MiniLM-L-6-v2")


def test_cls_and_mean_pooling_math() -> None:
    hidden = np.array(
        [
            [[1.0, 2.0], [3.0, 4.0], [99.0, 99.0]],
        ],
        dtype=np.float32,
    )
    mask = np.array([[1, 1, 0]], dtype=np.int64)

    cls_vec = pool_embeddings(hidden, mask, pooling="cls")
    mean_vec = pool_embeddings(hidden, mask, pooling="mean")

    np.testing.assert_allclose(cls_vec, np.array([[1.0, 2.0]], dtype=np.float32))
    np.testing.assert_allclose(mean_vec, np.array([[2.0, 3.0]], dtype=np.float32))


def test_l2_normalize_handles_regular_and_zero_vectors() -> None:
    vecs = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    normed = l2_normalize(vecs)
    np.testing.assert_allclose(normed[0], np.array([0.6, 0.8], dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(normed[1], np.array([0.0, 0.0], dtype=np.float32))


def test_sigmoid_bounds() -> None:
    probs = sigmoid(np.array([-100.0, 0.0, 100.0], dtype=np.float32))
    assert probs[0] < 1e-6
    assert probs[1] == pytest.approx(0.5, abs=1e-6)
    assert probs[2] > 1.0 - 1e-6


@pytest.mark.skipif(
    not (_EMB_DIR / "model_int8.onnx").exists(),
    reason="Exported INT8 embedder ONNX model not available",
)
def test_onnx_embedder_shape_norm_and_semantics() -> None:
    embedder = OnnxEmbedder(_EMB_DIR, model_filename="model_int8.onnx", intra_op_num_threads=2)
    assert embedder.encode([]).shape == (0, 384)

    q_vec = embedder.encode_query("How to define FastAPI query parameters?")
    doc_vecs = embedder.encode(
        [
            "In FastAPI, function parameters not part of the path "
            "are interpreted as query parameters.",
            "Bánh mì chảo is a popular Vietnamese breakfast dish served in a hot skillet.",
        ]
    )

    assert q_vec.shape == (384,)
    assert doc_vecs.shape == (2, 384)
    np.testing.assert_allclose(np.linalg.norm(doc_vecs, axis=1), np.ones(2), atol=1e-4)
    # Relevant FastAPI passage must score higher than the off-topic passage
    assert float(q_vec @ doc_vecs[0]) > float(q_vec @ doc_vecs[1])


@pytest.mark.skipif(
    not (_RR_DIR / "model_int8.onnx").exists(),
    reason="Exported INT8 reranker ONNX model not available",
)
def test_onnx_reranker_ranks_relevant_document_first() -> None:
    reranker = OnnxReranker(_RR_DIR, model_filename="model_int8.onnx", intra_op_num_threads=2)
    docs = [
        "Docker builds container images layer by layer from a Dockerfile.",
        "FastAPI uses Pydantic models to declare and validate JSON request bodies.",
        "PostgreSQL supports B-tree and GIN indexes for query optimization.",
    ]
    ranked = reranker.rerank("How does FastAPI validate request bodies?", docs, top_k=2)
    assert len(ranked) == 2
    assert ranked[0][0] == 1
    assert ranked[0][1] > ranked[1][1]
