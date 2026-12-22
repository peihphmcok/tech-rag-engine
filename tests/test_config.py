from __future__ import annotations

import pytest
from pydantic import ValidationError

from engine.config import RetrievalConfig, Settings


def test_default_settings_load_cleanly() -> None:
    settings = Settings(_env_file=None)
    assert settings.app_name == "tech-rag-engine"
    assert settings.retrieval.chunk_size == 512
    assert settings.retrieval.chunk_overlap == 64


def test_env_override_and_secret_masking(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RETRIEVAL__CHUNK_SIZE", "256")
    monkeypatch.setenv("LLM__API_KEY", "sk-super-secret-value")

    settings = Settings(_env_file=None)
    assert settings.retrieval.chunk_size == 256
    assert "sk-super-secret-value" not in str(settings.llm.api_key)
    assert settings.llm.api_key.get_secret_value() == "sk-super-secret-value"


def test_invalid_chunk_overlap_raises_validation_error() -> None:
    with pytest.raises(ValidationError, match="chunk_overlap"):
        RetrievalConfig(chunk_size=128, chunk_overlap=128)


def test_invalid_rerank_top_k_raises_validation_error() -> None:
    with pytest.raises(ValidationError, match="rerank_top_k"):
        RetrievalConfig(bm25_top_k=5, vector_top_k=5, rerank_top_k=10)
