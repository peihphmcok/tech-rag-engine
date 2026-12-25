from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class PathsConfig(BaseModel):
    raw_data_dir: Path = Path("data/raw")
    processed_data_dir: Path = Path("data/processed")
    eval_data_dir: Path = Path("data/eval")
    models_dir: Path = Path("models")
    index_dir: Path = Path("data/index")


class RetrievalConfig(BaseModel):
    chunk_size: int = Field(default=512, ge=64, le=4096)
    chunk_overlap: int = Field(default=64, ge=0)
    bm25_top_k: int = Field(default=20, ge=1, le=100)
    vector_top_k: int = Field(default=20, ge=1, le=100)
    rerank_top_k: int = Field(default=5, ge=1, le=50)
    rrf_k: int = Field(default=60, ge=1)
    rrf_candidates: int = Field(default=20, ge=1)
    bm25_weight: float = Field(default=1.0, gt=0.0)
    vector_weight: float = Field(default=1.0, gt=0.0)
    bm25_k1: float = Field(default=1.5, gt=0.0)
    bm25_b: float = Field(default=0.75, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_invariants(self) -> RetrievalConfig:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be strictly smaller than chunk_size")
        if self.rerank_top_k > max(self.bm25_top_k, self.vector_top_k):
            raise ValueError("rerank_top_k cannot exceed candidate pool size")
        return self


class InferenceConfig(BaseModel):
    embedder_onnx_dir: Path = Path("models/onnx/bge-small-en-v1.5")
    embedder_model_file: str = "model_int8.onnx"
    embedder_pooling: Literal["cls", "mean"] = "cls"
    embedder_query_prefix: str = "Represent this sentence for searching relevant passages: "
    reranker_onnx_dir: Path = Path("models/onnx/ms-marco-MiniLM-L-6-v2")
    reranker_model_file: str = "model_int8.onnx"
    max_length: int = Field(default=512, ge=32, le=2048)
    batch_size: int = Field(default=32, ge=1, le=256)
    intra_op_num_threads: int = Field(default=4, ge=1, le=32)


class LLMConfig(BaseModel):
    base_url: str = "http://localhost:11434/v1"
    api_key: SecretStr = SecretStr("ollama")
    model: str = "qwen2.5:3b"
    timeout_seconds: float = Field(default=30.0, gt=0.0)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    app_name: str = "tech-rag-engine"
    environment: Literal["dev", "staging", "prod"] = "dev"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    paths: PathsConfig = Field(default_factory=PathsConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)

    inference: InferenceConfig = Field(default_factory=InferenceConfig)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton Settings instance."""
    return Settings()
