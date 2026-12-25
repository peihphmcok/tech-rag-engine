from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, Field, field_validator


class RawDocument(BaseModel):
    doc_id: str = Field(..., min_length=1)
    source_path: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)
    content_hash: str = Field(..., min_length=16)

    @field_validator("content")
    @classmethod
    def content_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Document content cannot be empty or whitespace-only")
        return value


class Chunk(BaseModel):
    chunk_id: str = Field(..., min_length=16)
    doc_id: str = Field(..., min_length=1)
    source_path: str = Field(..., min_length=1)
    section_path: str = Field(default="ROOT", min_length=1)
    chunk_index: int = Field(..., ge=0)
    text: str = Field(..., min_length=1)
    char_count: int = Field(..., gt=1)
    content_hash: str = Field(..., min_length=16)

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Chunk text cannot be blank")
        return value


class IngestionManifest(BaseModel):
    created_at: str = Field(default_factory=lambda: datetime.now(tz=UTC).isoformat())
    raw_data_dir: str
    chunk_size: int
    chunk_overlap: int
    total_files_scanned: int
    valid_documents: int
    skipped_files: list[str]
    total_chunks: int
    deduplicated_chunks: int
