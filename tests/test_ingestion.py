from __future__ import annotations

from pathlib import Path

from engine.ingestion.chunker import chunk_document, split_into_sections
from engine.ingestion.loader import compute_sha256, load_markdown_directory
from engine.ingestion.schemas import RawDocument


def test_code_block_comments_are_not_treated_as_headings() -> None:
    md = (
        "# FastAPI Intro\n\n"
        "Example code:\n\n"
        "```python\n"
        "# This is a Python comment, NOT a heading\n"
        "from fastapi import FastAPI\n"
        "app = FastAPI()\n"
        "```\n\n"
        "## Next Section\n"
        "Details here.\n"
    )
    sections = split_into_sections(md)
    assert len(sections) == 2
    assert sections[0].section_path == "FastAPI Intro"
    assert "# This is a Python comment, NOT a heading" in sections[0].body
    assert sections[1].section_path == "FastAPI Intro > Next Section"


def test_loader_quarantines_empty_and_corrupted_files(tmp_path: Path) -> None:
    (tmp_path / "valid.md").write_text("# Title\r\n\r\nValid body.", encoding="utf-8")
    (tmp_path / "empty.md").write_text("   \n\n  ", encoding="utf-8")
    (tmp_path / "corrupt.md").write_bytes(b"\xff\xfe\x00\x80")

    docs, skipped = load_markdown_directory(tmp_path)
    assert len(docs) == 1
    assert docs[0].doc_id == "valid"
    assert "\r" not in docs[0].content
    assert set(skipped) == {"empty.md", "corrupt.md"}


def test_chunking_is_deterministic_and_preserves_hierarchy() -> None:
    text = "# API\n\n## Auth\n\n" + ("OAuth2 bearer token usage. " * 30)
    doc = RawDocument(
        doc_id="security",
        source_path="security.md",
        content=text,
        content_hash=compute_sha256(text),
    )

    run1 = chunk_document(doc, chunk_size=200, chunk_overlap=40)
    run2 = chunk_document(doc, chunk_size=200, chunk_overlap=40)

    assert len(run1) > 1
    assert [c.chunk_id for c in run1] == [c.chunk_id for c in run2]
    assert all(c.section_path == "API > Auth" for c in run1)
    assert all(c.char_count <= 200 for c in run1)
