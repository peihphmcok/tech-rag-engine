from __future__ import annotations

import hashlib
import re
from pathlib import Path

from pydantic import ValidationError

from engine.ingestion.schemas import RawDocument
from engine.telemetry.logging import get_logger

logger = get_logger(__name__)

_FRONTMATTER_RE = re.compile(r"\A---\n.*?\n---\n+", re.DOTALL)


def compute_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_markdown(raw_text: str) -> str:
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = _FRONTMATTER_RE.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_markdown_directory(raw_dir: Path) -> tuple[list[RawDocument], list[str]]:
    if not raw_dir.exists() or not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw data directory not found: {raw_dir}")

    documents: list[RawDocument] = []
    skipped: list[str] = []

    for file_path in sorted(raw_dir.rglob("*.md")):
        rel_path = file_path.relative_to(raw_dir).as_posix()
        try:
            raw_text = file_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            logger.warning("skipping unreadable file", extra={"file": rel_path, "error": str(exc)})
            skipped.append(rel_path)
            continue

        cleaned = normalize_markdown(raw_text)
        if not cleaned:
            logger.warning("skipping empty document", extra={"file": rel_path})
            skipped.append(rel_path)
            continue

        try:
            doc = RawDocument(
                doc_id=file_path.stem,
                source_path=rel_path,
                content=cleaned,
                content_hash=compute_sha256(cleaned),
            )
        except ValidationError as exc:
            logger.warning("skipping invalid document", extra={"file": rel_path, "error": str(exc)})
            skipped.append(rel_path)
            continue

        documents.append(doc)

    return documents, skipped
