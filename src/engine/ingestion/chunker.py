from __future__ import annotations

import re
from dataclasses import dataclass

from engine.ingestion.loader import compute_sha256
from engine.ingestion.schemas import Chunk, RawDocument

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_ANCHOR_RE = re.compile(r"\s*\{#[^}]+\}\s*$")


@dataclass(frozen=True)
class _Section:
    section_path: str
    body: str


def split_into_sections(markdown_text: str) -> list[_Section]:
    """Split Markdown text into sections by heading hierarchy, ignoring '#' in code blocks."""
    sections: list[_Section] = []
    heading_stack: list[tuple[int, str]] = []
    buffer: list[str] = []
    in_code_block = False

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if not body:
            return
        path = " > ".join(title for _, title in heading_stack) if heading_stack else "ROOT"
        sections.append(_Section(section_path=path, body=body))

    for line in markdown_text.split("\n"):
        if _FENCE_RE.match(line):
            in_code_block = not in_code_block
            buffer.append(line)
            continue

        if not in_code_block:
            match = _HEADING_RE.match(line)
            if match:
                flush()
                buffer.clear()
                level = len(match.group(1))
                title = _ANCHOR_RE.sub("", match.group(2)).strip()
                # Pop all headings at the same or deeper level from the stack
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                continue

        buffer.append(line)

    flush()
    return sections


def _split_long_block(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split an oversized text block on word boundaries with safe overlap."""
    if len(text) <= max_chars:
        return [text]

    pieces: list[str] = []
    start = 0
    n = len(text)

    while start < n:
        end = min(start + max_chars, n)
        if end < n:
            # Backtrack to the last space in the second half to avoid splitting mid-word
            split_at = text.rfind(" ", start + max_chars // 2, end)
            if split_at > start:
                end = split_at

        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)

        if end >= n:
            break

        # Ensure the cursor always advances to prevent infinite loops
        next_start = max(start + 1, end - overlap)
        start = next_start

    return pieces


def _split_paragraphs_keeping_code(body: str) -> list[str]:
    """Split on blank lines while keeping fenced code blocks intact."""
    blocks: list[str] = []
    current: list[str] = []
    in_code_block = False

    for line in body.split("\n"):
        if _FENCE_RE.match(line):
            in_code_block = not in_code_block
            current.append(line)
            continue

        if not in_code_block and not line.strip():
            block = "\n".join(current).strip()
            if block:
                blocks.append(block)
            current.clear()
            continue

        current.append(line)

    trailing = "\n".join(current).strip()
    if trailing:
        blocks.append(trailing)
    return blocks


def chunk_document(
    document: RawDocument,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[Chunk]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be strictly smaller than chunk_size")

    sections = split_into_sections(document.content)
    chunks: list[Chunk] = []
    chunk_index = 0

    def emit_chunk(section_path: str, header_prefix: str, raw_body: str) -> None:
        nonlocal chunk_index
        full_text = f"{header_prefix}{raw_body}".strip()
        content_hash = compute_sha256(full_text)
        chunk_id = compute_sha256(f"{document.doc_id}:{section_path}:{chunk_index}:{content_hash}")[
            :16
        ]
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                doc_id=document.doc_id,
                source_path=document.source_path,
                section_path=section_path,
                chunk_index=chunk_index,
                text=full_text,
                char_count=len(full_text),
                content_hash=content_hash,
            )
        )
        chunk_index += 1

    for section in sections:
        header_prefix = f"[{section.section_path}]\n"
        effective_limit = max(64, chunk_size - len(header_prefix))
        effective_overlap = min(chunk_overlap, effective_limit - 1)

        paragraphs = _split_paragraphs_keeping_code(section.body)
        current_parts: list[str] = []
        current_len = 0

        for para in paragraphs:
            if len(para) > effective_limit:
                if current_parts:
                    emit_chunk(section.section_path, header_prefix, "\n\n".join(current_parts))
                    current_parts.clear()
                    current_len = 0
                for sub_piece in _split_long_block(para, effective_limit, effective_overlap):
                    emit_chunk(section.section_path, header_prefix, sub_piece)
                continue

            sep_len = 2 if current_parts else 0
            if current_len + sep_len + len(para) <= effective_limit:
                current_parts.append(para)
                current_len += sep_len + len(para)
            else:
                if current_parts:
                    emit_chunk(section.section_path, header_prefix, "\n\n".join(current_parts))
                if effective_overlap > 0 and current_parts:
                    tail = current_parts[-1][-effective_overlap:].strip()
                    if tail and len(tail) + 2 + len(para) <= effective_limit:
                        current_parts = [tail, para]
                        current_len = len(tail) + 2 + len(para)
                        continue
                current_parts = [para]
                current_len = len(para)

        if current_parts:
            emit_chunk(section.section_path, header_prefix, "\n\n".join(current_parts))

    return chunks
