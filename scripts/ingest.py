from __future__ import annotations

import json

from engine.config import get_settings
from engine.ingestion.chunker import chunk_document
from engine.ingestion.loader import load_markdown_directory
from engine.ingestion.schemas import Chunk, IngestionManifest
from engine.telemetry.logging import get_logger, set_request_id, setup_logging


def run_ingestion() -> IngestionManifest:
    settings = get_settings()
    setup_logging(settings.log_level)
    set_request_id("ingestion-cli")
    logger = get_logger("engine.ingestion")

    raw_dir = settings.paths.raw_data_dir
    out_dir = settings.paths.processed_data_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    documents, skipped_files = load_markdown_directory(raw_dir)
    all_chunks: list[Chunk] = []
    seen_hashes: set[str] = set()
    deduplicated_count = 0

    for doc in documents:
        doc_chunks = chunk_document(
            document=doc,
            chunk_size=settings.retrieval.chunk_size,
            chunk_overlap=settings.retrieval.chunk_overlap,
        )
        for chunk in doc_chunks:
            if chunk.content_hash in seen_hashes:
                deduplicated_count += 1
                continue
            seen_hashes.add(chunk.content_hash)
            all_chunks.append(chunk)

    chunks_path = out_dir / "chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as fh:
        for chunk in all_chunks:
            fh.write(chunk.model_dump_json() + "\n")

    manifest = IngestionManifest(
        raw_data_dir=raw_dir.as_posix(),
        chunk_size=settings.retrieval.chunk_size,
        chunk_overlap=settings.retrieval.chunk_overlap,
        total_files_scanned=len(documents) + len(skipped_files),
        valid_documents=len(documents),
        skipped_files=skipped_files,
        total_chunks=len(all_chunks),
        deduplicated_chunks=deduplicated_count,
    )

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest.model_dump(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    logger.info(
        "ingestion completed",
        extra={
            "valid_documents": manifest.valid_documents,
            "skipped_files": len(manifest.skipped_files),
            "total_chunks": manifest.total_chunks,
            "deduplicated_chunks": manifest.deduplicated_chunks,
            "output": chunks_path.as_posix(),
        },
    )
    return manifest


if __name__ == "__main__":
    run_ingestion()
