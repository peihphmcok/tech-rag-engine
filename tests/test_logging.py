from __future__ import annotations

import io
import json
import logging

from engine.telemetry.logging import (
    JsonFormatter,
    get_request_id,
    reset_request_id,
    set_request_id,
)


def test_json_formatter_include_request_id_and_extra_fields() -> None:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())

    logger = logging.getLogger("engine.test")
    logger.handlers = [handler]
    logger.setLevel(logging.INFO)
    logger.propagate = False

    token = set_request_id("req-2026-001")
    try:
        logger.info("retrieval finished", extra={"latency_ms": 14.2, "hits": 5})
    finally:
        reset_request_id(token)

    assert get_request_id() == "-"
    record = json.loads(stream.getvalue().strip())
    assert record["level"] == "INFO"
    assert record["request_id"] == "req-2026-001"
    assert record["message"] == "retrieval finished"
    assert record["latency_ms"] == 14.2
    assert record["hits"] == 5
