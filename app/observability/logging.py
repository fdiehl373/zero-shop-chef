# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Structured JSON logging with OpenTelemetry correlation and PII redaction."""

from __future__ import annotations

import logging
import sys
from typing import Any

import structlog
from opentelemetry import trace

from app.config import get_settings
from app.observability.pii import get_pii_redactor

_CONFIGURED = False
_SKIP_REDACT_KEYS = frozenset(
    {
        "timestamp",
        "level",
        "severity",
        "logger",
        "event",
        "service",
        "trace_id",
        "span_id",
        "logging.googleapis.com/trace",
        "logging.googleapis.com/spanId",
        "session_id",
        "invocation_id",
        "function_call_id",
        "duration_ms",
    }
)


def _add_service_and_severity(
    _logger: Any, method_name: str, event_dict: dict[str, Any]
) -> dict[str, Any]:
    """Attach Cloud Logging-compatible ``severity`` and ``service`` fields."""
    settings = get_settings()
    if "logger_name" in event_dict:
        event_dict.setdefault("logger", event_dict.pop("logger_name"))
    level = str(event_dict.get("level", method_name)).upper()
    event_dict["severity"] = "WARNING" if level == "WARN" else level
    event_dict.setdefault("service", settings.otel_service_name)
    return event_dict


def _add_otel_trace_context(
    _logger: Any, _method_name: str, event_dict: dict[str, Any]
) -> dict[str, Any]:
    """Inject active OpenTelemetry trace/span IDs into every JSON log record."""
    span = trace.get_current_span()
    ctx = span.get_span_context() if span is not None else None
    if ctx is not None and ctx.is_valid:
        trace_id = f"{ctx.trace_id:032x}"
        span_id = f"{ctx.span_id:016x}"
        event_dict.setdefault("trace_id", trace_id)
        event_dict.setdefault("span_id", span_id)
        settings = get_settings()
        if settings.has_real_gcp_project:
            event_dict.setdefault(
                "logging.googleapis.com/trace",
                f"projects/{settings.gcp_project}/traces/{trace_id}",
            )
            event_dict.setdefault("logging.googleapis.com/spanId", span_id)
    return event_dict


def _redact_pii_processor(
    _logger: Any, _method_name: str, event_dict: dict[str, Any]
) -> dict[str, Any]:
    """Scrub PII and secret-named keys before JSON serialization."""
    redactor = get_pii_redactor()
    sanitized: dict[str, Any] = {}
    for key, value in event_dict.items():
        if key in _SKIP_REDACT_KEYS:
            sanitized[key] = value
        else:
            sanitized[key] = redactor.redact_value({key: value}, allow_remote=False)[
                key
            ]
    return sanitized


def configure_logging(*, force: bool = False, stream: Any | None = None) -> None:
    """Configure ``structlog`` to emit single-line, PII-redacted JSON records."""
    global _CONFIGURED
    if _CONFIGURED and not force:
        return

    settings = get_settings()
    level_value = getattr(logging, settings.log_level, logging.INFO)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            _add_service_and_severity,
            _add_otel_trace_context,
            _redact_pii_processor,
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(sort_keys=True, default=str),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level_value),
        logger_factory=structlog.PrintLoggerFactory(file=stream or sys.stderr),
        cache_logger_on_first_use=False,
    )
    _CONFIGURED = True


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a lazy structured JSON logger bound with ``logger=name``.

    Passing ``logger_name=name`` as an initial value instead of calling
    ``.bind()`` preserves structlog's lazy proxy so subsequent
    ``configure_logging(force=True)`` calls (e.g., changing stream or log
    level) apply to module-level loggers. (``logger`` is reserved by
    ``structlog.wrap_logger``, so ``_add_service_and_severity`` maps it.)
    """
    configure_logging()
    return structlog.get_logger(name, logger_name=name)
