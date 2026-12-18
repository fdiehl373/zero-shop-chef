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

"""OpenTelemetry tracing helpers and optional local/Cloud Trace setup.

When running under ``app/fast_api_app.py`` with ``otel_to_cloud=True``, ADK
configures the global ``TracerProvider`` exporting to Google Cloud Telemetry
(``telemetry.googleapis.com``) and instruments ``google-genai``. This module
respects an already-configured SDK ``TracerProvider`` and provides lightweight
domain spans (``zero_shop_chef.*``) that nest cleanly beneath ADK's
``invocation`` / ``invoke_agent`` / ``execute_tool`` spans.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
)
from opentelemetry.trace import Span, Status, StatusCode, Tracer

from app.config import get_settings

TRACER_NAME = "zero_shop_chef"


def get_tracer(name: str = TRACER_NAME) -> Tracer:
    """Return an OpenTelemetry tracer for ``zero_shop_chef`` instrumentation."""
    return trace.get_tracer(name)


def configure_tracing(
    *,
    exporter: SpanExporter | None = None,
    enable_cloud_trace: bool = False,
) -> TracerProvider | None:
    """Ensure an SDK ``TracerProvider`` is registered when ADK hasn't set one.

    - If a real ``TracerProvider`` is already installed (for example by ADK's
      ``get_fast_api_app(otel_to_cloud=True)``), it is preserved untouched; an
      explicit ``exporter`` is simply attached to it.
    - Otherwise, installs a ``TracerProvider`` with ``service.name`` and
      attaches the requested exporter (``CloudTraceSpanExporter``,
      ``OTLPSpanExporter`` when ``OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`` is set,
      or ``ConsoleSpanExporter`` when ``OTEL_LOCAL_EXPORTER=console``).
    """
    settings = get_settings()
    current = trace.get_tracer_provider()
    if isinstance(current, TracerProvider):
        if exporter is not None:
            current.add_span_processor(SimpleSpanProcessor(exporter))
        return current

    provider = TracerProvider(
        resource=Resource.create({SERVICE_NAME: settings.otel_service_name})
    )

    if exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    elif enable_cloud_trace and settings.has_real_gcp_project:
        from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter

        provider.add_span_processor(
            BatchSpanProcessor(CloudTraceSpanExporter(project_id=settings.gcp_project))
        )
    elif os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"):
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    elif settings.otel_local_exporter == "console":
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))

    trace.set_tracer_provider(provider)
    return provider


def _safe_attr(value: Any) -> str | bool | int | float:
    if isinstance(value, (bool, int, float)):
        return value
    return str(value)[:256]


@contextlib.contextmanager
def traced_span(name: str, attributes: dict[str, Any] | None = None) -> Iterator[Span]:
    """Start a child OpenTelemetry span and record exception status on failure."""
    tracer = get_tracer()
    with tracer.start_as_current_span(name) as span:
        if attributes:
            for key, value in attributes.items():
                if value is not None:
                    span.set_attribute(key, _safe_attr(value))
        try:
            yield span
        except Exception as exc:
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
            raise
