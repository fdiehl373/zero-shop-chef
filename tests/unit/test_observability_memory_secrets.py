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

"""Unit tests for structured logging, intent/outcome, OTel, async memory, and secrets."""

from __future__ import annotations

import io
import json
import math
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from google.adk.events import Event, EventActions
from google.adk.memory import SqliteMemoryService
from google.adk.sessions import DatabaseSessionService, InMemorySessionService
from google.adk.sessions.session import Session
from google.genai import types
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app import tools
from app.app_utils import services
from app.memory import build_memory_bank_config, drain_background_memory_tasks
from app.observability.logging import configure_logging
from app.observability.tracing import configure_tracing
from app.plugins.memory_plugin import MemorySyncPlugin
from app.plugins.observability_plugin import ObservabilityPlugin
from app.secrets import SecretResolver
from app.storage import get_kitchen_store
from app.storage.embeddings import GeminiEmbeddingProvider
from app.storage.firestore_store import FirestoreKitchenStore


@pytest.mark.asyncio
async def test_observability_plugin_logs_intent_outcome_and_otel_spans(
    tool_ctx: Any,
) -> None:
    buf = io.StringIO()
    configure_logging(force=True, stream=buf)
    exporter = InMemorySpanExporter()
    configure_tracing(exporter=exporter)

    try:
        plugin = ObservabilityPlugin()
        tool = SimpleNamespace(name="parse_grocery_receipt_text")

        await plugin.before_tool_callback(
            tool=tool,
            tool_args={"receipt_text": "Email: leak@example.com\nMilk 1L 1.50"},
            tool_context=tool_ctx,
        )
        await plugin.after_tool_callback(
            tool=tool,
            tool_args={"receipt_text": "Milk 1L 1.50"},
            tool_context=tool_ctx,
            result={"status": "success", "batch_id": "rcpt-1234"},
        )

        # Also verify exception -> guided error + outcome log.
        tool_ctx.function_call_id = "fc-err-1"
        await plugin.before_tool_callback(
            tool=tool, tool_args={}, tool_context=tool_ctx
        )
        recovered = await plugin.on_tool_error_callback(
            tool=tool,
            tool_args={},
            tool_context=tool_ctx,
            error=RuntimeError("boom"),
        )
        assert recovered is not None
        assert recovered["status"] == "error"
        assert recovered["error_code"] == "UNEXPECTED_TOOL_ERROR"
    finally:
        configure_logging(force=True)

    raw_output = buf.getvalue()
    assert "leak@example.com" not in raw_output
    records = [json.loads(line) for line in raw_output.splitlines() if line.strip()]
    events = [(r["event"], r.get("phase"), r.get("actual_status")) for r in records]
    assert ("tool.intent", "intent", None) in events
    assert ("tool.outcome", "outcome", "success") in events
    assert ("tool.outcome", "outcome", "exception") in events
    assert all("severity" in r and "timestamp" in r for r in records)
    assert all("trace_id" in r and "span_id" in r for r in records)

    span_names = [s.name for s in exporter.get_finished_spans()]
    assert "zero_shop_chef.tool.parse_grocery_receipt_text" in span_names


@pytest.mark.asyncio
async def test_async_taste_memory_consolidation_scrubs_pii(tool_ctx: Any) -> None:
    res = tools.record_meal_feedback(
        meal_name="Garlic Chickpea & Spinach Pasta",
        feedback_text="Loved it, less chili next time, and skip mushrooms! Email me at chef@example.com",
        rating=5,
        tool_context=tool_ctx,
    )
    assert res["status"] == "success"
    assert res["consolidation_status"] == "scheduled_async"
    assert res["pii_redacted_counts"].get("EMAIL", 0) == 1

    drained = await drain_background_memory_tasks(timeout=5.0)
    assert drained >= 1

    memories = get_kitchen_store().list_taste_memories("household-alpha")
    by_cat = {(m["category"], m["value"]) for m in memories}
    assert ("spice_preference", "mild") in by_cat
    assert ("dislike", "mushrooms") in by_cat
    assert ("like", "Garlic Chickpea & Spinach Pasta") in by_cat
    assert "chef@example.com" not in json.dumps(memories)


def test_memory_bank_config_omits_personal_info() -> None:
    cfg = build_memory_bank_config()
    serialized = str(cfg)
    assert "USER_PREFERENCES" in serialized
    assert "EXPLICIT_INSTRUCTIONS" in serialized
    assert "CULINARY_TASTE_PROFILE" in serialized
    assert "USER_PERSONAL_INFO" not in serialized


def test_secret_resolver_caches_and_never_logs_secret_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    buf = io.StringIO()
    configure_logging(force=True, stream=buf)
    try:
        mock_client = MagicMock()
        mock_client.access_secret_version.return_value = SimpleNamespace(
            payload=SimpleNamespace(data=b"top-secret-token-value\n")
        )
        resolver = SecretResolver(
            project_id="demo-proj", enable_secret_manager=True, client=mock_client
        )
        first = resolver.get_secret(env_var="MY_TEST_KEY", secret_id="my-test-secret")
        second = resolver.get_secret(env_var="MY_TEST_KEY", secret_id="my-test-secret")
        assert first == second == "top-secret-token-value"
        assert mock_client.access_secret_version.call_count == 1

        # Env var takes precedence without hitting Secret Manager.
        monkeypatch.setenv("MY_ENV_KEY", "env-override")
        assert (
            resolver.get_secret(env_var="MY_ENV_KEY", secret_id="other")
            == "env-override"
        )
    finally:
        configure_logging(force=True)

    assert "top-secret-token-value" not in buf.getvalue()


def test_services_default_to_persistent_sqlite_and_respect_in_memory_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sess = services.get_session_service()
    mem = services.get_memory_service()
    assert isinstance(sess, DatabaseSessionService)
    assert isinstance(mem, SqliteMemoryService)

    services.reset_services_cache()
    monkeypatch.setenv("USE_IN_MEMORY_SESSION", "true")
    assert isinstance(services.get_session_service(), InMemorySessionService)


def test_firestore_store_adapter_contract_with_mock_client() -> None:
    mock_client = MagicMock()
    doc_snap = MagicMock(exists=True)
    doc_snap.to_dict.return_value = {
        "name": "pasta",
        "quantity": 500.0,
        "unit": "g",
        "tier": "pantry",
        "category": "grains",
    }
    hh_ref = mock_client.collection.return_value.document.return_value
    hh_ref.get.return_value = MagicMock(exists=True)
    hh_ref.collection.return_value.document.return_value.get.return_value = doc_snap

    store = FirestoreKitchenStore(
        project_id="demo-proj", seed_demo_data=False, client=mock_client
    )
    item = store.get_inventory_item("hh-1", "pasta")
    assert item is not None and item["name"] == "pasta"
    store.upsert_inventory_item("hh-1", {**item, "quantity": 250})
    hh_ref.collection.return_value.document.return_value.set.assert_called_once()


@pytest.mark.asyncio
async def test_memory_sync_plugin_scrubs_pii_and_syncs_delegated_turns() -> None:
    session = Session(
        id="sess-pii",
        app_name="app",
        user_id="household-alpha",
        state={"note": "contact state@example.com"},
        events=[
            Event(
                author="user",
                content=types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text="Email: alex@example.com\nLoyalty ID: LM-998877\nMilk 1L"
                        ),
                        types.Part.from_bytes(
                            data=b"fake-receipt-image-bytes", mime_type="image/png"
                        ),
                    ],
                ),
            ),
            Event(
                author="inventory_intake_agent",
                actions=EventActions(state_delta={"raw": "delta@example.com"}),
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part.from_function_call(
                            name="parse_grocery_receipt_text",
                            args={"receipt_text": "Email: alex@example.com\nMilk 1L"},
                        )
                    ],
                ),
            ),
            Event(
                author="inventory_intake_agent",
                content=types.Content(
                    role="user",
                    parts=[
                        types.Part.from_function_response(
                            name="parse_grocery_receipt_text",
                            response={"status": "success", "echo": "resp@example.com"},
                        )
                    ],
                ),
            ),
        ],
    )
    mock_memory = SimpleNamespace(add_session_to_memory=AsyncMock())
    inv_ctx = SimpleNamespace(
        invocation_id="inv-delegated",
        agent=SimpleNamespace(name="inventory_intake_agent"),
        session=session,
        memory_service=mock_memory,
    )

    plugin = MemorySyncPlugin()
    await plugin.after_run_callback(invocation_context=inv_ctx)
    drained = await drain_background_memory_tasks(timeout=5.0)
    assert drained >= 1

    mock_memory.add_session_to_memory.assert_awaited_once()
    synced: Session = mock_memory.add_session_to_memory.await_args.args[0]
    dumped = synced.model_dump_json()
    for leak in (
        "alex@example.com",
        "LM-998877",
        "state@example.com",
        "delta@example.com",
        "resp@example.com",
    ):
        assert leak not in dumped
    assert synced.events[0].content.parts[1].inline_data is None
    assert "Attachment omitted" in (synced.events[0].content.parts[1].text or "")
    # Live session must remain untouched.
    assert "alex@example.com" in (session.events[0].content.parts[0].text or "")

    # Guardrail-blocked turns are skipped.
    mock_memory.add_session_to_memory.reset_mock()
    session.state["last_guardrail_blocked_invocation"] = "inv-blocked"
    blocked_ctx = SimpleNamespace(
        invocation_id="inv-blocked",
        agent=SimpleNamespace(name="zero_shop_chef"),
        session=session,
        memory_service=mock_memory,
    )
    await plugin.after_run_callback(invocation_context=blocked_ctx)
    await drain_background_memory_tasks(timeout=5.0)
    mock_memory.add_session_to_memory.assert_not_awaited()


def test_gemini_embedding_provider_sets_dimension_and_normalizes() -> None:
    mock_client = MagicMock()
    mock_client.models.embed_content.return_value = SimpleNamespace(
        embeddings=[SimpleNamespace(values=[3.0, 4.0])]
    )
    provider = GeminiEmbeddingProvider(
        model="gemini-embedding-001", output_dimensionality=768, client=mock_client
    )
    assert provider.name == "gemini:gemini-embedding-001:768"
    vec = provider.embed("lemon garlic pasta")
    assert math.isclose(vec[0], 0.6) and math.isclose(vec[1], 0.8)
    cfg = mock_client.models.embed_content.call_args.kwargs["config"]
    assert cfg.output_dimensionality == 768

    # Fallback vector matches configured dimension so Firestore index stays aligned.
    mock_client.models.embed_content.side_effect = RuntimeError("quota")
    fb = provider.embed("lemon garlic pasta")
    assert len(fb) == 768
