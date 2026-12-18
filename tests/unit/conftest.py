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

"""Shared offline fixtures for unit and contract tests."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.app_utils.services import reset_services_cache
from app.config import reset_settings_cache
from app.observability.pii import reset_pii_redactor
from app.secrets import reset_secret_resolver
from app.storage import reset_kitchen_store


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Isolate every test in a fresh temporary SQLite directory with no GCP calls."""
    data_dir = tmp_path / "data"
    monkeypatch.setenv("KITCHEN_DATA_DIR", str(data_dir))
    monkeypatch.setenv("KITCHEN_STORAGE_BACKEND", "sqlite")
    monkeypatch.setenv("KITCHEN_EMBEDDING_BACKEND", "local")
    monkeypatch.setenv("KITCHEN_SEED_DEMO_DATA", "true")
    monkeypatch.setenv("ENABLE_CLOUD_DLP", "false")
    monkeypatch.setenv("ENABLE_SECRET_MANAGER", "false")
    monkeypatch.setenv("ENABLE_EXTERNAL_RECIPE_API", "false")
    monkeypatch.setenv("ENABLE_LLM_MEMORY_CONSOLIDATION", "false")
    monkeypatch.setenv("USE_IN_MEMORY_SESSION", "false")
    monkeypatch.delenv("MODEL_ARMOR_TEMPLATE_ID", raising=False)
    monkeypatch.delenv("MODEL_ARMOR_FAIL_CLOSED", raising=False)
    monkeypatch.delenv("EMBEDDING_DIMENSIONS", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_AGENT_ENGINE_ID", raising=False)
    monkeypatch.delenv("SESSION_SERVICE_URI", raising=False)
    monkeypatch.delenv("MEMORY_SERVICE_URI", raising=False)
    monkeypatch.delenv("SHOPPING_LIST_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("SHOPPING_LIST_WEBHOOK_SECRET", raising=False)
    monkeypatch.delenv("THEMEALDB_API_KEY", raising=False)

    reset_settings_cache()
    reset_kitchen_store()
    reset_pii_redactor()
    reset_secret_resolver()
    reset_services_cache()
    yield data_dir
    reset_services_cache()
    reset_secret_resolver()
    reset_pii_redactor()
    reset_kitchen_store()
    reset_settings_cache()


@pytest.fixture
def tool_ctx() -> Any:
    """Minimal ``ToolContext`` stand-in for invoking tool functions directly."""
    return SimpleNamespace(
        user_id="household-alpha",
        invocation_id="inv-test-1",
        agent_name="test_agent",
        function_call_id="fc-test-1",
        session=SimpleNamespace(id="sess-test-1", state={}),
        state={},
    )
