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

"""Process-wide ADK session, memory, and artifact services.

Registered under ``shared://`` so the ADK web/API routes, the A2A path, and the
``reasoning_engine`` adapter share one instance of each service:

- **Agent Runtime (GCP):** ``VertexAiSessionService`` and
  ``VertexAiMemoryBankService`` when ``GOOGLE_CLOUD_AGENT_ENGINE_ID`` is set.
- **Local (default):** persistent SQLite ``DatabaseSessionService``
  (``sqlite+aiosqlite:///...``) and ``SqliteMemoryService`` under
  ``KITCHEN_DATA_DIR`` so sessions and memories survive restarts.
- **Ephemeral override:** ``InMemorySessionService`` / ``InMemoryMemoryService``
  when ``USE_IN_MEMORY_SESSION=true`` (for isolated tests).
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

from google.adk.artifacts import GcsArtifactService, InMemoryArtifactService
from google.adk.cli.service_registry import get_service_registry
from google.adk.cli.utils.service_factory import (
    create_memory_service_from_options,
    create_session_service_from_options,
)

from app.config import get_settings

SESSION_SERVICE_URI = "shared://session"
ARTIFACT_SERVICE_URI = "shared://artifact"
MEMORY_SERVICE_URI = "shared://memory"

_AGENT_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)


def _use_in_memory() -> bool:
    return os.environ.get("USE_IN_MEMORY_SESSION", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def _agent_engine_location() -> str | None:
    # Runtime-injected Agent Runtime region, not GOOGLE_CLOUD_LOCATION when "global".
    loc = os.environ.get("GOOGLE_CLOUD_AGENT_ENGINE_LOCATION") or os.environ.get(
        "GOOGLE_CLOUD_LOCATION"
    )
    if loc == "global":
        return "us-central1"
    return loc


@functools.cache
def get_session_service():
    """Process-wide persistent session service shared across every serving surface."""
    if uri := os.environ.get("SESSION_SERVICE_URI"):
        return create_session_service_from_options(
            base_dir=_AGENT_DIR, session_service_uri=uri
        )
    if agent_engine_id := os.environ.get("GOOGLE_CLOUD_AGENT_ENGINE_ID"):
        from google.adk.sessions.vertex_ai_session_service import VertexAiSessionService

        return VertexAiSessionService(
            project=os.environ.get("GOOGLE_CLOUD_PROJECT"),
            location=_agent_engine_location(),
            agent_engine_id=agent_engine_id,
        )
    if _use_in_memory():
        from google.adk.sessions.in_memory_session_service import (
            InMemorySessionService,
        )

        return InMemorySessionService()

    from google.adk.sessions import DatabaseSessionService

    db_path: Path = get_settings().sessions_db_path.resolve()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return DatabaseSessionService(db_url=f"sqlite+aiosqlite:///{db_path}")


@functools.cache
def get_memory_service():
    """Process-wide persistent memory service shared across every serving surface."""
    if uri := os.environ.get("MEMORY_SERVICE_URI"):
        return create_memory_service_from_options(
            base_dir=_AGENT_DIR, memory_service_uri=uri
        )
    if agent_engine_id := os.environ.get("GOOGLE_CLOUD_AGENT_ENGINE_ID"):
        from google.adk.memory import VertexAiMemoryBankService

        return VertexAiMemoryBankService(
            project=os.environ.get("GOOGLE_CLOUD_PROJECT"),
            location=_agent_engine_location(),
            agent_engine_id=agent_engine_id,
        )
    if _use_in_memory():
        from google.adk.memory.in_memory_memory_service import InMemoryMemoryService

        return InMemoryMemoryService()

    from google.adk.memory import SqliteMemoryService

    db_path: Path = get_settings().memory_db_path.resolve()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return SqliteMemoryService(db_path=db_path)


@functools.cache
def get_artifact_service():
    """Process-wide artifact service: GCS when a bucket is set, else in-memory."""
    if bucket := os.environ.get("LOGS_BUCKET_NAME"):
        return GcsArtifactService(bucket_name=bucket)
    return InMemoryArtifactService()


def reset_services_cache() -> None:
    """Clear cached service singletons (primarily for unit tests)."""
    get_session_service.cache_clear()
    get_memory_service.cache_clear()
    get_artifact_service.cache_clear()


_registry = get_service_registry()
_registry.register_session_service("shared", lambda uri, **kw: get_session_service())
_registry.register_artifact_service("shared", lambda uri, **kw: get_artifact_service())
_registry.register_memory_service("shared", lambda uri, **kw: get_memory_service())
