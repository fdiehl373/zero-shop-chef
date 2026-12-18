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

"""Centralized runtime configuration and strategic model-routing tiers.

All settings are read from environment variables (with ``.env`` loaded for local
runs) so no project IDs, URLs, or secrets are ever hardcoded in source code.
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

load_dotenv()

ModelTier = Literal["lite", "fast", "planning"]
StorageBackend = Literal["sqlite", "firestore"]
EmbeddingBackend = Literal["local", "gemini"]


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    return max(minimum, value)


@dataclass(frozen=True)
class ModelRoutingConfig:
    """Maps agent workloads to distinct Gemini model tiers.

    - ``lite``: Low-cost, high-throughput tasks (critic checks, history
      compaction summarization, async taste-memory consolidation).
    - ``fast``: Balanced, multimodal agentic tasks (coordinator routing,
      receipt/inventory intake, Friday rescue, final plan presentation).
    - ``planning``: Higher-reasoning tasks (multi-day meal chaining, time-budget
      optimization, and constraint-heavy substitutions).
    """

    lite_model: str = "gemini-3.5-flash-lite"
    fast_model: str = "gemini-4-hydrogen"
    planning_model: str = "gemini-4-neon"
    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = 768
    # Multi-day planning with gemini-4-neon (medium thinking) can exceed 60s;
    # 110s avoids premature 60s timeout/retry loops while staying below
    # agents-cli's 120s per-event SSE read timeout.
    request_timeout_ms: int = 110_000
    retry_attempts: int = 3

    def for_tier(self, tier: ModelTier) -> str:
        """Return the configured Gemini model ID for the given workload tier."""
        mapping: dict[ModelTier, str] = {
            "lite": self.lite_model,
            "fast": self.fast_model,
            "planning": self.planning_model,
        }
        return mapping[tier]


@dataclass(frozen=True)
class AppSettings:
    """Immutable runtime settings for Zero-Shop Weeknight Chef."""

    app_name: str
    root_agent_name: str
    gcp_project: str | None
    gcp_location: str
    models: ModelRoutingConfig

    # Persistence & memory
    storage_backend: StorageBackend
    data_dir: Path
    firestore_database: str
    embedding_backend: EmbeddingBackend
    seed_demo_data: bool
    use_in_memory_session: bool
    enable_llm_memory_consolidation: bool

    # Orchestration & context compaction
    max_planning_iterations: int
    compaction_token_threshold: int
    compaction_event_retention_size: int
    compaction_interval: int
    compaction_overlap_size: int

    # Guardrails, PII redaction & secrets
    enable_cloud_dlp: bool
    model_armor_template_id: str | None
    model_armor_location: str
    model_armor_fail_closed: bool
    enable_secret_manager: bool
    themealdb_api_key_secret_id: str
    webhook_secret_id: str
    webhook_url_secret_id: str
    enable_external_recipe_api: bool

    # Observability
    otel_service_name: str
    otel_local_exporter: str
    log_level: str

    @property
    def kitchen_db_path(self) -> Path:
        """Path to the local SQLite kitchen database."""
        return self.data_dir / "kitchen.db"

    @property
    def sessions_db_path(self) -> Path:
        """Path to the local SQLite ADK session database."""
        return self.data_dir / "sessions.db"

    @property
    def memory_db_path(self) -> Path:
        """Path to the local SQLite ADK memory database."""
        return self.data_dir / "memory.db"

    @property
    def exports_dir(self) -> Path:
        """Directory where local shopping-list exports are written."""
        return self.data_dir / "exports"

    @property
    def has_real_gcp_project(self) -> bool:
        """True when a non-placeholder GCP project ID is configured."""
        return bool(
            self.gcp_project
            and self.gcp_project not in {"your-gcp-project-id", "placeholder"}
        )


def _resolve_storage_backend() -> StorageBackend:
    raw = os.environ.get("KITCHEN_STORAGE_BACKEND", "sqlite").strip().lower()
    return "firestore" if raw == "firestore" else "sqlite"


def _resolve_embedding_backend() -> EmbeddingBackend:
    raw = os.environ.get("KITCHEN_EMBEDDING_BACKEND", "local").strip().lower()
    return "gemini" if raw == "gemini" else "local"


@functools.lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Load and cache runtime settings from the current environment."""
    gcp_location = os.environ.get("GOOGLE_CLOUD_LOCATION", "global").strip()
    armor_location = os.environ.get("MODEL_ARMOR_LOCATION", "").strip()
    if not armor_location:
        # Model Armor uses a regional endpoint and rejects "global".
        armor_location = "us-central1" if gcp_location == "global" else gcp_location

    project = os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip() or None
    armor_template = os.environ.get("MODEL_ARMOR_TEMPLATE_ID", "").strip() or None

    return AppSettings(
        app_name="app",
        root_agent_name="zero_shop_chef",
        gcp_project=project,
        gcp_location=gcp_location,
        models=ModelRoutingConfig(
            lite_model=os.environ.get("LITE_MODEL", "gemini-3.5-flash-lite").strip(),
            fast_model=os.environ.get("FAST_MODEL", "gemini-4-hydrogen").strip(),
            planning_model=os.environ.get("PLANNING_MODEL", "gemini-4-neon").strip(),
            embedding_model=os.environ.get(
                "EMBEDDING_MODEL", "gemini-embedding-001"
            ).strip(),
            embedding_dimensions=_env_int("EMBEDDING_DIMENSIONS", 768, minimum=64),
            request_timeout_ms=_env_int("MODEL_TIMEOUT_MS", 110_000, minimum=5_000),
            retry_attempts=_env_int("MODEL_RETRY_ATTEMPTS", 3, minimum=1),
        ),
        storage_backend=_resolve_storage_backend(),
        data_dir=Path(os.environ.get("KITCHEN_DATA_DIR", ".data")).expanduser(),
        firestore_database=os.environ.get("FIRESTORE_DATABASE", "(default)").strip(),
        embedding_backend=_resolve_embedding_backend(),
        seed_demo_data=_env_bool("KITCHEN_SEED_DEMO_DATA", default=True),
        use_in_memory_session=_env_bool("USE_IN_MEMORY_SESSION", default=False),
        enable_llm_memory_consolidation=_env_bool(
            "ENABLE_LLM_MEMORY_CONSOLIDATION", default=False
        ),
        max_planning_iterations=_env_int("MAX_PLANNING_ITERATIONS", 3, minimum=1),
        compaction_token_threshold=_env_int(
            "COMPACTION_TOKEN_THRESHOLD", 24_000, minimum=1_000
        ),
        compaction_event_retention_size=_env_int(
            "COMPACTION_EVENT_RETENTION_SIZE", 6, minimum=1
        ),
        compaction_interval=_env_int("COMPACTION_INTERVAL", 6, minimum=1),
        compaction_overlap_size=_env_int("COMPACTION_OVERLAP_SIZE", 2, minimum=0),
        enable_cloud_dlp=_env_bool("ENABLE_CLOUD_DLP", default=False),
        model_armor_template_id=armor_template,
        model_armor_location=armor_location,
        model_armor_fail_closed=_env_bool("MODEL_ARMOR_FAIL_CLOSED", default=False),
        enable_secret_manager=_env_bool("ENABLE_SECRET_MANAGER", default=False),
        themealdb_api_key_secret_id=os.environ.get(
            "THEMEALDB_API_KEY_SECRET_ID", "zero-shop-chef-themealdb-api-key"
        ).strip(),
        webhook_secret_id=os.environ.get(
            "SHOPPING_LIST_WEBHOOK_SECRET_ID", "zero-shop-chef-webhook-secret"
        ).strip(),
        webhook_url_secret_id=os.environ.get(
            "SHOPPING_LIST_WEBHOOK_URL_SECRET_ID", "zero-shop-chef-webhook-url"
        ).strip(),
        enable_external_recipe_api=_env_bool(
            "ENABLE_EXTERNAL_RECIPE_API", default=False
        ),
        otel_service_name=os.environ.get("OTEL_SERVICE_NAME", "zero-shop-chef").strip(),
        otel_local_exporter=os.environ.get("OTEL_LOCAL_EXPORTER", "none")
        .strip()
        .lower(),
        log_level=os.environ.get("LOG_LEVEL", "INFO").strip().upper(),
    )


def reset_settings_cache() -> None:
    """Clear the cached settings (primarily for unit tests)."""
    get_settings.cache_clear()
