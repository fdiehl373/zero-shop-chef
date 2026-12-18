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

"""Secure secret resolution via Google Cloud Secret Manager with env fallback.

No API keys, webhook URLs, or signing secrets are hardcoded in the repository.
In GCP deployments (``ENABLE_SECRET_MANAGER=true``), secrets are fetched from
Google Cloud Secret Manager (or injected as environment variables via runtime
secret bindings) and cached in memory without ever logging their values.
"""

from __future__ import annotations

import functools
import os
import threading
from typing import Any

from app.config import get_settings
from app.observability.logging import get_logger

logger = get_logger(__name__)


class SecretResolver:
    """Thread-safe resolver backed by Google Cloud Secret Manager and env vars."""

    def __init__(
        self,
        *,
        project_id: str | None = None,
        enable_secret_manager: bool | None = None,
        client: Any | None = None,
    ) -> None:
        settings = get_settings()
        self._project_id = (
            project_id if project_id is not None else settings.gcp_project
        )
        self._enabled = (
            enable_secret_manager
            if enable_secret_manager is not None
            else settings.enable_secret_manager
        )
        self._client = client
        self._cache: dict[tuple[str, str], str | None] = {}
        self._lock = threading.Lock()

    def _get_client(self) -> Any:
        if self._client is None:
            from google.cloud import secretmanager

            self._client = secretmanager.SecretManagerServiceClient()
        return self._client

    def get_secret(
        self,
        *,
        env_var: str,
        secret_id: str | None = None,
        version: str = "latest",
    ) -> str | None:
        """Resolve a secret from Secret Manager (when enabled) or an env var.

        Precedence:
        1. Explicit environment variable (supports runtime-mounted Secret Manager
           env bindings on Agent Runtime / Cloud Run and local ``.env`` overrides).
        2. Google Cloud Secret Manager ``projects/{project}/secrets/{id}/versions/{version}``
           when ``ENABLE_SECRET_MANAGER=true`` and a valid project ID is set.
        3. ``None`` if unavailable (callers handle missing secrets gracefully).

        Secret values are never logged or included in error messages.
        """
        env_value = os.environ.get(env_var, "").strip()
        if env_value:
            return env_value

        if not (self._enabled and secret_id and self._project_id):
            return None
        if self._project_id in {"your-gcp-project-id", "placeholder"}:
            return None

        cache_key = (secret_id, version)
        with self._lock:
            if cache_key in self._cache:
                return self._cache[cache_key]

        resource_name = (
            f"projects/{self._project_id}/secrets/{secret_id}/versions/{version}"
        )
        try:
            response = self._get_client().access_secret_version(
                request={"name": resource_name}
            )
            value = response.payload.data.decode("utf-8").strip() or None
            with self._lock:
                self._cache[cache_key] = value
            logger.info(
                "secret.resolved",
                secret_id=secret_id,
                version=version,
                source="secret_manager",
                found=value is not None,
            )
            return value
        except Exception as exc:
            logger.warning(
                "secret.lookup_failed",
                secret_id=secret_id,
                version=version,
                error_type=type(exc).__name__,
            )
            return None

    def clear_cache(self) -> None:
        """Drop all cached secret values."""
        with self._lock:
            self._cache.clear()


@functools.lru_cache(maxsize=1)
def get_secret_resolver() -> SecretResolver:
    """Return the process-wide ``SecretResolver`` instance."""
    return SecretResolver()


def reset_secret_resolver() -> None:
    """Reset the cached ``SecretResolver`` (primarily for unit tests)."""
    get_secret_resolver.cache_clear()
