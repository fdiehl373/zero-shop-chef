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

"""Factory for the configured persistent ``KitchenStore`` backend."""

from __future__ import annotations

import functools

from app.config import get_settings
from app.storage.base import KitchenStore
from app.storage.embeddings import build_embedding_provider
from app.storage.firestore_store import FirestoreKitchenStore
from app.storage.sqlite_store import SqliteKitchenStore


@functools.lru_cache(maxsize=1)
def get_kitchen_store() -> KitchenStore:
    """Return the process-wide ``KitchenStore`` (SQLite locally, Firestore on GCP)."""
    settings = get_settings()
    embedder = build_embedding_provider()
    if settings.storage_backend == "firestore":
        return FirestoreKitchenStore(
            project_id=settings.gcp_project,
            database=settings.firestore_database,
            embedder=embedder,
            seed_demo_data=settings.seed_demo_data,
        )
    return SqliteKitchenStore(
        db_path=settings.kitchen_db_path,
        embedder=embedder,
        seed_demo_data=settings.seed_demo_data,
    )


def reset_kitchen_store() -> None:
    """Clear the cached ``KitchenStore`` (primarily for unit tests)."""
    get_kitchen_store.cache_clear()


__all__ = [
    "FirestoreKitchenStore",
    "KitchenStore",
    "SqliteKitchenStore",
    "get_kitchen_store",
    "reset_kitchen_store",
]
