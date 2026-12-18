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

"""Abstract persistence contract for kitchen inventory, recipes, and memories."""

from __future__ import annotations

import abc
from typing import Any


class KitchenStore(abc.ABC):
    """Backend-agnostic persistent store scoped by ``household_id``."""

    @abc.abstractmethod
    def ensure_household_seeded(self, household_id: str) -> None:
        """Seed synthetic demo data once for a new household if enabled."""

    # --- Inventory ---
    @abc.abstractmethod
    def list_inventory(self, household_id: str) -> list[dict[str, Any]]:
        """Return all stored inventory rows for ``household_id``."""

    @abc.abstractmethod
    def get_inventory_item(
        self, household_id: str, canonical_name: str
    ) -> dict[str, Any] | None:
        """Return one inventory item by canonical name, or ``None``."""

    @abc.abstractmethod
    def upsert_inventory_item(
        self, household_id: str, item: dict[str, Any]
    ) -> dict[str, Any]:
        """Insert or replace one inventory item."""

    @abc.abstractmethod
    def delete_inventory_items(
        self, household_id: str, canonical_names: list[str]
    ) -> list[str]:
        """Delete the given canonical names and return those actually removed."""

    # --- Staged receipts ---
    @abc.abstractmethod
    def save_staged_receipt(
        self, household_id: str, batch_id: str, payload: dict[str, Any]
    ) -> None:
        """Persist a PII-scrubbed staged receipt awaiting HITL confirmation."""

    @abc.abstractmethod
    def get_staged_receipt(
        self, household_id: str, batch_id: str
    ) -> dict[str, Any] | None:
        """Retrieve a staged receipt batch by ID."""

    @abc.abstractmethod
    def mark_staged_receipt_committed(self, household_id: str, batch_id: str) -> None:
        """Mark a staged receipt batch as committed (prevents double-import)."""

    # --- Recipes (vector-indexed) ---
    @abc.abstractmethod
    def search_recipes_semantic(
        self, query: str, *, top_k: int = 20
    ) -> list[tuple[dict[str, Any], float]]:
        """Return ``(recipe_dict, similarity_score)`` ranked by vector similarity."""

    @abc.abstractmethod
    def list_recipes(self) -> list[dict[str, Any]]:
        """Return all catalog recipes."""

    # --- Preferences, allergens & taste memory ---
    @abc.abstractmethod
    def get_allergens(self, household_id: str) -> list[dict[str, str]]:
        """Return active household allergens."""

    @abc.abstractmethod
    def upsert_allergen(
        self, household_id: str, allergen: str, severity: str, notes: str
    ) -> str:
        """Add or update an allergen; returns ``'added'`` or ``'updated'``."""

    @abc.abstractmethod
    def delete_allergen(self, household_id: str, allergen: str) -> bool:
        """Remove an allergen; returns ``True`` if it existed."""

    @abc.abstractmethod
    def get_dietary_rules(self, household_id: str) -> list[str]:
        """Return stored household dietary rules."""

    @abc.abstractmethod
    def save_feedback(self, household_id: str, feedback: dict[str, Any]) -> None:
        """Persist a PII-scrubbed raw meal feedback record."""

    @abc.abstractmethod
    def upsert_taste_memories(
        self, household_id: str, memories: list[dict[str, Any]]
    ) -> int:
        """Persist consolidated taste-memory facts and return count stored."""

    @abc.abstractmethod
    def list_taste_memories(self, household_id: str) -> list[dict[str, Any]]:
        """Return consolidated taste-memory facts for ``household_id``."""

    # --- Meal history & shopping lists ---
    @abc.abstractmethod
    def record_cooked_meal(self, household_id: str, entry: dict[str, Any]) -> None:
        """Append a cooked-meal record to history."""

    @abc.abstractmethod
    def list_recent_meals(
        self, household_id: str, *, limit: int = 10
    ) -> list[dict[str, Any]]:
        """Return the most recent cooked meals."""

    @abc.abstractmethod
    def save_shopping_list(
        self, household_id: str, list_id: str, payload: dict[str, Any]
    ) -> None:
        """Persist a generated weekend shopping list."""

    @abc.abstractmethod
    def get_shopping_list(
        self, household_id: str, list_id: str
    ) -> dict[str, Any] | None:
        """Retrieve a saved shopping list by ID."""
