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

"""Google Cloud Firestore implementation of ``KitchenStore`` for GCP deployments.

Uses Firestore Native mode (serverless, scales to zero) with per-household
subcollections and Firestore ``Vector`` embeddings for semantic recipe search,
falling back to in-process cosine similarity if a Firestore vector index has not
been provisioned yet.
"""

from __future__ import annotations

import datetime as dt
import hashlib
from typing import Any

from app.data.seed_catalog import SEED_RECIPES, build_demo_household_seed
from app.observability.logging import get_logger
from app.observability.tracing import traced_span
from app.storage.base import KitchenStore
from app.storage.embeddings import (
    EmbeddingProvider,
    LocalHashEmbeddingProvider,
    cosine_similarity,
    recipe_to_document,
)

logger = get_logger(__name__)


def _utcnow() -> str:
    return dt.datetime.now(dt.UTC).isoformat()


def _doc_id(raw: str) -> str:
    return raw.replace("/", "_").strip()


class FirestoreKitchenStore(KitchenStore):
    """Firestore-backed ``KitchenStore`` for Agent Runtime / Cloud Run."""

    def __init__(
        self,
        *,
        project_id: str | None = None,
        database: str = "(default)",
        embedder: EmbeddingProvider | None = None,
        seed_demo_data: bool = True,
        client: Any | None = None,
    ) -> None:
        if client is None:
            from google.cloud import firestore

            client = firestore.Client(project=project_id, database=database)
        self._client = client
        self._embedder = embedder or LocalHashEmbeddingProvider()
        self._seed_demo_data = seed_demo_data
        self._recipes_seeded = False

    def _household_ref(self, household_id: str) -> Any:
        return self._client.collection("households").document(_doc_id(household_id))

    def _ensure_recipes_seeded(self) -> None:
        if self._recipes_seeded:
            return
        from google.cloud.firestore_v1.vector import Vector

        col = self._client.collection("recipes")
        for recipe in SEED_RECIPES:
            ref = col.document(recipe["recipe_id"])
            snap = ref.get()
            if (
                snap.exists
                and (snap.to_dict() or {}).get("embedding_model") == self._embedder.name
            ):
                continue
            vec = self._embedder.embed(recipe_to_document(recipe))
            ref.set(
                {
                    "payload": recipe,
                    "embedding_model": self._embedder.name,
                    "embedding": Vector(vec),
                    "embedding_list": vec,
                }
            )
        self._recipes_seeded = True

    def ensure_household_seeded(self, household_id: str) -> None:
        ref = self._household_ref(household_id)
        if ref.get().exists:
            return
        now = _utcnow()
        if not self._seed_demo_data:
            ref.set({"dietary_rules": [], "created_at": now})
            return
        seed = build_demo_household_seed()
        batch = self._client.batch()
        batch.set(ref, {"dietary_rules": seed["dietary_rules"], "created_at": now})
        for item in seed["inventory"]:
            batch.set(
                ref.collection("inventory").document(_doc_id(item["name"])),
                {**item, "updated_at": now},
            )
        for allergen in seed["allergens"]:
            batch.set(
                ref.collection("allergens").document(_doc_id(allergen["allergen"])),
                {**allergen, "updated_at": now},
            )
        for mem in seed["taste_memories"]:
            key = hashlib.sha256(
                f"{mem['category']}::{mem['value']}".encode()
            ).hexdigest()[:24]
            batch.set(
                ref.collection("taste_memories").document(key),
                {**mem, "updated_at": now},
            )
        batch.commit()

    def list_inventory(self, household_id: str) -> list[dict[str, Any]]:
        self.ensure_household_seeded(household_id)
        with traced_span(
            "storage.firestore.list_inventory", {"db.system": "firestore"}
        ):
            docs = self._household_ref(household_id).collection("inventory").stream()
            items = [d.to_dict() or {} for d in docs]
        items.sort(key=lambda x: (x.get("tier", ""), x.get("name", "")))
        return items

    def get_inventory_item(
        self, household_id: str, canonical_name: str
    ) -> dict[str, Any] | None:
        self.ensure_household_seeded(household_id)
        snap = (
            self._household_ref(household_id)
            .collection("inventory")
            .document(_doc_id(canonical_name))
            .get()
        )
        return snap.to_dict() if snap.exists else None

    def upsert_inventory_item(
        self, household_id: str, item: dict[str, Any]
    ) -> dict[str, Any]:
        self.ensure_household_seeded(household_id)
        clean = {**item, "quantity": round(float(item["quantity"]), 3)}
        with traced_span(
            "storage.firestore.upsert_inventory", {"db.system": "firestore"}
        ):
            self._household_ref(household_id).collection("inventory").document(
                _doc_id(clean["name"])
            ).set({**clean, "updated_at": _utcnow()})
        return clean

    def delete_inventory_items(
        self, household_id: str, canonical_names: list[str]
    ) -> list[str]:
        self.ensure_household_seeded(household_id)
        removed: list[str] = []
        col = self._household_ref(household_id).collection("inventory")
        for name in canonical_names:
            ref = col.document(_doc_id(name))
            if ref.get().exists:
                ref.delete()
                removed.append(name)
        return sorted(removed)

    def save_staged_receipt(
        self, household_id: str, batch_id: str, payload: dict[str, Any]
    ) -> None:
        self.ensure_household_seeded(household_id)
        self._household_ref(household_id).collection("staged_receipts").document(
            _doc_id(batch_id)
        ).set({**payload, "committed": False, "created_at": _utcnow()})

    def get_staged_receipt(
        self, household_id: str, batch_id: str
    ) -> dict[str, Any] | None:
        self.ensure_household_seeded(household_id)
        snap = (
            self._household_ref(household_id)
            .collection("staged_receipts")
            .document(_doc_id(batch_id))
            .get()
        )
        return snap.to_dict() if snap.exists else None

    def mark_staged_receipt_committed(self, household_id: str, batch_id: str) -> None:
        self._household_ref(household_id).collection("staged_receipts").document(
            _doc_id(batch_id)
        ).update({"committed": True})

    def list_recipes(self) -> list[dict[str, Any]]:
        self._ensure_recipes_seeded()
        return [
            (d.to_dict() or {})["payload"]
            for d in self._client.collection("recipes").stream()
            if (d.to_dict() or {}).get("payload")
        ]

    def search_recipes_semantic(
        self, query: str, *, top_k: int = 20
    ) -> list[tuple[dict[str, Any], float]]:
        self._ensure_recipes_seeded()
        col = self._client.collection("recipes")
        if not query.strip():
            return [(r, 0.0) for r in self.list_recipes()[:top_k]]
        q_vec = self._embedder.embed(query)
        with traced_span(
            "storage.firestore.search_recipes_semantic", {"db.system": "firestore"}
        ):
            try:
                from google.cloud.firestore_v1.base_vector_query import DistanceMeasure
                from google.cloud.firestore_v1.vector import Vector

                results = col.find_nearest(
                    vector_field="embedding",
                    query_vector=Vector(q_vec),
                    distance_measure=DistanceMeasure.COSINE,
                    limit=top_k,
                    distance_result_field="vector_distance",
                ).stream()
                out: list[tuple[dict[str, Any], float]] = []
                for doc in results:
                    data = doc.to_dict() or {}
                    dist = float(data.get("vector_distance", 1.0))
                    out.append((data["payload"], max(0.0, 1.0 - dist)))
                if out:
                    return out
            except Exception as exc:
                logger.info(
                    "firestore.vector_search_fallback",
                    error_type=type(exc).__name__,
                )
            scored = []
            for doc in col.stream():
                data = doc.to_dict() or {}
                if "payload" not in data:
                    continue
                vec = data.get("embedding_list") or []
                scored.append(
                    (data["payload"], max(0.0, cosine_similarity(q_vec, vec)))
                )
            scored.sort(key=lambda pair: pair[1], reverse=True)
            return scored[:top_k]

    def get_allergens(self, household_id: str) -> list[dict[str, str]]:
        self.ensure_household_seeded(household_id)
        docs = self._household_ref(household_id).collection("allergens").stream()
        rows = [
            {
                "allergen": str((d.to_dict() or {}).get("allergen", "")),
                "severity": str((d.to_dict() or {}).get("severity", "severe")),
                "notes": str((d.to_dict() or {}).get("notes", "")),
            }
            for d in docs
        ]
        rows.sort(key=lambda x: x["allergen"])
        return rows

    def upsert_allergen(
        self, household_id: str, allergen: str, severity: str, notes: str
    ) -> str:
        self.ensure_household_seeded(household_id)
        ref = (
            self._household_ref(household_id)
            .collection("allergens")
            .document(_doc_id(allergen))
        )
        existed = ref.get().exists
        ref.set(
            {
                "allergen": allergen,
                "severity": severity,
                "notes": notes,
                "updated_at": _utcnow(),
            }
        )
        return "updated" if existed else "added"

    def delete_allergen(self, household_id: str, allergen: str) -> bool:
        self.ensure_household_seeded(household_id)
        ref = (
            self._household_ref(household_id)
            .collection("allergens")
            .document(_doc_id(allergen))
        )
        if not ref.get().exists:
            return False
        ref.delete()
        return True

    def get_dietary_rules(self, household_id: str) -> list[str]:
        self.ensure_household_seeded(household_id)
        snap = self._household_ref(household_id).get()
        return list((snap.to_dict() or {}).get("dietary_rules", []))

    def save_feedback(self, household_id: str, feedback: dict[str, Any]) -> None:
        self.ensure_household_seeded(household_id)
        self._household_ref(household_id).collection("meal_feedback").document(
            _doc_id(feedback["feedback_id"])
        ).set(feedback)

    def upsert_taste_memories(
        self, household_id: str, memories: list[dict[str, Any]]
    ) -> int:
        self.ensure_household_seeded(household_id)
        col = self._household_ref(household_id).collection("taste_memories")
        now = _utcnow()
        count = 0
        for mem in memories:
            category = str(mem["category"]).strip().lower()
            value = str(mem["value"]).strip()
            if not value:
                continue
            key = (
                "spice_preference"
                if category == "spice_preference"
                else hashlib.sha256(f"{category}::{value}".encode()).hexdigest()[:24]
            )
            col.document(key).set(
                {
                    "category": category,
                    "value": value,
                    "source_meal": str(mem.get("source_meal", "")),
                    "confidence": float(mem.get("confidence", 0.85)),
                    "updated_at": now,
                }
            )
            count += 1
        return count

    def list_taste_memories(self, household_id: str) -> list[dict[str, Any]]:
        self.ensure_household_seeded(household_id)
        docs = self._household_ref(household_id).collection("taste_memories").stream()
        rows = [d.to_dict() or {} for d in docs]
        rows.sort(key=lambda x: str(x.get("updated_at", "")), reverse=True)
        return rows

    def record_cooked_meal(self, household_id: str, entry: dict[str, Any]) -> None:
        self.ensure_household_seeded(household_id)
        self._household_ref(household_id).collection("cooked_meals").add(
            {**entry, "cooked_at": entry.get("cooked_at", _utcnow())}
        )

    def list_recent_meals(
        self, household_id: str, *, limit: int = 10
    ) -> list[dict[str, Any]]:
        self.ensure_household_seeded(household_id)
        docs = self._household_ref(household_id).collection("cooked_meals").stream()
        rows = [d.to_dict() or {} for d in docs]
        rows.sort(key=lambda x: str(x.get("cooked_at", "")), reverse=True)
        return rows[:limit]

    def save_shopping_list(
        self, household_id: str, list_id: str, payload: dict[str, Any]
    ) -> None:
        self.ensure_household_seeded(household_id)
        self._household_ref(household_id).collection("shopping_lists").document(
            _doc_id(list_id)
        ).set(payload)

    def get_shopping_list(
        self, household_id: str, list_id: str
    ) -> dict[str, Any] | None:
        self.ensure_household_seeded(household_id)
        snap = (
            self._household_ref(household_id)
            .collection("shopping_lists")
            .document(_doc_id(list_id))
            .get()
        )
        return snap.to_dict() if snap.exists else None
