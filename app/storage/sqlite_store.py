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

"""SQLAlchemy-backed persistent SQLite implementation of ``KitchenStore``.

Provides durable local persistence for inventory, staged receipts, allergens,
taste memories, meal history, shopping lists, and a vector-indexed recipe
catalog with cosine-similarity retrieval.
"""

from __future__ import annotations

import datetime as dt
import json
import threading
from pathlib import Path
from typing import Any

from sqlalchemy import (
    Boolean,
    Column,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    and_,
    create_engine,
    delete,
    event,
    select,
    update,
)
from sqlalchemy.engine import Engine

from app.data.seed_catalog import SEED_RECIPES, build_demo_household_seed
from app.observability.tracing import traced_span
from app.storage.base import KitchenStore
from app.storage.embeddings import (
    EmbeddingProvider,
    LocalHashEmbeddingProvider,
    cosine_similarity,
    recipe_to_document,
)

_metadata = MetaData()

_households = Table(
    "households",
    _metadata,
    Column("household_id", String(128), primary_key=True),
    Column("dietary_rules_json", Text, nullable=False, default="[]"),
    Column("created_at", String(64), nullable=False),
)

_inventory = Table(
    "inventory_items",
    _metadata,
    Column("household_id", String(128), primary_key=True),
    Column("name", String(128), primary_key=True),
    Column("quantity", Float, nullable=False),
    Column("unit", String(32), nullable=False),
    Column("tier", String(32), nullable=False),
    Column("category", String(64), nullable=False),
    Column("expires_on", String(32), nullable=True),
    Column("risk_class", String(16), nullable=False, default="low"),
    Column("low_stock_threshold", Float, nullable=True),
    Column("is_staple", Boolean, nullable=False, default=False),
    Column("updated_at", String(64), nullable=False),
)

_staged_receipts = Table(
    "staged_receipts",
    _metadata,
    Column("household_id", String(128), primary_key=True),
    Column("batch_id", String(128), primary_key=True),
    Column("payload_json", Text, nullable=False),
    Column("committed", Boolean, nullable=False, default=False),
    Column("created_at", String(64), nullable=False),
)

_recipes = Table(
    "recipes",
    _metadata,
    Column("recipe_id", String(128), primary_key=True),
    Column("payload_json", Text, nullable=False),
    Column("embedding_model", String(128), nullable=False),
    Column("embedding_json", Text, nullable=False),
)

_allergens = Table(
    "allergens",
    _metadata,
    Column("household_id", String(128), primary_key=True),
    Column("allergen", String(64), primary_key=True),
    Column("severity", String(32), nullable=False),
    Column("notes", Text, nullable=False, default=""),
    Column("updated_at", String(64), nullable=False),
)

_feedback = Table(
    "meal_feedback",
    _metadata,
    Column("feedback_id", String(128), primary_key=True),
    Column("household_id", String(128), nullable=False, index=True),
    Column("payload_json", Text, nullable=False),
    Column("created_at", String(64), nullable=False),
)

_taste_memories = Table(
    "taste_memories",
    _metadata,
    Column("household_id", String(128), primary_key=True),
    Column("category", String(32), primary_key=True),
    Column("value", String(256), primary_key=True),
    Column("source_meal", String(128), nullable=False, default=""),
    Column("confidence", Float, nullable=False, default=0.8),
    Column("updated_at", String(64), nullable=False),
)

_cooked_meals = Table(
    "cooked_meals",
    _metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("household_id", String(128), nullable=False, index=True),
    Column("payload_json", Text, nullable=False),
    Column("cooked_at", String(64), nullable=False),
)

_shopping_lists = Table(
    "shopping_lists",
    _metadata,
    Column("household_id", String(128), primary_key=True),
    Column("list_id", String(128), primary_key=True),
    Column("payload_json", Text, nullable=False),
    Column("created_at", String(64), nullable=False),
)


def _utcnow() -> str:
    return dt.datetime.now(dt.UTC).isoformat()


class SqliteKitchenStore(KitchenStore):
    """Thread-safe SQLite implementation of ``KitchenStore``."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        embedder: EmbeddingProvider | None = None,
        seed_demo_data: bool = True,
    ) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._embedder = embedder or LocalHashEmbeddingProvider()
        self._seed_demo_data = seed_demo_data
        self._lock = threading.RLock()
        self._engine: Engine = create_engine(
            f"sqlite:///{self._db_path}",
            connect_args={"check_same_thread": False, "timeout": 30},
            future=True,
        )

        @event.listens_for(self._engine, "connect")
        def _set_sqlite_pragma(dbapi_conn: Any, _record: Any) -> None:
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.close()

        _metadata.create_all(self._engine)
        self._ensure_recipes_seeded()

    def _ensure_recipes_seeded(self) -> None:
        with self._lock, self._engine.begin() as conn:
            existing = {
                row.recipe_id: row.embedding_model
                for row in conn.execute(
                    select(_recipes.c.recipe_id, _recipes.c.embedding_model)
                )
            }
            for recipe in SEED_RECIPES:
                rid = recipe["recipe_id"]
                if existing.get(rid) == self._embedder.name:
                    continue
                vec = self._embedder.embed(recipe_to_document(recipe))
                values = {
                    "recipe_id": rid,
                    "payload_json": json.dumps(recipe),
                    "embedding_model": self._embedder.name,
                    "embedding_json": json.dumps(vec),
                }
                if rid in existing:
                    conn.execute(
                        update(_recipes)
                        .where(_recipes.c.recipe_id == rid)
                        .values(**values)
                    )
                else:
                    conn.execute(_recipes.insert().values(**values))

    def ensure_household_seeded(self, household_id: str) -> None:
        with self._lock, self._engine.begin() as conn:
            row = conn.execute(
                select(_households.c.household_id).where(
                    _households.c.household_id == household_id
                )
            ).first()
            if row is not None:
                return

            now = _utcnow()
            if not self._seed_demo_data:
                conn.execute(
                    _households.insert().values(
                        household_id=household_id,
                        dietary_rules_json="[]",
                        created_at=now,
                    )
                )
                return

            seed = build_demo_household_seed()
            conn.execute(
                _households.insert().values(
                    household_id=household_id,
                    dietary_rules_json=json.dumps(seed["dietary_rules"]),
                    created_at=now,
                )
            )
            for item in seed["inventory"]:
                conn.execute(
                    _inventory.insert().values(
                        household_id=household_id,
                        name=item["name"],
                        quantity=float(item["quantity"]),
                        unit=item["unit"],
                        tier=item["tier"],
                        category=item["category"],
                        expires_on=item["expires_on"],
                        risk_class=item["risk_class"],
                        low_stock_threshold=item["low_stock_threshold"],
                        is_staple=bool(item["is_staple"]),
                        updated_at=now,
                    )
                )
            for allergen in seed["allergens"]:
                conn.execute(
                    _allergens.insert().values(
                        household_id=household_id,
                        allergen=allergen["allergen"],
                        severity=allergen["severity"],
                        notes=allergen["notes"],
                        updated_at=now,
                    )
                )
            for mem in seed["taste_memories"]:
                conn.execute(
                    _taste_memories.insert().values(
                        household_id=household_id,
                        category=mem["category"],
                        value=mem["value"],
                        source_meal=mem["source_meal"],
                        confidence=float(mem["confidence"]),
                        updated_at=now,
                    )
                )

    @staticmethod
    def _row_to_item(row: Any) -> dict[str, Any]:
        return {
            "name": row.name,
            "quantity": float(row.quantity),
            "unit": row.unit,
            "tier": row.tier,
            "category": row.category,
            "expires_on": row.expires_on,
            "risk_class": row.risk_class,
            "low_stock_threshold": (
                float(row.low_stock_threshold)
                if row.low_stock_threshold is not None
                else None
            ),
            "is_staple": bool(row.is_staple),
        }

    def list_inventory(self, household_id: str) -> list[dict[str, Any]]:
        self.ensure_household_seeded(household_id)
        with traced_span("storage.sqlite.list_inventory", {"db.system": "sqlite"}):
            with self._lock, self._engine.connect() as conn:
                rows = conn.execute(
                    select(_inventory)
                    .where(_inventory.c.household_id == household_id)
                    .order_by(_inventory.c.tier, _inventory.c.name)
                ).all()
            return [self._row_to_item(r) for r in rows]

    def get_inventory_item(
        self, household_id: str, canonical_name: str
    ) -> dict[str, Any] | None:
        self.ensure_household_seeded(household_id)
        with self._lock, self._engine.connect() as conn:
            row = conn.execute(
                select(_inventory).where(
                    and_(
                        _inventory.c.household_id == household_id,
                        _inventory.c.name == canonical_name,
                    )
                )
            ).first()
        return self._row_to_item(row) if row is not None else None

    def upsert_inventory_item(
        self, household_id: str, item: dict[str, Any]
    ) -> dict[str, Any]:
        self.ensure_household_seeded(household_id)
        now = _utcnow()
        values = {
            "household_id": household_id,
            "name": item["name"],
            "quantity": round(float(item["quantity"]), 3),
            "unit": item["unit"],
            "tier": item["tier"],
            "category": item["category"],
            "expires_on": item.get("expires_on"),
            "risk_class": item.get("risk_class", "low"),
            "low_stock_threshold": item.get("low_stock_threshold"),
            "is_staple": bool(item.get("is_staple", False)),
            "updated_at": now,
        }
        with traced_span("storage.sqlite.upsert_inventory", {"db.system": "sqlite"}):
            with self._lock, self._engine.begin() as conn:
                exists = conn.execute(
                    select(_inventory.c.name).where(
                        and_(
                            _inventory.c.household_id == household_id,
                            _inventory.c.name == item["name"],
                        )
                    )
                ).first()
                if exists is not None:
                    conn.execute(
                        update(_inventory)
                        .where(
                            and_(
                                _inventory.c.household_id == household_id,
                                _inventory.c.name == item["name"],
                            )
                        )
                        .values(**values)
                    )
                else:
                    conn.execute(_inventory.insert().values(**values))
        return {
            k: v for k, v in values.items() if k not in {"household_id", "updated_at"}
        }

    def delete_inventory_items(
        self, household_id: str, canonical_names: list[str]
    ) -> list[str]:
        self.ensure_household_seeded(household_id)
        if not canonical_names:
            return []
        with traced_span("storage.sqlite.delete_inventory", {"db.system": "sqlite"}):
            with self._lock, self._engine.begin() as conn:
                existing = [
                    r.name
                    for r in conn.execute(
                        select(_inventory.c.name).where(
                            and_(
                                _inventory.c.household_id == household_id,
                                _inventory.c.name.in_(canonical_names),
                            )
                        )
                    ).all()
                ]
                if existing:
                    conn.execute(
                        delete(_inventory).where(
                            and_(
                                _inventory.c.household_id == household_id,
                                _inventory.c.name.in_(existing),
                            )
                        )
                    )
            return sorted(existing)

    def save_staged_receipt(
        self, household_id: str, batch_id: str, payload: dict[str, Any]
    ) -> None:
        self.ensure_household_seeded(household_id)
        with traced_span("storage.sqlite.save_staged_receipt", {"db.system": "sqlite"}):
            with self._lock, self._engine.begin() as conn:
                conn.execute(
                    _staged_receipts.insert().values(
                        household_id=household_id,
                        batch_id=batch_id,
                        payload_json=json.dumps(payload),
                        committed=False,
                        created_at=_utcnow(),
                    )
                )

    def get_staged_receipt(
        self, household_id: str, batch_id: str
    ) -> dict[str, Any] | None:
        self.ensure_household_seeded(household_id)
        with self._lock, self._engine.connect() as conn:
            row = conn.execute(
                select(_staged_receipts).where(
                    and_(
                        _staged_receipts.c.household_id == household_id,
                        _staged_receipts.c.batch_id == batch_id,
                    )
                )
            ).first()
        if row is None:
            return None
        data = json.loads(row.payload_json)
        data["committed"] = bool(row.committed)
        return data

    def mark_staged_receipt_committed(self, household_id: str, batch_id: str) -> None:
        with self._lock, self._engine.begin() as conn:
            conn.execute(
                update(_staged_receipts)
                .where(
                    and_(
                        _staged_receipts.c.household_id == household_id,
                        _staged_receipts.c.batch_id == batch_id,
                    )
                )
                .values(committed=True)
            )

    def list_recipes(self) -> list[dict[str, Any]]:
        with self._lock, self._engine.connect() as conn:
            rows = conn.execute(select(_recipes.c.payload_json)).all()
        return [json.loads(r.payload_json) for r in rows]

    def search_recipes_semantic(
        self, query: str, *, top_k: int = 20
    ) -> list[tuple[dict[str, Any], float]]:
        with traced_span(
            "storage.sqlite.search_recipes_semantic",
            {"db.system": "sqlite", "embedding.backend": self._embedder.name},
        ):
            with self._lock, self._engine.connect() as conn:
                rows = conn.execute(
                    select(_recipes.c.payload_json, _recipes.c.embedding_json)
                ).all()
            if not query.strip():
                return [(json.loads(r.payload_json), 0.0) for r in rows[:top_k]]
            q_vec = self._embedder.embed(query)
            scored = [
                (
                    json.loads(r.payload_json),
                    max(0.0, cosine_similarity(q_vec, json.loads(r.embedding_json))),
                )
                for r in rows
            ]
            scored.sort(key=lambda pair: pair[1], reverse=True)
            return scored[:top_k]

    def get_allergens(self, household_id: str) -> list[dict[str, str]]:
        self.ensure_household_seeded(household_id)
        with self._lock, self._engine.connect() as conn:
            rows = conn.execute(
                select(_allergens)
                .where(_allergens.c.household_id == household_id)
                .order_by(_allergens.c.allergen)
            ).all()
        return [
            {"allergen": r.allergen, "severity": r.severity, "notes": r.notes}
            for r in rows
        ]

    def upsert_allergen(
        self, household_id: str, allergen: str, severity: str, notes: str
    ) -> str:
        self.ensure_household_seeded(household_id)
        now = _utcnow()
        with self._lock, self._engine.begin() as conn:
            exists = conn.execute(
                select(_allergens.c.allergen).where(
                    and_(
                        _allergens.c.household_id == household_id,
                        _allergens.c.allergen == allergen,
                    )
                )
            ).first()
            if exists is not None:
                conn.execute(
                    update(_allergens)
                    .where(
                        and_(
                            _allergens.c.household_id == household_id,
                            _allergens.c.allergen == allergen,
                        )
                    )
                    .values(severity=severity, notes=notes, updated_at=now)
                )
                return "updated"
            conn.execute(
                _allergens.insert().values(
                    household_id=household_id,
                    allergen=allergen,
                    severity=severity,
                    notes=notes,
                    updated_at=now,
                )
            )
            return "added"

    def delete_allergen(self, household_id: str, allergen: str) -> bool:
        self.ensure_household_seeded(household_id)
        with self._lock, self._engine.begin() as conn:
            res = conn.execute(
                delete(_allergens).where(
                    and_(
                        _allergens.c.household_id == household_id,
                        _allergens.c.allergen == allergen,
                    )
                )
            )
            return (res.rowcount or 0) > 0

    def get_dietary_rules(self, household_id: str) -> list[str]:
        self.ensure_household_seeded(household_id)
        with self._lock, self._engine.connect() as conn:
            row = conn.execute(
                select(_households.c.dietary_rules_json).where(
                    _households.c.household_id == household_id
                )
            ).first()
        return json.loads(row.dietary_rules_json) if row is not None else []

    def save_feedback(self, household_id: str, feedback: dict[str, Any]) -> None:
        self.ensure_household_seeded(household_id)
        with traced_span("storage.sqlite.save_feedback", {"db.system": "sqlite"}):
            with self._lock, self._engine.begin() as conn:
                conn.execute(
                    _feedback.insert().values(
                        feedback_id=feedback["feedback_id"],
                        household_id=household_id,
                        payload_json=json.dumps(feedback),
                        created_at=feedback.get("created_at", _utcnow()),
                    )
                )

    def upsert_taste_memories(
        self, household_id: str, memories: list[dict[str, Any]]
    ) -> int:
        self.ensure_household_seeded(household_id)
        if not memories:
            return 0
        now = _utcnow()
        stored = 0
        with traced_span(
            "storage.sqlite.upsert_taste_memories",
            {"db.system": "sqlite", "memory.count": len(memories)},
        ):
            with self._lock, self._engine.begin() as conn:
                for mem in memories:
                    category = str(mem["category"]).strip().lower()
                    value = str(mem["value"]).strip()
                    if not value:
                        continue
                    # Keep a single active spice_preference entry so updates supersede.
                    if category == "spice_preference":
                        conn.execute(
                            delete(_taste_memories).where(
                                and_(
                                    _taste_memories.c.household_id == household_id,
                                    _taste_memories.c.category == "spice_preference",
                                )
                            )
                        )
                    exists = conn.execute(
                        select(_taste_memories.c.value).where(
                            and_(
                                _taste_memories.c.household_id == household_id,
                                _taste_memories.c.category == category,
                                _taste_memories.c.value == value,
                            )
                        )
                    ).first()
                    if exists is not None:
                        conn.execute(
                            update(_taste_memories)
                            .where(
                                and_(
                                    _taste_memories.c.household_id == household_id,
                                    _taste_memories.c.category == category,
                                    _taste_memories.c.value == value,
                                )
                            )
                            .values(
                                source_meal=str(mem.get("source_meal", "")),
                                confidence=float(mem.get("confidence", 0.85)),
                                updated_at=now,
                            )
                        )
                    else:
                        conn.execute(
                            _taste_memories.insert().values(
                                household_id=household_id,
                                category=category,
                                value=value,
                                source_meal=str(mem.get("source_meal", "")),
                                confidence=float(mem.get("confidence", 0.85)),
                                updated_at=now,
                            )
                        )
                    stored += 1
        return stored

    def list_taste_memories(self, household_id: str) -> list[dict[str, Any]]:
        self.ensure_household_seeded(household_id)
        with self._lock, self._engine.connect() as conn:
            rows = conn.execute(
                select(_taste_memories)
                .where(_taste_memories.c.household_id == household_id)
                .order_by(_taste_memories.c.updated_at.desc())
            ).all()
        return [
            {
                "category": r.category,
                "value": r.value,
                "source_meal": r.source_meal,
                "confidence": float(r.confidence),
                "updated_at": r.updated_at,
            }
            for r in rows
        ]

    def record_cooked_meal(self, household_id: str, entry: dict[str, Any]) -> None:
        self.ensure_household_seeded(household_id)
        with self._lock, self._engine.begin() as conn:
            conn.execute(
                _cooked_meals.insert().values(
                    household_id=household_id,
                    payload_json=json.dumps(entry),
                    cooked_at=entry.get("cooked_at", _utcnow()),
                )
            )

    def list_recent_meals(
        self, household_id: str, *, limit: int = 10
    ) -> list[dict[str, Any]]:
        self.ensure_household_seeded(household_id)
        with self._lock, self._engine.connect() as conn:
            rows = conn.execute(
                select(_cooked_meals.c.payload_json)
                .where(_cooked_meals.c.household_id == household_id)
                .order_by(_cooked_meals.c.id.desc())
                .limit(limit)
            ).all()
        return [json.loads(r.payload_json) for r in rows]

    def save_shopping_list(
        self, household_id: str, list_id: str, payload: dict[str, Any]
    ) -> None:
        self.ensure_household_seeded(household_id)
        with traced_span("storage.sqlite.save_shopping_list", {"db.system": "sqlite"}):
            with self._lock, self._engine.begin() as conn:
                conn.execute(
                    _shopping_lists.insert().values(
                        household_id=household_id,
                        list_id=list_id,
                        payload_json=json.dumps(payload),
                        created_at=payload.get("created_at", _utcnow()),
                    )
                )

    def get_shopping_list(
        self, household_id: str, list_id: str
    ) -> dict[str, Any] | None:
        self.ensure_household_seeded(household_id)
        with self._lock, self._engine.connect() as conn:
            row = conn.execute(
                select(_shopping_lists.c.payload_json).where(
                    and_(
                        _shopping_lists.c.household_id == household_id,
                        _shopping_lists.c.list_id == list_id,
                    )
                )
            ).first()
        return json.loads(row.payload_json) if row is not None else None
