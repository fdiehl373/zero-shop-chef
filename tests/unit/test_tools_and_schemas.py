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

"""Unit tests for tool schemas, docstrings, guided errors, and kitchen logic."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from google.adk.tools import FunctionTool

from app import tools
from app.schemas import TOOL_SCHEMA_REGISTRY, export_tool_json_schemas
from app.storage import get_kitchen_store

ALL_TOOL_FUNCS = [
    tools.list_kitchen_inventory,
    tools.add_or_update_inventory_items,
    tools.parse_grocery_receipt_text,
    tools.commit_receipt_inventory_batch,
    tools.deduct_cooked_meal_ingredients,
    tools.purge_expired_inventory_items,
    tools.search_recipes_by_ingredients,
    tools.lookup_pantry_substitutions,
    tools.validate_meal_plan_constraints,
    tools.generate_weekend_shopping_list,
    tools.export_weekend_shopping_list,
    tools.get_household_preferences,
    tools.record_meal_feedback,
    tools.add_household_allergen,
    tools.remove_household_allergen,
]


def test_every_tool_has_docstring_strict_schema_and_clean_declaration() -> None:
    schemas = export_tool_json_schemas()
    assert set(schemas.keys()) == {fn.__name__ for fn in ALL_TOOL_FUNCS}
    assert len(TOOL_SCHEMA_REGISTRY) == 15

    for fn in ALL_TOOL_FUNCS:
        doc = fn.__doc__ or ""
        assert len(doc.strip()) > 60, f"Missing docstring on {fn.__name__}"
        assert "Returns:" in doc, f"Missing Returns section on {fn.__name__}"
        assert "tool_context" not in doc, f"tool_context leaked in {fn.__name__} doc"

        entry = schemas[fn.__name__]
        assert entry["input"].get("additionalProperties") is False
        assert entry["output"].get("additionalProperties") is False
        assert entry["error"].get("additionalProperties") is False

        decl = FunctionTool(fn)._get_declaration()
        assert decl is not None
        if decl.parameters_json_schema:
            props = list((decl.parameters_json_schema.get("properties") or {}).keys())
        elif decl.parameters:
            props = list((decl.parameters.properties or {}).keys())
        else:
            props = []
        assert "tool_context" not in props, (
            f"tool_context leaked in {fn.__name__}: {props}"
        )
        if fn.__name__ != "get_household_preferences":
            assert props, f"Expected declared parameters for {fn.__name__}"

    # Enum-constrained parameters must expose explicit JSON Schema `enum` lists.
    expected_enums = {
        (tools.list_kitchen_inventory, "tier"): ["all", "fridge", "freezer", "pantry"],
        (tools.add_or_update_inventory_items, "mode"): ["merge", "replace"],
        (tools.export_weekend_shopping_list, "destination"): [
            "local_markdown",
            "local_json",
            "webhook",
        ],
        (tools.add_household_allergen, "severity"): [
            "severe",
            "moderate",
            "intolerance",
        ],
    }
    for (fn, param), values in expected_enums.items():
        schema = FunctionTool(fn)._get_declaration().parameters_json_schema or {}
        assert schema["properties"][param].get("enum") == values


def test_inventory_listing_and_household_isolation(tool_ctx: Any) -> None:
    res = tools.list_kitchen_inventory(tool_context=tool_ctx)
    assert res["status"] == "success"
    assert res["expired_count"] == 1
    assert res["low_stock_count"] >= 1
    names = {i["name"] for i in res["items"]}
    assert {"chicken breast", "spinach", "pasta", "rice", "olive oil"} <= names

    # Mutating household-alpha must not leak to household-beta.
    tools.add_or_update_inventory_items(
        items=[{"name": "broccoli", "quantity": 500, "unit": "g", "tier": "fridge"}],
        tool_context=tool_ctx,
    )
    other_ctx = SimpleNamespace(user_id="household-beta", state={})
    other = tools.list_kitchen_inventory(tool_context=other_ctx)
    assert "broccoli" not in {i["name"] for i in other["items"]}


def test_inventory_invalid_args_return_guided_error(tool_ctx: Any) -> None:
    bad_tier = tools.list_kitchen_inventory(tier="garage", tool_context=tool_ctx)
    assert bad_tier["status"] == "error"
    assert bad_tier["error_code"] == "INVALID_ARGUMENTS"
    assert bad_tier["recovery_hint"]

    bad_extra = tools.add_or_update_inventory_items(
        items=[{"name": "apple", "quantity": 2, "unit": "pcs", "unexpected": 123}],
        tool_context=tool_ctx,
    )
    assert bad_extra["status"] == "error"
    assert bad_extra["error_code"] == "INVALID_ARGUMENTS"

    bad_date = tools.add_or_update_inventory_items(
        items=[
            {"name": "apple", "quantity": 2, "unit": "pcs", "expires_on": "12/31/2026"}
        ],
        tool_context=tool_ctx,
    )
    assert bad_date["status"] == "error"


def test_add_merge_converts_metric_and_keeps_earliest_expiry(tool_ctx: Any) -> None:
    future = (dt.date.today() + dt.timedelta(days=10)).isoformat()
    res = tools.add_or_update_inventory_items(
        items=[
            {
                "name": "baby spinach",
                "quantity": 0.1,
                "unit": "kg",
                "tier": "fridge",
                "expires_on": future,
            }
        ],
        mode="merge",
        tool_context=tool_ctx,
    )
    assert res["status"] == "success"
    item = res["items"][0]
    assert item["name"] == "spinach"
    assert item["quantity"] == pytest.approx(300.0)
    assert item["unit"] == "g"
    # Earlier seeded expiry (+1 day) is preserved over +10 days.
    assert item["days_until_expiry"] == 1


def test_receipt_parse_scrubs_pii_and_commit_is_idempotent(tool_ctx: Any) -> None:
    receipt = """
    FRESH MART SUPERMARKET
    Customer: Alex Morgan
    Email: alex.morgan@example.com
    Phone: +1 415-555-0192
    Address: 742 Evergreen Terrace
    Loyalty ID: LM-99887766
    VISA **** 4242
    --------------------------------
    2x Zucchini 1.98
    Coconut Milk 1 can 1.89
    Feta Cheese 200g 2.99
    Paper Towels 3.50
    MYS ITEM 4421 4.10
    TOTAL 14.46
    Thank you!
    """
    parsed = tools.parse_grocery_receipt_text(receipt, tool_context=tool_ctx)
    assert parsed["status"] == "success"
    batch_id = parsed["batch_id"]
    assert parsed["pii_redacted_counts"].get("EMAIL", 0) >= 1
    assert parsed["pii_redacted_counts"].get("LOYALTY_ID", 0) >= 1
    assert parsed["pii_redacted_counts"].get("CARD_MASKED", 0) >= 1

    staged_names = {i["name"] for i in parsed["staged_items"]}
    assert {"zucchini", "coconut milk", "feta"} <= staged_names
    assert "paper towels" not in staged_names
    assert parsed["low_confidence_items"]  # MYS ITEM 4421 flagged

    # Ensure raw PII was never stored in SQLite.
    stored = get_kitchen_store().get_staged_receipt("household-alpha", batch_id)
    blob = json.dumps(stored)
    for leak in (
        "alex.morgan@example.com",
        "LM-99887766",
        "4242",
        "Alex Morgan",
        "555-0192",
    ):
        assert leak not in blob

    # Inventory is NOT modified before commit.
    assert get_kitchen_store().get_inventory_item("household-alpha", "feta") is None

    committed = tools.commit_receipt_inventory_batch(
        batch_id=batch_id,
        exclude_item_names=parsed["low_confidence_items"],
        tool_context=tool_ctx,
    )
    assert committed["status"] == "success"
    assert committed["excluded_count"] == len(parsed["low_confidence_items"])
    assert get_kitchen_store().get_inventory_item("household-alpha", "feta") is not None

    # Double commit returns a guided error instead of double-counting.
    again = tools.commit_receipt_inventory_batch(
        batch_id=batch_id, tool_context=tool_ctx
    )
    assert again["status"] == "error"
    assert again["error_code"] == "RECEIPT_BATCH_ALREADY_COMMITTED"


def test_deduct_cooked_meal_flags_low_staple_and_rejects_unit_mismatch(
    tool_ctx: Any,
) -> None:
    mismatch = tools.deduct_cooked_meal_ingredients(
        meal_name="Pasta",
        ingredients=[{"name": "pasta", "quantity": 2, "unit": "pcs"}],
        tool_context=tool_ctx,
    )
    assert mismatch["status"] == "error"
    assert mismatch["error_code"] == "UNIT_MISMATCH"
    # Unchanged on error.
    assert (
        get_kitchen_store().get_inventory_item("household-alpha", "pasta")["quantity"]
        == 500
    )

    ok = tools.deduct_cooked_meal_ingredients(
        meal_name="Garlic Chickpea & Spinach Pasta",
        ingredients=[
            {"name": "pasta", "quantity": 200, "unit": "g"},
            {"name": "spinach", "quantity": 200, "unit": "g"},
            {"name": "olive oil", "quantity": 2, "unit": "tbsp"},
        ],
        tool_context=tool_ctx,
    )
    assert ok["status"] == "success"
    assert "pasta" in ok["newly_low_staples"]
    assert "spinach" in ok["depleted_items"]
    assert get_kitchen_store().get_inventory_item("household-alpha", "spinach") is None


def test_purge_expired_refuses_fresh_items(tool_ctx: Any) -> None:
    fresh = tools.purge_expired_inventory_items(
        item_names=["spinach"], tool_context=tool_ctx
    )
    assert fresh["status"] == "error"
    assert fresh["error_code"] == "NO_EXPIRED_ITEMS_MATCHED"

    purged = tools.purge_expired_inventory_items(tool_context=tool_ctx)
    assert purged["status"] == "success"
    assert purged["purged_items"] == ["chicken breast"]
    assert (
        get_kitchen_store().get_inventory_item("household-alpha", "chicken breast")
        is None
    )


def test_search_recipes_excludes_allergens_and_expired_high_risk(tool_ctx: Any) -> None:
    res = tools.search_recipes_by_ingredients(
        query="quick pasta", max_prep_minutes=20, tool_context=tool_ctx
    )
    assert res["status"] == "success"
    assert "peanuts" in res["active_allergens_excluded"]
    assert "chicken breast" in res["expired_high_risk_excluded"]
    zero_ids = {m["recipe_id"] for m in res["zero_shop_matches"]}
    unlock_ids = {m["recipe_id"] for m in res["unlock_matches"]}
    assert "spicy-peanut-noodles" not in zero_ids | unlock_ids
    assert "satay-tofu-rice-bowl" not in zero_ids | unlock_ids
    assert "paprika-chicken-pepper-skillet" not in zero_ids
    assert "garlic-chickpea-spinach-pasta" in zero_ids
    assert all(m["prep_minutes"] <= 20 for m in res["zero_shop_matches"])


def test_substitutions_filter_by_stock_and_allergens(tool_ctx: Any) -> None:
    res = tools.lookup_pantry_substitutions("heavy cream", tool_context=tool_ctx)
    assert res["status"] == "success"
    assert res["options"]
    assert all(o["all_in_stock"] for o in res["options"])

    # Add dairy allergy -> yogurt/milk swaps must be excluded.
    tools.add_household_allergen("dairy", severity="severe", tool_context=tool_ctx)
    after = tools.lookup_pantry_substitutions(
        "cream", only_in_stock=False, tool_context=tool_ctx
    )
    assert after["excluded_for_allergens"]
    assert all("yogurt" not in o["substitute"].lower() for o in after["options"])

    missing = tools.lookup_pantry_substitutions("saffron", tool_context=tool_ctx)
    assert missing["status"] == "error"
    assert missing["error_code"] == "NO_SUBSTITUTION_FOUND"


def test_validate_meal_plan_constraints_catches_all_rules(tool_ctx: Any) -> None:
    res = tools.validate_meal_plan_constraints(
        meals=[
            {
                "day_or_slot": "Monday",
                "title": "Tofu Satay Bowl",
                "prep_minutes": 25,
                "max_allowed_minutes": 20,
                "ingredients": ["tofu", "rice", "satay sauce"],
            },
            {
                "day_or_slot": "Tuesday",
                "title": "Chicken Skillet",
                "prep_minutes": 20,
                "ingredients": ["chicken breast", "truffle oil"],
            },
            {
                "day_or_slot": "Unlock",
                "title": "Too Many Unlocks",
                "prep_minutes": 15,
                "ingredients": ["pasta", "feta", "coconut milk", "tortillas"],
                "is_unlock_option": True,
                "declared_unlock_items": ["feta", "coconut milk", "tortillas"],
            },
        ],
        tool_context=tool_ctx,
    )
    assert res["passed"] is False
    rules = {v["rule"] for v in res["violations"]}
    assert rules == {
        "allergen",
        "expired_high_risk",
        "unowned_ingredient",
        "too_many_unlock_items",
        "time_budget",
    }


def test_shopping_list_generation_and_exports_with_ssrf_guard(
    tool_ctx: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    gen = tools.generate_weekend_shopping_list(
        extra_items=["tortillas", "roasted peanuts"],
        tool_context=tool_ctx,
    )
    assert gen["status"] == "success"
    assert "peanuts" in gen["skipped_allergens"]
    flat = {i["name"] for items in gen["by_category"].values() for i in items}
    assert {"olive oil", "chicken breast", "tortillas"} <= flat

    md = tools.export_weekend_shopping_list(
        gen["list_id"], destination="local_markdown", tool_context=tool_ctx
    )
    assert md["status"] == "success"
    assert Path(md["location"]).exists()
    assert "olive oil" in Path(md["location"]).read_text(encoding="utf-8")

    # Unconfigured webhook -> guided error.
    no_wh = tools.export_weekend_shopping_list(
        gen["list_id"], destination="webhook", tool_context=tool_ctx
    )
    assert no_wh["error_code"] == "WEBHOOK_NOT_CONFIGURED"

    # SSRF / non-HTTPS webhook -> blocked.
    monkeypatch.setenv("SHOPPING_LIST_WEBHOOK_URL", "http://169.254.169.254/latest")
    blocked = tools.export_weekend_shopping_list(
        gen["list_id"], destination="webhook", tool_context=tool_ctx
    )
    assert blocked["error_code"] == "WEBHOOK_URL_BLOCKED"

    # Valid HTTPS webhook -> HMAC-signed POST, path redacted in output.
    monkeypatch.setenv(
        "SHOPPING_LIST_WEBHOOK_URL", "https://hooks.example.com/secret-path"
    )
    monkeypatch.setenv("SHOPPING_LIST_WEBHOOK_SECRET", "test-signing-key")
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    with (
        patch(
            "app.tools.socket.getaddrinfo",
            return_value=[(0, 0, 0, "", ("93.184.216.34", 443))],
        ),
        patch("app.tools.httpx.Client") as mock_client_cls,
    ):
        mock_client = mock_client_cls.return_value.__enter__.return_value
        mock_client.post.return_value = mock_resp
        sent = tools.export_weekend_shopping_list(
            gen["list_id"], destination="webhook", tool_context=tool_ctx
        )
        assert sent["status"] == "success"
        assert sent["signed"] is True
        assert "secret-path" not in sent["location"]
        _, kwargs = mock_client.post.call_args
        assert kwargs["headers"]["X-Webhook-Signature"].startswith("sha256=")


def test_allergen_add_and_remove(tool_ctx: Any) -> None:
    added = tools.add_household_allergen(
        "sesame", "moderate", "contact me@example.com", tool_context=tool_ctx
    )
    assert added["action"] == "added"
    sesame = next(a for a in added["active_allergens"] if a["allergen"] == "sesame")
    assert "me@example.com" not in sesame["notes"]

    removed = tools.remove_household_allergen(
        "sesame", "Cleared by doctor", tool_context=tool_ctx
    )
    assert removed["action"] == "removed"

    missing = tools.remove_household_allergen(
        "sesame", "Duplicate", tool_context=tool_ctx
    )
    assert missing["error_code"] == "ALLERGEN_NOT_FOUND"
