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

"""Strict Pydantic v2 input/output schemas and guided error envelopes.

Every tool validates inputs and outputs against ``StrictSchema`` subclasses
(``extra="forbid"``) so malformed LLM arguments are rejected cleanly with
actionable recovery hints rather than raising unhandled exceptions.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

StorageTier = Literal["fridge", "freezer", "pantry"]
RiskClass = Literal["low", "medium", "high"]
ExportDestination = Literal["local_markdown", "local_json", "webhook"]
Unit = Literal[
    "g",
    "kg",
    "ml",
    "l",
    "pcs",
    "tbsp",
    "tsp",
    "cup",
    "can",
    "bunch",
    "pack",
    "clove",
    "slice",
]

_UNIT_ALIASES: dict[str, Unit] = {
    "g": "g",
    "gram": "g",
    "grams": "g",
    "kg": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "ml": "ml",
    "milliliter": "ml",
    "milliliters": "ml",
    "l": "l",
    "liter": "l",
    "liters": "l",
    "litre": "l",
    "litres": "l",
    "pc": "pcs",
    "pcs": "pcs",
    "piece": "pcs",
    "pieces": "pcs",
    "unit": "pcs",
    "units": "pcs",
    "each": "pcs",
    "tbsp": "tbsp",
    "tablespoon": "tbsp",
    "tablespoons": "tbsp",
    "tsp": "tsp",
    "teaspoon": "tsp",
    "teaspoons": "tsp",
    "cup": "cup",
    "cups": "cup",
    "can": "can",
    "cans": "can",
    "tin": "can",
    "bunch": "bunch",
    "bunches": "bunch",
    "pack": "pack",
    "packs": "pack",
    "pkg": "pack",
    "bag": "pack",
    "clove": "clove",
    "cloves": "clove",
    "slice": "slice",
    "slices": "slice",
}


def normalize_unit(raw: str) -> Unit:
    """Normalize common unit synonyms into the canonical ``Unit`` enum."""
    key = raw.strip().lower().rstrip(".")
    if key not in _UNIT_ALIASES:
        allowed = ", ".join(sorted(set(_UNIT_ALIASES.values())))
        raise ValueError(f"Unsupported unit {raw!r}. Allowed units: {allowed}.")
    return _UNIT_ALIASES[key]


def normalize_name(raw: str) -> str:
    """Normalize an ingredient or allergen name for deterministic matching."""
    return " ".join(raw.strip().lower().split())


class StrictSchema(BaseModel):
    """Base schema rejecting unknown keys and trimming surrounding whitespace."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ToolErrorResponse(StrictSchema):
    """Standardized, LLM-actionable error envelope returned by all tools."""

    status: Literal["error"] = "error"
    error_code: str = Field(description="Stable machine-readable error identifier.")
    message: str = Field(description="Clear explanation of what went wrong.")
    recovery_hint: str = Field(
        description="Concrete next step the agent should take to recover."
    )
    details: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional structured context (never contains secrets or raw PII).",
    )


def guided_error(
    error_code: str,
    message: str,
    recovery_hint: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a validated ``ToolErrorResponse`` dictionary."""
    return ToolErrorResponse(
        error_code=error_code,
        message=message,
        recovery_hint=recovery_hint,
        details=details or {},
    ).model_dump(mode="json")


# ---------------------------------------------------------------------------
# Inventory & receipt schemas
# ---------------------------------------------------------------------------


class InventoryItemInput(StrictSchema):
    """Single kitchen item to add or update."""

    name: str = Field(min_length=1, max_length=80, description="Ingredient name.")
    quantity: float = Field(gt=0, le=100_000, description="Positive quantity.")
    unit: str = Field(default="pcs", description="Canonical unit (g, ml, pcs, etc.).")
    tier: StorageTier = Field(
        default="fridge", description="Storage location: fridge, freezer, or pantry."
    )
    category: str = Field(
        default="general",
        max_length=40,
        description="Grocery category (produce, dairy, protein, pantry, spice, etc.).",
    )
    expires_on: str | None = Field(
        default=None,
        description="Optional ISO-8601 expiry date (YYYY-MM-DD) for perishables.",
    )
    risk_class: RiskClass | None = Field(
        default=None,
        description="Food-safety risk if expired (low, medium, high). Auto-inferred if omitted.",
    )
    low_stock_threshold: float | None = Field(
        default=None,
        ge=0,
        description="Optional threshold below which a staple is flagged as low stock.",
    )
    is_staple: bool = Field(
        default=False,
        description="True for always-on pantry basics (salt, flour, pasta, rice, oil).",
    )

    @field_validator("unit")
    @classmethod
    def _check_unit(cls, value: str) -> str:
        return normalize_unit(value)

    @field_validator("expires_on")
    @classmethod
    def _check_date(cls, value: str | None) -> str | None:
        if value is None or value == "":
            return None
        try:
            return dt.date.fromisoformat(value).isoformat()
        except ValueError as exc:
            raise ValueError(
                f"Invalid expires_on date {value!r}; expected YYYY-MM-DD."
            ) from exc


class InventoryItemRecord(StrictSchema):
    """Persisted inventory item enriched with live expiry and stock flags."""

    name: str
    quantity: float
    unit: Unit
    tier: StorageTier
    category: str
    expires_on: str | None = None
    risk_class: RiskClass = "low"
    low_stock_threshold: float | None = None
    is_staple: bool = False
    days_until_expiry: int | None = None
    is_expired: bool = False
    is_low_stock: bool = False


class ListInventoryInput(StrictSchema):
    """Arguments for ``list_kitchen_inventory``."""

    tier: Literal["all", "fridge", "freezer", "pantry"] = "all"
    expiring_within_days: int | None = Field(default=None, ge=0, le=365)
    only_low_stock: bool = False
    include_expired: bool = True


class ListInventoryOutput(StrictSchema):
    """Response from ``list_kitchen_inventory``."""

    status: Literal["success"] = "success"
    as_of_date: str
    total_items: int
    expired_count: int
    expiring_soon_count: int
    low_stock_count: int
    items: list[InventoryItemRecord]


class AddOrUpdateInventoryInput(StrictSchema):
    """Arguments for ``add_or_update_inventory_items``."""

    items: list[InventoryItemInput] = Field(min_length=1, max_length=50)
    mode: Literal["merge", "replace"] = Field(
        default="merge",
        description="'merge' adds to existing quantity when units match; 'replace' overwrites.",
    )


class AddOrUpdateInventoryOutput(StrictSchema):
    """Response from ``add_or_update_inventory_items``."""

    status: Literal["success"] = "success"
    updated_count: int
    items: list[InventoryItemRecord]
    warnings: list[str] = Field(default_factory=list)


class StagedReceiptItem(StrictSchema):
    """Normalized line item parsed from a grocery receipt awaiting confirmation."""

    raw_label: str
    name: str
    quantity: float = Field(gt=0)
    unit: Unit
    tier: StorageTier
    category: str
    estimated_expires_on: str | None = None
    risk_class: RiskClass = "low"
    confidence: float = Field(ge=0.0, le=1.0)
    already_in_stock: bool = False
    notes: str | None = None


class ParseReceiptInput(StrictSchema):
    """Arguments for ``parse_grocery_receipt_text``."""

    receipt_text: str = Field(min_length=3, max_length=20_000)
    purchase_date: str | None = Field(
        default=None, description="Optional ISO-8601 purchase date (YYYY-MM-DD)."
    )

    @field_validator("purchase_date")
    @classmethod
    def _check_purchase_date(cls, value: str | None) -> str | None:
        if value is None or value == "":
            return None
        try:
            return dt.date.fromisoformat(value).isoformat()
        except ValueError as exc:
            raise ValueError(
                f"Invalid purchase_date {value!r}; expected YYYY-MM-DD."
            ) from exc


class ParseReceiptOutput(StrictSchema):
    """Response from ``parse_grocery_receipt_text``."""

    status: Literal["success"] = "success"
    batch_id: str
    purchase_date: str
    staged_items: list[StagedReceiptItem]
    skipped_lines_count: int
    low_confidence_items: list[str]
    pii_redacted_counts: dict[str, int]
    pii_backend: str
    requires_confirmation_to_commit: bool = True
    next_step: str


class CommitReceiptInput(StrictSchema):
    """Arguments for ``commit_receipt_inventory_batch`` (HITL-gated)."""

    batch_id: str = Field(min_length=4, max_length=80)
    exclude_item_names: list[str] = Field(default_factory=list)


class CommitReceiptOutput(StrictSchema):
    """Response from ``commit_receipt_inventory_batch``."""

    status: Literal["success"] = "success"
    batch_id: str
    committed_count: int
    excluded_count: int
    items: list[InventoryItemRecord]


class IngredientUsageInput(StrictSchema):
    """Single ingredient consumed when cooking a meal."""

    name: str = Field(min_length=1, max_length=80)
    quantity: float = Field(gt=0, le=100_000)
    unit: str = Field(default="pcs")

    @field_validator("unit")
    @classmethod
    def _check_unit(cls, value: str) -> str:
        return normalize_unit(value)


class DeductMealInput(StrictSchema):
    """Arguments for ``deduct_cooked_meal_ingredients``."""

    meal_name: str = Field(min_length=1, max_length=120)
    ingredients: list[IngredientUsageInput] = Field(min_length=1, max_length=40)


class DeductMealOutput(StrictSchema):
    """Response from ``deduct_cooked_meal_ingredients``."""

    status: Literal["success"] = "success"
    meal_name: str
    deducted: list[dict[str, Any]]
    depleted_items: list[str]
    newly_low_staples: list[str]
    warnings: list[str] = Field(default_factory=list)


class PurgeExpiredInput(StrictSchema):
    """Arguments for ``purge_expired_inventory_items`` (HITL-gated)."""

    item_names: list[str] = Field(
        default_factory=list,
        description="Optional subset of expired item names to purge; empty purges all expired items.",
    )
    only_high_risk: bool = False


class PurgeExpiredOutput(StrictSchema):
    """Response from ``purge_expired_inventory_items``."""

    status: Literal["success"] = "success"
    purged_count: int
    purged_items: list[str]
    remaining_expired_items: list[str]


# ---------------------------------------------------------------------------
# Recipes, substitutions & constraint validation schemas
# ---------------------------------------------------------------------------


class SearchRecipesInput(StrictSchema):
    """Arguments for ``search_recipes_by_ingredients``."""

    query: str = Field(
        default="",
        max_length=300,
        description="Optional craving, cuisine, or cooking style (e.g. 'quick spicy pasta').",
    )
    max_prep_minutes: int | None = Field(default=None, ge=5, le=240)
    max_missing_items: int = Field(default=2, ge=0, le=5)
    prefer_expiring: bool = True
    rescue_only: bool = False
    limit: int = Field(default=8, ge=1, le=20)
    include_external: bool = False


class RecipeMatch(StrictSchema):
    """A single candidate recipe ranked against current kitchen stock."""

    recipe_id: str
    title: str
    prep_minutes: int
    servings: int
    cuisine: str
    tags: list[str]
    ingredients: list[dict[str, Any]]
    owned_ingredients: list[str]
    missing_ingredients: list[str]
    uses_expiring_items: list[str]
    allergens: list[str]
    prep_ahead_outputs: list[str] = Field(default_factory=list)
    reuses_leftovers: list[str] = Field(default_factory=list)
    safe_temp_note: str | None = None
    steps: list[str]
    score: float
    source: Literal["catalog", "themealdb"] = "catalog"


class SearchRecipesOutput(StrictSchema):
    """Response from ``search_recipes_by_ingredients``."""

    status: Literal["success"] = "success"
    active_allergens_excluded: list[str]
    expired_high_risk_excluded: list[str]
    zero_shop_matches: list[RecipeMatch]
    unlock_matches: list[RecipeMatch]
    external_source_note: str | None = None


class LookupSubstitutionsInput(StrictSchema):
    """Arguments for ``lookup_pantry_substitutions``."""

    missing_ingredient: str = Field(min_length=1, max_length=80)
    only_in_stock: bool = True


class SubstitutionOption(StrictSchema):
    """A single allergen-safe substitution option."""

    substitute: str
    required_items: list[str]
    ratio: str
    notes: str
    all_in_stock: bool
    missing_items: list[str]


class LookupSubstitutionsOutput(StrictSchema):
    """Response from ``lookup_pantry_substitutions``."""

    status: Literal["success"] = "success"
    missing_ingredient: str
    options: list[SubstitutionOption]
    excluded_for_allergens: list[str] = Field(default_factory=list)


class PlannedMealInput(StrictSchema):
    """A candidate meal validated by ``validate_meal_plan_constraints``."""

    day_or_slot: str = Field(min_length=1, max_length=60)
    title: str = Field(min_length=1, max_length=120)
    prep_minutes: int = Field(ge=1, le=300)
    max_allowed_minutes: int | None = Field(default=None, ge=1, le=300)
    ingredients: list[str] = Field(min_length=1, max_length=40)
    is_unlock_option: bool = False
    declared_unlock_items: list[str] = Field(default_factory=list)
    reused_from_previous_meal: list[str] = Field(default_factory=list)


class ValidateMealPlanInput(StrictSchema):
    """Arguments for ``validate_meal_plan_constraints``."""

    meals: list[PlannedMealInput] = Field(min_length=1, max_length=14)
    max_unlock_items_per_meal: int = Field(default=2, ge=0, le=5)


class ConstraintViolation(StrictSchema):
    """Single deterministic rule violation detected in a proposed meal plan."""

    meal_title: str
    day_or_slot: str
    rule: Literal[
        "allergen",
        "expired_high_risk",
        "unowned_ingredient",
        "too_many_unlock_items",
        "time_budget",
    ]
    severity: Literal["hard_block", "warning"]
    detail: str
    suggested_fix: str


class ValidateMealPlanOutput(StrictSchema):
    """Response from ``validate_meal_plan_constraints``."""

    status: Literal["success"] = "success"
    passed: bool
    hard_block_count: int
    warning_count: int
    violations: list[ConstraintViolation]
    warnings: list[str] = Field(default_factory=list)
    food_safety_notes: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Shopping list schemas
# ---------------------------------------------------------------------------


class ShoppingListItem(StrictSchema):
    """Single line in a consolidated weekend shopping list."""

    name: str
    quantity: float
    unit: str
    category: str
    reason: str


class GenerateShoppingListInput(StrictSchema):
    """Arguments for ``generate_weekend_shopping_list``."""

    extra_items: list[str] = Field(default_factory=list, max_length=40)
    include_low_stock_staples: bool = True
    include_expired_replacements: bool = True
    title: str = Field(default="Weekend Restock List", min_length=1, max_length=100)


class GenerateShoppingListOutput(StrictSchema):
    """Response from ``generate_weekend_shopping_list``."""

    status: Literal["success"] = "success"
    list_id: str
    title: str
    created_at: str
    total_items: int
    by_category: dict[str, list[ShoppingListItem]]
    skipped_allergens: list[str] = Field(default_factory=list)


class ExportShoppingListInput(StrictSchema):
    """Arguments for ``export_weekend_shopping_list`` (HITL for webhook)."""

    list_id: str = Field(min_length=4, max_length=80)
    destination: ExportDestination = "local_markdown"


class ExportShoppingListOutput(StrictSchema):
    """Response from ``export_weekend_shopping_list``."""

    status: Literal["success"] = "success"
    list_id: str
    destination: ExportDestination
    location: str
    item_count: int
    signed: bool = False


# ---------------------------------------------------------------------------
# Preferences, allergens & taste memory schemas
# ---------------------------------------------------------------------------


class HouseholdPreferencesOutput(StrictSchema):
    """Response from ``get_household_preferences``."""

    status: Literal["success"] = "success"
    allergens: list[dict[str, str]]
    dietary_rules: list[str]
    taste_memories: list[dict[str, Any]]
    recent_meals: list[dict[str, Any]]


class RecordFeedbackInput(StrictSchema):
    """Arguments for ``record_meal_feedback``."""

    meal_name: str = Field(min_length=1, max_length=120)
    feedback_text: str = Field(min_length=2, max_length=2_000)
    rating: int | None = Field(default=None, ge=1, le=5)


class RecordFeedbackOutput(StrictSchema):
    """Response from ``record_meal_feedback``."""

    status: Literal["success"] = "success"
    feedback_id: str
    meal_name: str
    pii_redacted_counts: dict[str, int]
    consolidation_status: Literal["scheduled_async", "completed_inline"]
    message: str


class AddAllergenInput(StrictSchema):
    """Arguments for ``add_household_allergen``."""

    allergen: str = Field(min_length=2, max_length=60)
    severity: Literal["severe", "moderate", "intolerance"] = "severe"
    notes: str = Field(default="", max_length=200)


class RemoveAllergenInput(StrictSchema):
    """Arguments for ``remove_household_allergen`` (HITL-gated)."""

    allergen: str = Field(min_length=2, max_length=60)
    reason: str = Field(min_length=3, max_length=200)


class AllergenMutationOutput(StrictSchema):
    """Response from ``add_household_allergen`` / ``remove_household_allergen``."""

    status: Literal["success"] = "success"
    action: Literal["added", "updated", "removed"]
    allergen: str
    active_allergens: list[dict[str, str]]


# ---------------------------------------------------------------------------
# Structured agent output schemas (planner / critic / memory consolidator)
# ---------------------------------------------------------------------------


class PlannedMeal(BaseModel):
    """One meal inside a structured ``MealPlanDraft``."""

    day_or_slot: str = Field(description="Day or slot, e.g. 'Tonight' or 'Tuesday'.")
    title: str = Field(description="Recipe or meal title.")
    prep_minutes: int = Field(description="Estimated total prep + cook minutes.")
    max_allowed_minutes: int | None = Field(
        default=None, description="User's time cap for this slot, if specified."
    )
    ingredients: list[str] = Field(
        description="Canonical ingredient names required (every single one)."
    )
    substitutions_used: list[str] = Field(
        default_factory=list, description="Any pantry-backed swaps applied."
    )
    prep_ahead_note: str | None = Field(
        default=None, description="Extra prep to make now for a later day."
    )
    reused_from_previous_meal: list[str] = Field(
        default_factory=list,
        description="Leftovers/prep reused from an earlier meal in this plan.",
    )
    uses_expiring: list[str] = Field(
        default_factory=list, description="Soon-to-expire items consumed by this meal."
    )
    brief_steps: list[str] = Field(
        default_factory=list, description="Concise, actionable cooking steps."
    )
    is_unlock_option: bool = Field(
        default=False,
        description="True only for optional 1-2 item unlock suggestions.",
    )
    declared_unlock_items: list[str] = Field(
        default_factory=list,
        description="Items the user would need to buy (must be empty for zero-shop).",
    )


class MealPlanDraft(BaseModel):
    """Structured draft produced by ``meal_planner_agent`` for critic review."""

    request_summary: str = Field(description="Short summary of what the user asked.")
    zero_shop_meals: list[PlannedMeal] = Field(
        default_factory=list,
        description="Meals that can be cooked strictly from owned, safe ingredients.",
    )
    unlock_options: list[PlannedMeal] = Field(
        default_factory=list,
        description="Optional meals needing 1-2 items to buy.",
    )
    excluded_notes: list[str] = Field(
        default_factory=list,
        description="Items/recipes intentionally skipped (e.g. expired food, allergens).",
    )
    food_safety_notes: list[str] = Field(
        default_factory=list,
        description="Safe cooking temperature or borderline-produce reminders.",
    )
    chaining_summary: str | None = Field(
        default=None,
        description="How prep or leftovers chain across days, if multi-day.",
    )


class CriticVerdict(BaseModel):
    """Structured self-evaluation verdict emitted by ``recipe_safety_critic``."""

    grade: Literal["pass", "fail"] = Field(
        description="'pass' only when validate_meal_plan_constraints passed with 0 hard blocks."
    )
    summary: str = Field(description="Concise explanation of the review outcome.")
    issues: list[str] = Field(
        default_factory=list, description="Specific violations or gaps found."
    )
    required_fixes: list[str] = Field(
        default_factory=list,
        description="Actionable edits for meal_planner_agent when grade is 'fail'.",
    )
    checked_with_validator: bool = Field(
        default=False,
        description="True if validate_meal_plan_constraints was called on this draft.",
    )


class ExtractedTastePreferences(BaseModel):
    """Structured taste profile delta produced during async memory consolidation."""

    likes: list[str] = Field(default_factory=list)
    dislikes: list[str] = Field(default_factory=list)
    spice_preference: Literal["mild", "medium", "spicy", "unchanged"] = "unchanged"
    cooking_notes: list[str] = Field(default_factory=list)


TOOL_SCHEMA_REGISTRY: dict[str, tuple[type[BaseModel] | None, type[BaseModel]]] = {
    "list_kitchen_inventory": (ListInventoryInput, ListInventoryOutput),
    "add_or_update_inventory_items": (
        AddOrUpdateInventoryInput,
        AddOrUpdateInventoryOutput,
    ),
    "parse_grocery_receipt_text": (ParseReceiptInput, ParseReceiptOutput),
    "commit_receipt_inventory_batch": (CommitReceiptInput, CommitReceiptOutput),
    "deduct_cooked_meal_ingredients": (DeductMealInput, DeductMealOutput),
    "purge_expired_inventory_items": (PurgeExpiredInput, PurgeExpiredOutput),
    "search_recipes_by_ingredients": (SearchRecipesInput, SearchRecipesOutput),
    "lookup_pantry_substitutions": (
        LookupSubstitutionsInput,
        LookupSubstitutionsOutput,
    ),
    "validate_meal_plan_constraints": (
        ValidateMealPlanInput,
        ValidateMealPlanOutput,
    ),
    "generate_weekend_shopping_list": (
        GenerateShoppingListInput,
        GenerateShoppingListOutput,
    ),
    "export_weekend_shopping_list": (
        ExportShoppingListInput,
        ExportShoppingListOutput,
    ),
    "get_household_preferences": (None, HouseholdPreferencesOutput),
    "record_meal_feedback": (RecordFeedbackInput, RecordFeedbackOutput),
    "add_household_allergen": (AddAllergenInput, AllergenMutationOutput),
    "remove_household_allergen": (RemoveAllergenInput, AllergenMutationOutput),
}


def export_tool_json_schemas() -> dict[str, dict[str, Any]]:
    """Export explicit JSON Schema definitions for every registered tool."""
    exported: dict[str, dict[str, Any]] = {}
    for tool_name, (in_model, out_model) in TOOL_SCHEMA_REGISTRY.items():
        exported[tool_name] = {
            "input": (
                in_model.model_json_schema()
                if in_model is not None
                else {"type": "object", "properties": {}, "additionalProperties": False}
            ),
            "output": out_model.model_json_schema(),
            "error": ToolErrorResponse.model_json_schema(),
        }
    return exported
