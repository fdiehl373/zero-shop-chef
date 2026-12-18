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

"""Function tools for Zero-Shop Weeknight Chef.

Design principles (matching the project's strict tool contract):
- Specific verb-noun tool names (no generic ``update_db`` / ``manage_items``).
- Full Google-style docstrings describing purpose, parameters, return shape,
  and failure modes (``tool_context`` is omitted from docstrings because ADK
  injects it automatically and sends docstrings to the model).
- Strict Pydantic v2 validation (``extra="forbid"``) on both inputs and outputs.
- Guided error handling: every validation, lookup, or external-API failure
  returns a ``ToolErrorResponse`` dict containing ``error_code``, ``message``,
  and an actionable ``recovery_hint`` instead of raising.
- Explicit ADK ``FunctionTool(..., require_confirmation=...)`` wrappers for
  high-stakes / destructive / external actions (Human-in-the-Loop).
"""

import datetime as dt
import hashlib
import hmac
import ipaddress
import json
import re
import socket
import uuid
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
from google.adk.tools import FunctionTool, ToolContext
from pydantic import ValidationError

from app.config import get_settings
from app.data.seed_catalog import (
    ALWAYS_AVAILABLE_BASICS,
    SHELF_LIFE_DEFAULTS,
    SUBSTITUTIONS,
    canonicalize_allergen,
    canonicalize_ingredient,
    detect_allergens_in_ingredient,
    infer_item_metadata,
)
from app.memory.consolidator import schedule_taste_consolidation
from app.observability.logging import get_logger
from app.observability.pii import get_pii_redactor
from app.observability.tracing import traced_span
from app.schemas import (
    AddAllergenInput,
    AddOrUpdateInventoryInput,
    AddOrUpdateInventoryOutput,
    AllergenMutationOutput,
    CommitReceiptInput,
    CommitReceiptOutput,
    ConstraintViolation,
    DeductMealInput,
    DeductMealOutput,
    ExportDestination,
    ExportShoppingListInput,
    ExportShoppingListOutput,
    GenerateShoppingListInput,
    GenerateShoppingListOutput,
    HouseholdPreferencesOutput,
    IngredientUsageInput,
    InventoryItemInput,
    InventoryItemRecord,
    ListInventoryInput,
    ListInventoryOutput,
    LookupSubstitutionsInput,
    LookupSubstitutionsOutput,
    ParseReceiptInput,
    ParseReceiptOutput,
    PlannedMealInput,
    PurgeExpiredInput,
    PurgeExpiredOutput,
    RecipeMatch,
    RecordFeedbackInput,
    RecordFeedbackOutput,
    RemoveAllergenInput,
    SearchRecipesInput,
    SearchRecipesOutput,
    ShoppingListItem,
    StagedReceiptItem,
    SubstitutionOption,
    ValidateMealPlanInput,
    ValidateMealPlanOutput,
    guided_error,
    normalize_name,
    normalize_unit,
)
from app.secrets import get_secret_resolver
from app.storage import get_kitchen_store

logger = get_logger(__name__)

_EXPIRING_SOON_DAYS = 3
_KNOWN_CHAIN_LEFTOVERS = frozenset(
    {
        "cooked rice",
        "roasted vegetables",
        "spiced tomato sauce",
        "leftover lentil curry",
    }
)

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _household_id(tool_context: ToolContext | None) -> str:
    """Resolve the isolated household key from ADK ``ToolContext``."""
    if tool_context is None:
        return "default-household"
    state = getattr(tool_context, "state", None)
    if state is not None and state.get("household_id"):
        return str(state["household_id"])
    user_id = getattr(tool_context, "user_id", None)
    return str(user_id) if user_id else "default-household"


def _validation_error(exc: ValidationError, tool_name: str) -> dict[str, Any]:
    issues = [
        {
            "field": ".".join(str(p) for p in err["loc"]),
            "issue": err["msg"],
        }
        for err in exc.errors()[:6]
    ]
    return guided_error(
        error_code="INVALID_ARGUMENTS",
        message=f"Invalid arguments passed to '{tool_name}'.",
        recovery_hint=(
            "Fix the listed fields (check required keys, positive quantities, "
            "allowed units, and YYYY-MM-DD dates) and call the tool again."
        ),
        details={"validation_errors": issues},
    )


def _enrich_item(raw: dict[str, Any], today: dt.date) -> InventoryItemRecord:
    expires_on = raw.get("expires_on")
    days_until: int | None = None
    is_expired = False
    if expires_on:
        try:
            exp_date = dt.date.fromisoformat(str(expires_on))
            days_until = (exp_date - today).days
            is_expired = days_until < 0
        except ValueError:
            expires_on = None

    qty = round(float(raw["quantity"]), 3)
    threshold = raw.get("low_stock_threshold")
    is_low = threshold is not None and qty <= float(threshold)
    return InventoryItemRecord(
        name=str(raw["name"]),
        quantity=qty,
        unit=normalize_unit(str(raw["unit"])),
        tier=raw["tier"],
        category=str(raw.get("category", "general")),
        expires_on=expires_on,
        risk_class=raw.get("risk_class", "low"),
        low_stock_threshold=float(threshold) if threshold is not None else None,
        is_staple=bool(raw.get("is_staple", False)),
        days_until_expiry=days_until,
        is_expired=is_expired,
        is_low_stock=is_low,
    )


def _convert_quantity(qty: float, from_unit: str, to_unit: str) -> float | None:
    """Convert between compatible metric units (g/kg, ml/l, tsp/tbsp/ml)."""
    if from_unit == to_unit:
        return qty
    mass = {"g": 1.0, "kg": 1000.0}
    if from_unit in mass and to_unit in mass:
        return qty * mass[from_unit] / mass[to_unit]
    volume = {"ml": 1.0, "l": 1000.0, "tsp": 5.0, "tbsp": 15.0, "cup": 240.0}
    if from_unit in volume and to_unit in volume:
        return qty * volume[from_unit] / volume[to_unit]
    return None


def _is_safe_webhook_url(url: str) -> tuple[bool, str]:
    """Validate that an outbound webhook URL is HTTPS and not a private/SSRF host."""
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        return False, "Webhook URL must use https:// and include a valid hostname."
    host = parsed.hostname.lower()
    if host in {"localhost", "metadata.google.internal", "metadata"} or host.endswith(
        ".local"
    ):
        return False, "Webhook URL cannot target localhost or internal metadata hosts."
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            return False, "Webhook URL cannot target a private or loopback IP address."
        return True, ""
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, None)
        for info in infos:
            addr = ipaddress.ip_address(info[4][0])
            if (
                addr.is_private
                or addr.is_loopback
                or addr.is_link_local
                or addr.is_reserved
            ):
                return False, "Webhook hostname resolves to a private/internal IP."
    except socket.gaierror:
        # Let the actual HTTP call surface DNS errors if offline; hostname is non-local.
        pass
    return True, ""


# ---------------------------------------------------------------------------
# Receipt parsing helpers
# ---------------------------------------------------------------------------

_RECEIPT_SKIP_RE = re.compile(
    r"(?i)(?:^\s*[-=*_#]{3,}\s*$|"
    r"\[REDACTED_|"
    r"\b(?:subtotal|sub-total|total|tax|vat|mwst|change|cash|balance|paid|tender|"
    r"thank\s+you|welcome|receipt|invoice|store\s*#|register|cashier|terminal|"
    r"auth\s*code|approval|visa|mastercard|amex|debit|credit|girocard|iban|"
    r"loyalty|member(?:ship)?|rewards|clubcard|payback|points|customer|cardholder|"
    r"address|phone|tel\.?|email|www\.|http|date\s*:|time\s*:|supermarket|market\s+#|"
    r"grocer(?:y|ies)\s+store|fresh\s*mart|paper\s+towels?|toilet\s+paper|dish\s+soap|"
    r"detergent|trash\s+bags?|shampoo|toothpaste|bag\s+fee|bottle\s+deposit|pfand)\b)"
)
_PRICE_TRAIL_RE = re.compile(
    r"\s+(?:(?:USD|EUR|GBP|CHF|\$|€|£)\s*)?\d{1,4}[.,]\d{2}\s*(?:USD|EUR|GBP|A|B|T|\*)?\s*$",
    re.IGNORECASE,
)
_LEADING_QTY_RE = re.compile(r"^\s*(\d+(?:[.,]\d+)?)\s*[xX*]\s+(.+)$")
_INLINE_MEASURE_RE = re.compile(
    r"(?i)\b(\d+(?:[.,]\d+)?)\s*(kg|g|ml|l|pcs|pc|pieces|cans?|packs?|pkg|bunch|cloves?|slices?)\b"
)
_UNKNOWN_CODE_RE = re.compile(r"(?i)^(?:item|sku|plu|mys|misc|unk)\b|\b\d{4,}\b")


def _parse_receipt_line(
    raw_line: str, purchase_date: dt.date, owned_names: set[str]
) -> StagedReceiptItem | None:
    line = raw_line.strip()
    if len(line) < 3 or _RECEIPT_SKIP_RE.search(line):
        return None
    # Strip trailing price column if present.
    had_price = bool(_PRICE_TRAIL_RE.search(line))
    body = _PRICE_TRAIL_RE.sub("", line).strip()
    # Skip bare dates/timestamps/numbers.
    if not re.search(r"[A-Za-z]{2,}", body):
        return None
    if re.fullmatch(r"(?i)[A-Z\s]{2,25}(?:INC|LLC|GMBH|LTD)\.?", body):
        return None

    multiplier = 1.0
    if m_lead := _LEADING_QTY_RE.match(body):
        multiplier = float(m_lead.group(1).replace(",", "."))
        body = m_lead.group(2).strip()

    explicit_qty: float | None = None
    explicit_unit: str | None = None
    if m_meas := _INLINE_MEASURE_RE.search(body):
        explicit_qty = float(m_meas.group(1).replace(",", "."))
        explicit_unit = normalize_unit(m_meas.group(2))
        body = (body[: m_meas.start()] + " " + body[m_meas.end() :]).strip()

    # Clean stray punctuation / currency symbols.
    cleaned_label = re.sub(r"\s{2,}", " ", body.strip(" -•*\t,;:"))
    if len(cleaned_label) < 2 or not re.search(r"[A-Za-z]{2,}", cleaned_label):
        return None

    canon = canonicalize_ingredient(cleaned_label)
    known_exact = canon in SHELF_LIFE_DEFAULTS
    known_partial = any(k in canon for k in SHELF_LIFE_DEFAULTS)
    tier, category, shelf_days, risk_class, default_unit = infer_item_metadata(canon)

    if explicit_qty is not None and explicit_unit is not None:
        quantity = round(explicit_qty * multiplier, 3)
        unit = explicit_unit
    else:
        quantity = round(multiplier, 3)
        unit = (
            "pcs"
            if default_unit in {"g", "ml"} and multiplier <= 10 and not known_exact
            else ("pack" if default_unit in {"g", "ml"} else default_unit)
        )

    if quantity <= 0:
        return None

    # Ignore header-like single lines without price, quantity, or known food match.
    if not (
        had_price or explicit_qty is not None or multiplier != 1.0 or known_partial
    ):
        return None

    if known_exact:
        confidence = 0.95 if explicit_qty is not None else 0.85
    elif known_partial:
        confidence = 0.78
    elif _UNKNOWN_CODE_RE.search(cleaned_label):
        confidence = 0.4
    else:
        confidence = 0.6

    notes: list[str] = []
    if explicit_qty is None and default_unit in {"g", "ml"}:
        notes.append("No package weight/volume found; recorded as pack count.")
    if confidence < 0.7:
        notes.append("Low-confidence item; verify name and quantity before confirming.")

    est_expiry = (
        (purchase_date + dt.timedelta(days=shelf_days)).isoformat()
        if shelf_days is not None
        else None
    )
    return StagedReceiptItem(
        raw_label=cleaned_label[:80],
        name=canon[:80],
        quantity=quantity,
        unit=normalize_unit(unit),
        tier=tier,
        category=category,
        estimated_expires_on=est_expiry,
        risk_class=risk_class,
        confidence=confidence,
        already_in_stock=canon in owned_names,
        notes=" ".join(notes) if notes else None,
    )


# ---------------------------------------------------------------------------
# 1-6. Inventory & receipt tools
# ---------------------------------------------------------------------------


def list_kitchen_inventory(
    tier: Literal["all", "fridge", "freezer", "pantry"] = "all",
    expiring_within_days: int | None = None,
    only_low_stock: bool = False,
    include_expired: bool = True,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """List the household's two-tier kitchen inventory with live expiry and stock flags.

    Use this before planning meals, proposing Friday rescue dishes, or answering
    what is currently in the fridge, freezer, or pantry.

    Args:
        tier: Storage tier filter: ``"all"``, ``"fridge"``, ``"freezer"``, or ``"pantry"``.
        expiring_within_days: If set (0-365), return only items expiring within
            this many days (plus already-expired items when ``include_expired=True``).
        only_low_stock: If True, return only items at or below their
            ``low_stock_threshold``.
        include_expired: If False, omit items whose ``expires_on`` date is in the past.

    Returns:
        A dict with ``status="success"``, ``as_of_date``, summary counts
        (``total_items``, ``expired_count``, ``expiring_soon_count``,
        ``low_stock_count``), and ``items`` sorted with soonest-expiring first.
        On invalid input, returns a guided error dict with ``recovery_hint``.
    """
    try:
        req = ListInventoryInput.model_validate(
            {
                "tier": tier,
                "expiring_within_days": expiring_within_days,
                "only_low_stock": only_low_stock,
                "include_expired": include_expired,
            }
        )
    except ValidationError as exc:
        return _validation_error(exc, "list_kitchen_inventory")

    today = dt.date.today()
    store = get_kitchen_store()
    hid = _household_id(tool_context)
    records = [_enrich_item(row, today) for row in store.list_inventory(hid)]

    filtered: list[InventoryItemRecord] = []
    for rec in records:
        if req.tier != "all" and rec.tier != req.tier:
            continue
        if not req.include_expired and rec.is_expired:
            continue
        if req.expiring_within_days is not None:
            if rec.days_until_expiry is None:
                continue
            if rec.days_until_expiry > req.expiring_within_days:
                continue
        if req.only_low_stock and not rec.is_low_stock:
            continue
        filtered.append(rec)

    filtered.sort(
        key=lambda r: (
            r.days_until_expiry is None,
            r.days_until_expiry if r.days_until_expiry is not None else 999_999,
            r.name,
        )
    )
    return ListInventoryOutput(
        as_of_date=today.isoformat(),
        total_items=len(filtered),
        expired_count=sum(1 for r in filtered if r.is_expired),
        expiring_soon_count=sum(
            1
            for r in filtered
            if not r.is_expired
            and r.days_until_expiry is not None
            and r.days_until_expiry <= _EXPIRING_SOON_DAYS
        ),
        low_stock_count=sum(1 for r in filtered if r.is_low_stock),
        items=filtered,
    ).model_dump(mode="json")


def add_or_update_inventory_items(
    items: list[InventoryItemInput],
    mode: Literal["merge", "replace"] = "merge",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Add or adjust one or more kitchen inventory items manually.

    Use this for small direct edits (e.g., "I bought 2 bell peppers" or "set
    rice to 1000 g"). For grocery receipts, use ``parse_grocery_receipt_text``
    followed by ``commit_receipt_inventory_batch`` instead.

    Args:
        items: List of item objects, each with ``name`` (str), ``quantity``
            (positive float), ``unit`` (e.g. ``g``, ``kg``, ``ml``, ``l``,
            ``pcs``, ``can``, ``pack``, ``bunch``, ``clove``, ``slice``),
            optional ``tier`` (``fridge``/``freezer``/``pantry``), ``category``,
            ``expires_on`` (``YYYY-MM-DD``), ``risk_class``
            (``low``/``medium``/``high``), ``low_stock_threshold``, and
            ``is_staple`` (bool).
        mode: ``"merge"`` adds to existing quantity when units are compatible;
            ``"replace"`` overwrites the existing quantity and unit.

    Returns:
        A dict with ``status="success"``, ``updated_count``, enriched ``items``,
        and any ``warnings``. Returns a guided error dict if validation fails.
    """
    try:
        req = AddOrUpdateInventoryInput.model_validate({"items": items, "mode": mode})
    except ValidationError as exc:
        return _validation_error(exc, "add_or_update_inventory_items")

    today = dt.date.today()
    store = get_kitchen_store()
    hid = _household_id(tool_context)
    updated: list[InventoryItemRecord] = []
    warnings: list[str] = []

    for entry in req.items:
        canon = canonicalize_ingredient(entry.name)
        inf_tier, inf_cat, inf_days, inf_risk, _ = infer_item_metadata(canon)
        existing = store.get_inventory_item(hid, canon)
        qty = entry.quantity
        unit = entry.unit
        expires_on = entry.expires_on
        if expires_on is None and inf_days is not None and entry.tier != "pantry":
            expires_on = (today + dt.timedelta(days=inf_days)).isoformat()

        if existing is not None and req.mode == "merge":
            converted = _convert_quantity(qty, unit, existing["unit"])
            if converted is not None:
                qty = float(existing["quantity"]) + converted
                unit = existing["unit"]
            else:
                warnings.append(
                    f"Unit mismatch for '{canon}' ({existing['unit']} vs {unit}); "
                    "replaced quantity with the new unit."
                )
            # Keep the earlier expiry date so older stock is never hidden.
            if existing.get("expires_on") and expires_on:
                expires_on = min(str(existing["expires_on"]), expires_on)
            elif existing.get("expires_on") and not expires_on:
                expires_on = str(existing["expires_on"])

        saved = store.upsert_inventory_item(
            hid,
            {
                "name": canon,
                "quantity": qty,
                "unit": unit,
                "tier": entry.tier or (existing["tier"] if existing else inf_tier),
                "category": (
                    entry.category
                    if entry.category != "general"
                    else (existing["category"] if existing else inf_cat)
                ),
                "expires_on": expires_on,
                "risk_class": entry.risk_class
                or (existing["risk_class"] if existing else inf_risk),
                "low_stock_threshold": (
                    entry.low_stock_threshold
                    if entry.low_stock_threshold is not None
                    else (existing.get("low_stock_threshold") if existing else None)
                ),
                "is_staple": entry.is_staple
                or bool(existing.get("is_staple", False) if existing else False),
            },
        )
        updated.append(_enrich_item(saved, today))

    return AddOrUpdateInventoryOutput(
        updated_count=len(updated), items=updated, warnings=warnings
    ).model_dump(mode="json")


def parse_grocery_receipt_text(
    receipt_text: str,
    purchase_date: str | None = None,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Scrub PII from a grocery receipt and stage parsed food items for review.

    This tool does NOT modify kitchen inventory. It strips emails, phone
    numbers, payment cards, IBANs, loyalty IDs, customer names, and street
    addresses (via Cloud DLP when enabled, plus deterministic local scrubbing),
    normalizes food lines with estimated expiry dates and confidence scores, and
    stores a staged batch that requires ``commit_receipt_inventory_batch``
    (human-confirmed) to apply.

    Args:
        receipt_text: Raw pasted receipt text, or text transcribed from an
            uploaded receipt image.
        purchase_date: Optional ISO-8601 purchase date (``YYYY-MM-DD``);
            defaults to today.

    Returns:
        A dict with ``status="success"``, ``batch_id``, ``staged_items``,
        ``low_confidence_items``, ``pii_redacted_counts``, ``pii_backend``, and
        ``next_step``. Returns a guided error if no grocery items can be parsed.
    """
    try:
        req = ParseReceiptInput.model_validate(
            {"receipt_text": receipt_text, "purchase_date": purchase_date}
        )
    except ValidationError as exc:
        return _validation_error(exc, "parse_grocery_receipt_text")

    with traced_span("tool.parse_grocery_receipt_text"):
        redaction = get_pii_redactor().redact_text(req.receipt_text, allow_remote=True)
        p_date = (
            dt.date.fromisoformat(req.purchase_date)
            if req.purchase_date
            else dt.date.today()
        )
        store = get_kitchen_store()
        hid = _household_id(tool_context)
        owned = {row["name"] for row in store.list_inventory(hid)}

        staged: list[StagedReceiptItem] = []
        skipped = 0
        for line in redaction.text.splitlines():
            if not line.strip():
                continue
            item = _parse_receipt_line(line, p_date, owned)
            if item is None:
                skipped += 1
            else:
                staged.append(item)

        if not staged:
            return guided_error(
                error_code="NO_RECEIPT_ITEMS_FOUND",
                message="No recognizable grocery items were extracted from the receipt.",
                recovery_hint=(
                    "Ask the user to paste one item per line (for example "
                    "'2x Bell Pepper 2.50' or 'Broccoli 500g') or add items via "
                    "add_or_update_inventory_items."
                ),
                details={
                    "skipped_lines_count": skipped,
                    "pii_redacted_counts": redaction.redacted_counts,
                },
            )

        batch_id = f"rcpt-{uuid.uuid4().hex[:10]}"
        low_conf = [i.name for i in staged if i.confidence < 0.7]
        store.save_staged_receipt(
            hid,
            batch_id,
            {
                "batch_id": batch_id,
                "purchase_date": p_date.isoformat(),
                "staged_items": [i.model_dump(mode="json") for i in staged],
                "pii_redacted_counts": redaction.redacted_counts,
                "pii_backend": redaction.backend,
            },
        )
        if (
            tool_context is not None
            and getattr(tool_context, "state", None) is not None
        ):
            tool_context.state["last_receipt_batch_id"] = batch_id

        return ParseReceiptOutput(
            batch_id=batch_id,
            purchase_date=p_date.isoformat(),
            staged_items=staged,
            skipped_lines_count=skipped,
            low_confidence_items=low_conf,
            pii_redacted_counts=redaction.redacted_counts,
            pii_backend=redaction.backend,
            next_step=(
                f"Present the staged items (highlighting any low-confidence or "
                f"already-in-stock items) and call commit_receipt_inventory_batch("
                f"batch_id='{batch_id}') when ready to trigger user confirmation."
            ),
        ).model_dump(mode="json")


def commit_receipt_inventory_batch(
    batch_id: str,
    exclude_item_names: list[str] | None = None,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Commit a previously staged grocery receipt batch into kitchen inventory.

    This action is gated by ADK human-in-the-loop confirmation because it
    performs a bulk inventory write. Call ``parse_grocery_receipt_text`` first.

    Args:
        batch_id: The ``batch_id`` returned by ``parse_grocery_receipt_text``.
        exclude_item_names: Optional list of staged item names to skip (e.g.
            low-confidence or misread lines).

    Returns:
        A dict with ``status="success"``, ``batch_id``, ``committed_count``,
        ``excluded_count``, and updated ``items``. Returns a guided error if the
        batch does not exist or was already committed.
    """
    try:
        req = CommitReceiptInput.model_validate(
            {
                "batch_id": batch_id,
                "exclude_item_names": exclude_item_names or [],
            }
        )
    except ValidationError as exc:
        return _validation_error(exc, "commit_receipt_inventory_batch")

    store = get_kitchen_store()
    hid = _household_id(tool_context)
    batch = store.get_staged_receipt(hid, req.batch_id)
    if batch is None:
        return guided_error(
            error_code="RECEIPT_BATCH_NOT_FOUND",
            message=f"No staged receipt batch found with id '{req.batch_id}'.",
            recovery_hint=(
                "Call parse_grocery_receipt_text with the receipt text to create "
                "a fresh staged batch before committing."
            ),
        )
    if batch.get("committed"):
        return guided_error(
            error_code="RECEIPT_BATCH_ALREADY_COMMITTED",
            message=f"Receipt batch '{req.batch_id}' has already been committed.",
            recovery_hint=(
                "Do not re-import to avoid double-counting. Call "
                "list_kitchen_inventory to verify current quantities."
            ),
        )

    excluded = {canonicalize_ingredient(n) for n in req.exclude_item_names}
    to_add: list[InventoryItemInput] = []
    excluded_count = 0
    for raw in batch.get("staged_items", []):
        if canonicalize_ingredient(raw["name"]) in excluded:
            excluded_count += 1
            continue
        to_add.append(
            InventoryItemInput(
                name=raw["name"],
                quantity=raw["quantity"],
                unit=raw["unit"],
                tier=raw["tier"],
                category=raw["category"],
                expires_on=raw.get("estimated_expires_on"),
                risk_class=raw.get("risk_class", "low"),
            )
        )

    if not to_add:
        return guided_error(
            error_code="NO_ITEMS_TO_COMMIT",
            message="All staged items were excluded; nothing was written.",
            recovery_hint="Check exclude_item_names or confirm with the user which items to keep.",
        )

    result = add_or_update_inventory_items(
        items=to_add, mode="merge", tool_context=tool_context
    )
    if result.get("status") != "success":
        return result

    store.mark_staged_receipt_committed(hid, req.batch_id)
    return CommitReceiptOutput(
        batch_id=req.batch_id,
        committed_count=result["updated_count"],
        excluded_count=excluded_count,
        items=[InventoryItemRecord.model_validate(i) for i in result["items"]],
    ).model_dump(mode="json")


def deduct_cooked_meal_ingredients(
    meal_name: str,
    ingredients: list[IngredientUsageInput],
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Deduct ingredients consumed after cooking a meal and flag low staples.

    Validates all items before mutating inventory so incompatible units never
    leave a half-applied deduction. Non-staple items reaching zero are removed;
    pantry staples stay listed at 0 so the weekend shopping list picks them up.

    Args:
        meal_name: Name of the cooked meal (recorded in recent meal history).
        ingredients: List of objects with ``name`` (str), ``quantity`` (positive
            float), and ``unit`` (e.g. ``g``, ``ml``, ``pcs``, ``can``, ``clove``).

    Returns:
        A dict with ``status="success"``, ``deducted`` entries,
        ``depleted_items``, ``newly_low_staples``, and ``warnings``. Returns a
        guided error on unit mismatch or when no listed ingredient exists.
    """
    try:
        req = DeductMealInput.model_validate(
            {"meal_name": meal_name, "ingredients": ingredients}
        )
    except ValidationError as exc:
        return _validation_error(exc, "deduct_cooked_meal_ingredients")

    store = get_kitchen_store()
    hid = _household_id(tool_context)
    today = dt.date.today()

    plan: list[tuple[IngredientUsageInput, dict[str, Any], float]] = []
    missing: list[str] = []
    mismatches: list[dict[str, str]] = []

    for usage in req.ingredients:
        canon = canonicalize_ingredient(usage.name)
        if canon in ALWAYS_AVAILABLE_BASICS:
            continue
        existing = store.get_inventory_item(hid, canon)
        if existing is None:
            missing.append(canon)
            continue
        converted = _convert_quantity(usage.quantity, usage.unit, existing["unit"])
        if converted is None:
            mismatches.append(
                {
                    "item": canon,
                    "requested_unit": usage.unit,
                    "stored_unit": existing["unit"],
                }
            )
            continue
        plan.append((usage, existing, converted))

    if mismatches:
        return guided_error(
            error_code="UNIT_MISMATCH",
            message="One or more ingredients use a unit incompatible with stored inventory.",
            recovery_hint=(
                "Call list_kitchen_inventory to inspect stored units, then retry "
                "deduct_cooked_meal_ingredients using the matching unit."
            ),
            details={"mismatches": mismatches},
        )
    if not plan:
        return guided_error(
            error_code="ITEMS_NOT_FOUND",
            message="None of the specified ingredients were found in kitchen inventory.",
            recovery_hint=(
                "Call list_kitchen_inventory to confirm exact ingredient names "
                "or ask the user whether they used different items."
            ),
            details={"missing": missing},
        )

    deducted: list[dict[str, Any]] = []
    depleted: list[str] = []
    newly_low: list[str] = []
    warnings: list[str] = []
    if missing:
        warnings.append(
            f"Skipped untracked items not in inventory: {', '.join(missing)}."
        )

    for _usage, existing, delta in plan:
        before_rec = _enrich_item(existing, today)
        new_qty = round(float(existing["quantity"]) - delta, 3)
        if new_qty < 0:
            warnings.append(
                f"Used more '{existing['name']}' than recorded "
                f"({delta:g} > {existing['quantity']:g} {existing['unit']}); clamped to 0."
            )
            new_qty = 0.0

        if new_qty == 0.0 and not existing.get("is_staple", False):
            store.delete_inventory_items(hid, [existing["name"]])
            depleted.append(existing["name"])
        else:
            saved = store.upsert_inventory_item(hid, {**existing, "quantity": new_qty})
            after_rec = _enrich_item(saved, today)
            if new_qty == 0.0:
                depleted.append(existing["name"])
            if after_rec.is_low_stock and not before_rec.is_low_stock:
                newly_low.append(existing["name"])

        deducted.append(
            {
                "name": existing["name"],
                "deducted": round(delta, 3),
                "remaining": new_qty,
                "unit": existing["unit"],
            }
        )

    store.record_cooked_meal(
        hid,
        {
            "meal_name": req.meal_name,
            "cooked_at": dt.datetime.now(dt.UTC).isoformat(),
            "ingredients": deducted,
        },
    )
    return DeductMealOutput(
        meal_name=req.meal_name,
        deducted=deducted,
        depleted_items=sorted(set(depleted)),
        newly_low_staples=sorted(set(newly_low)),
        warnings=warnings,
    ).model_dump(mode="json")


def purge_expired_inventory_items(
    item_names: list[str] | None = None,
    only_high_risk: bool = False,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Permanently delete expired items from kitchen inventory.

    This destructive action is gated by ADK human-in-the-loop confirmation. It
    refuses to delete non-expired items even if passed in ``item_names``.

    Args:
        item_names: Optional list of expired item names to delete. Leave empty
            to purge all currently expired items (filtered by ``only_high_risk``).
        only_high_risk: If True, only purge expired high-risk perishables
            (meat, poultry, seafood, soft dairy, eggs).

    Returns:
        A dict with ``status="success"``, ``purged_count``, ``purged_items``,
        and ``remaining_expired_items``. Returns a guided error if there are no
        matching expired items to purge.
    """
    try:
        req = PurgeExpiredInput.model_validate(
            {"item_names": item_names or [], "only_high_risk": only_high_risk}
        )
    except ValidationError as exc:
        return _validation_error(exc, "purge_expired_inventory_items")

    today = dt.date.today()
    store = get_kitchen_store()
    hid = _household_id(tool_context)
    expired = [
        _enrich_item(row, today)
        for row in store.list_inventory(hid)
        if _enrich_item(row, today).is_expired
    ]
    requested = {canonicalize_ingredient(n) for n in req.item_names}

    targets = [
        rec.name
        for rec in expired
        if (not requested or rec.name in requested)
        and (not req.only_high_risk or rec.risk_class == "high")
    ]
    if not targets:
        return guided_error(
            error_code="NO_EXPIRED_ITEMS_MATCHED",
            message="No expired inventory items matched the purge request.",
            recovery_hint=(
                "Call list_kitchen_inventory(include_expired=True) to inspect "
                "which items are actually past their expiry date."
            ),
            details={"currently_expired": [r.name for r in expired]},
        )

    removed = store.delete_inventory_items(hid, targets)
    remaining = sorted(r.name for r in expired if r.name not in set(removed))
    return PurgeExpiredOutput(
        purged_count=len(removed),
        purged_items=removed,
        remaining_expired_items=remaining,
    ).model_dump(mode="json")


# ---------------------------------------------------------------------------
# 7-9. Recipe search, substitutions & deterministic constraint validation
# ---------------------------------------------------------------------------


def _fetch_themealdb_recipes(
    query: str, active_allergens: list[str]
) -> tuple[list[dict[str, Any]], str | None]:
    """Optional public TheMealDB lookup using an API key from Secret Manager."""
    settings = get_settings()
    if not settings.enable_external_recipe_api:
        return [], "External recipe API disabled (ENABLE_EXTERNAL_RECIPE_API=false)."

    api_key = get_secret_resolver().get_secret(
        env_var="THEMEALDB_API_KEY",
        secret_id=settings.themealdb_api_key_secret_id,
    )
    if not api_key:
        return (
            [],
            "External recipe API skipped: THEMEALDB_API_KEY not configured in Secret Manager or env.",
        )

    search_term = (query.strip().split() or ["pasta"])[0]
    url = f"https://www.themealdb.com/api/json/v1/{api_key}/search.php"
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(url, params={"s": search_term})
            resp.raise_for_status()
            meals = resp.json().get("meals") or []
    except Exception as exc:
        logger.warning("recipes.external_api_failed", error_type=type(exc).__name__)
        return [], "External recipe API unavailable; using local curated catalog only."

    parsed: list[dict[str, Any]] = []
    for meal in meals[:3]:
        ingredients = []
        for idx in range(1, 21):
            ing = str(meal.get(f"strIngredient{idx}") or "").strip()
            if ing:
                ingredients.append(
                    {"name": canonicalize_ingredient(ing), "quantity": 1, "unit": "pcs"}
                )
        if any(
            detect_allergens_in_ingredient(i["name"], active_allergens)
            for i in ingredients
        ):
            continue
        parsed.append(
            {
                "recipe_id": f"themealdb-{meal.get('idMeal', uuid.uuid4().hex[:6])}",
                "title": str(meal.get("strMeal", "External Recipe"))[:100],
                "prep_minutes": 30,
                "servings": 2,
                "cuisine": str(meal.get("strArea", "International")),
                "tags": ["external"],
                "ingredients": ingredients,
                "allergens": [],
                "prep_ahead_outputs": [],
                "reuses_leftovers": [],
                "safe_temp_note": None,
                "steps": [
                    s.strip()
                    for s in str(meal.get("strInstructions", "")).splitlines()
                    if s.strip()
                ][:5],
                "source": "themealdb",
            }
        )
    return parsed, f"Fetched {len(parsed)} allergen-screened external recipe(s)."


def search_recipes_by_ingredients(
    query: str = "",
    max_prep_minutes: int | None = None,
    max_missing_items: int = 2,
    prefer_expiring: bool = True,
    rescue_only: bool = False,
    limit: int = 8,
    include_external: bool = False,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Search the vector-indexed recipe catalog against live kitchen inventory.

    Automatically excludes recipes containing any active household allergen
    (including hidden derivatives like satay for peanuts) and treats expired
    high-risk perishables as unavailable so they are never used in zero-shop
    suggestions. Splits matches into ``zero_shop_matches`` (0 missing) and
    ``unlock_matches`` (1 to ``max_missing_items`` missing).

    Args:
        query: Optional craving, cuisine, or style (e.g. ``"quick creamy pasta"``).
        max_prep_minutes: Optional maximum total prep + cook time in minutes.
        max_missing_items: Maximum missing items allowed for unlock suggestions (0-5).
        prefer_expiring: If True, boost recipes using items expiring within 3 days.
        rescue_only: If True, restrict to leftover-friendly Friday rescue recipes.
        limit: Maximum matches returned per bucket (1-20).
        include_external: If True and ``ENABLE_EXTERNAL_RECIPE_API=true``, also
            query TheMealDB (key loaded via Secret Manager).

    Returns:
        A dict with ``status="success"``, ``active_allergens_excluded``,
        ``expired_high_risk_excluded``, ``zero_shop_matches``, and
        ``unlock_matches``. Returns a guided error on invalid input.
    """
    try:
        req = SearchRecipesInput.model_validate(
            {
                "query": query,
                "max_prep_minutes": max_prep_minutes,
                "max_missing_items": max_missing_items,
                "prefer_expiring": prefer_expiring,
                "rescue_only": rescue_only,
                "limit": limit,
                "include_external": include_external,
            }
        )
    except ValidationError as exc:
        return _validation_error(exc, "search_recipes_by_ingredients")

    today = dt.date.today()
    store = get_kitchen_store()
    hid = _household_id(tool_context)
    inv = [_enrich_item(r, today) for r in store.list_inventory(hid)]
    active_allergens = [a["allergen"] for a in store.get_allergens(hid)]

    expired_high_risk = sorted(
        r.name for r in inv if r.is_expired and r.risk_class == "high"
    )
    safe_owned = {
        r.name
        for r in inv
        if r.quantity > 0 and not (r.is_expired and r.risk_class == "high")
    }
    expiring_soon = {
        r.name
        for r in inv
        if r.quantity > 0
        and not r.is_expired
        and r.days_until_expiry is not None
        and r.days_until_expiry <= _EXPIRING_SOON_DAYS
    }

    candidates = store.search_recipes_semantic(req.query, top_k=50)
    external_note: str | None = None
    if req.include_external:
        ext_recipes, external_note = _fetch_themealdb_recipes(
            req.query, active_allergens
        )
        candidates.extend((r, 0.25) for r in ext_recipes)

    zero_shop: list[RecipeMatch] = []
    unlocks: list[RecipeMatch] = []

    for recipe, sem_score in candidates:
        if (
            req.max_prep_minutes is not None
            and recipe["prep_minutes"] > req.max_prep_minutes
        ):
            continue
        if req.rescue_only and "rescue" not in recipe.get("tags", []):
            continue

        # Hard allergen filter (declared tags + ingredient derivative scan).
        recipe_allergens = {
            canonicalize_allergen(a) for a in recipe.get("allergens", [])
        }
        if recipe_allergens.intersection(
            {canonicalize_allergen(a) for a in active_allergens}
        ):
            continue
        if any(
            detect_allergens_in_ingredient(i["name"], active_allergens)
            for i in recipe.get("ingredients", [])
        ):
            continue

        owned: list[str] = []
        missing: list[str] = []
        uses_exp: list[str] = []
        for ing in recipe.get("ingredients", []):
            canon = canonicalize_ingredient(ing["name"])
            if canon in ALWAYS_AVAILABLE_BASICS or canon in safe_owned:
                owned.append(canon)
                if canon in expiring_soon:
                    uses_exp.append(canon)
            else:
                missing.append(canon)

        if len(missing) > req.max_missing_items:
            continue

        total_ing = max(1, len(owned) + len(missing))
        overlap = len(owned) / total_ing
        exp_bonus = (0.2 * len(uses_exp)) if req.prefer_expiring else 0.0
        speed_bonus = max(0.0, (40 - recipe["prep_minutes"]) / 200.0)
        score = round(overlap + 0.6 * sem_score + exp_bonus + speed_bonus, 4)

        match = RecipeMatch(
            recipe_id=recipe["recipe_id"],
            title=recipe["title"],
            prep_minutes=int(recipe["prep_minutes"]),
            servings=int(recipe.get("servings", 2)),
            cuisine=str(recipe.get("cuisine", "General")),
            tags=list(recipe.get("tags", [])),
            ingredients=list(recipe.get("ingredients", [])),
            owned_ingredients=owned,
            missing_ingredients=missing,
            uses_expiring_items=sorted(set(uses_exp)),
            allergens=list(recipe.get("allergens", [])),
            prep_ahead_outputs=list(recipe.get("prep_ahead_outputs", [])),
            reuses_leftovers=list(recipe.get("reuses_leftovers", [])),
            safe_temp_note=recipe.get("safe_temp_note"),
            steps=list(recipe.get("steps", [])),
            score=score,
            source=recipe.get("source", "catalog"),
        )
        if not missing:
            zero_shop.append(match)
        else:
            unlocks.append(match)

    zero_shop.sort(key=lambda m: m.score, reverse=True)
    unlocks.sort(key=lambda m: (len(m.missing_ingredients), -m.score))

    return SearchRecipesOutput(
        active_allergens_excluded=sorted(active_allergens),
        expired_high_risk_excluded=expired_high_risk,
        zero_shop_matches=zero_shop[: req.limit],
        unlock_matches=unlocks[: req.limit],
        external_source_note=external_note,
    ).model_dump(mode="json")


def lookup_pantry_substitutions(
    missing_ingredient: str,
    only_in_stock: bool = True,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Find vetted, allergen-safe pantry substitutions for a missing ingredient.

    Args:
        missing_ingredient: Ingredient to replace (e.g. ``"cream"``, ``"lemon"``,
            ``"parmesan"``, ``"peanut butter"``).
        only_in_stock: If True, return only swaps whose required ingredients are
            currently in stock and not expired high-risk.

    Returns:
        A dict with ``status="success"``, ``options``, and
        ``excluded_for_allergens``. Returns a guided error when no vetted
        substitution exists in the catalog.
    """
    try:
        req = LookupSubstitutionsInput.model_validate(
            {
                "missing_ingredient": missing_ingredient,
                "only_in_stock": only_in_stock,
            }
        )
    except ValidationError as exc:
        return _validation_error(exc, "lookup_pantry_substitutions")

    canon = canonicalize_ingredient(req.missing_ingredient)
    raw_options = SUBSTITUTIONS.get(canon)
    if not raw_options:
        return guided_error(
            error_code="NO_SUBSTITUTION_FOUND",
            message=f"No vetted pantry substitution is registered for '{canon}'.",
            recovery_hint=(
                "Treat the ingredient as a 1-item unlock or choose a different "
                "zero-shop recipe from search_recipes_by_ingredients."
            ),
            details={"supported_ingredients": sorted(SUBSTITUTIONS.keys())},
        )

    today = dt.date.today()
    store = get_kitchen_store()
    hid = _household_id(tool_context)
    inv = [_enrich_item(r, today) for r in store.list_inventory(hid)]
    safe_owned = {
        r.name
        for r in inv
        if r.quantity > 0 and not (r.is_expired and r.risk_class == "high")
    }
    allergens = [a["allergen"] for a in store.get_allergens(hid)]

    options: list[SubstitutionOption] = []
    excluded: list[str] = []
    for opt in raw_options:
        req_items = [canonicalize_ingredient(x) for x in opt["required_items"]]
        if any(detect_allergens_in_ingredient(x, allergens) for x in req_items):
            excluded.append(opt["substitute"])
            continue
        missing = [
            x
            for x in req_items
            if x not in safe_owned and x not in ALWAYS_AVAILABLE_BASICS
        ]
        if req.only_in_stock and missing:
            continue
        options.append(
            SubstitutionOption(
                substitute=opt["substitute"],
                required_items=req_items,
                ratio=opt["ratio"],
                notes=opt["notes"],
                all_in_stock=not missing,
                missing_items=missing,
            )
        )

    return LookupSubstitutionsOutput(
        missing_ingredient=canon,
        options=options,
        excluded_for_allergens=excluded,
    ).model_dump(mode="json")


def validate_meal_plan_constraints(
    meals: list[PlannedMealInput],
    max_unlock_items_per_meal: int = 2,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Deterministically verify a proposed meal plan against safety and stock rules.

    Checks every meal for: (1) declared household allergens and hidden
    derivatives, (2) expired high-risk perishables, (3) unowned ingredients in
    zero-shop meals, (4) unlock-item cap (default 2), and (5) per-night time
    budgets. The critic agent MUST call this before approving any meal plan.

    Args:
        meals: List of meal objects with ``day_or_slot`` (str), ``title`` (str),
            ``prep_minutes`` (int), optional ``max_allowed_minutes`` (int),
            ``ingredients`` (list of canonical ingredient names), optional
            ``is_unlock_option`` (bool), ``declared_unlock_items`` (list[str]),
            and ``reused_from_previous_meal`` (list[str]).
        max_unlock_items_per_meal: Maximum unowned items allowed on an unlock
            option (default 2).

    Returns:
        A dict with ``status="success"``, ``passed`` (bool, True only when
        ``hard_block_count == 0``), ``violations``, ``warnings``, and
        ``food_safety_notes``.
    """
    try:
        req = ValidateMealPlanInput.model_validate(
            {
                "meals": meals,
                "max_unlock_items_per_meal": max_unlock_items_per_meal,
            }
        )
    except ValidationError as exc:
        return _validation_error(exc, "validate_meal_plan_constraints")

    today = dt.date.today()
    store = get_kitchen_store()
    hid = _household_id(tool_context)
    inv_map = {
        rec.name: rec
        for rec in (_enrich_item(r, today) for r in store.list_inventory(hid))
    }
    allergens = [a["allergen"] for a in store.get_allergens(hid)]

    violations: list[ConstraintViolation] = []
    warnings: list[str] = []
    safety_notes: set[str] = set()

    for meal in req.meals:
        declared_unlock = {
            canonicalize_ingredient(x) for x in meal.declared_unlock_items
        }
        reused = {canonicalize_ingredient(x) for x in meal.reused_from_previous_meal}

        # 1. Time budget
        if (
            meal.max_allowed_minutes is not None
            and meal.prep_minutes > meal.max_allowed_minutes
        ):
            violations.append(
                ConstraintViolation(
                    meal_title=meal.title,
                    day_or_slot=meal.day_or_slot,
                    rule="time_budget",
                    severity="hard_block",
                    detail=(
                        f"Prep time {meal.prep_minutes} min exceeds the "
                        f"{meal.max_allowed_minutes} min cap for {meal.day_or_slot}."
                    ),
                    suggested_fix=(
                        f"Swap for a recipe taking <= {meal.max_allowed_minutes} min."
                    ),
                )
            )

        # 2. Unlock cap
        if not meal.is_unlock_option and declared_unlock:
            violations.append(
                ConstraintViolation(
                    meal_title=meal.title,
                    day_or_slot=meal.day_or_slot,
                    rule="too_many_unlock_items",
                    severity="hard_block",
                    detail=(
                        "Zero-shop meal declares items to buy: "
                        f"{sorted(declared_unlock)}."
                    ),
                    suggested_fix="Move this meal to unlock_options or replace those items with owned stock.",
                )
            )
        elif (
            meal.is_unlock_option
            and len(declared_unlock) > req.max_unlock_items_per_meal
        ):
            violations.append(
                ConstraintViolation(
                    meal_title=meal.title,
                    day_or_slot=meal.day_or_slot,
                    rule="too_many_unlock_items",
                    severity="hard_block",
                    detail=(
                        f"Unlock option needs {len(declared_unlock)} items "
                        f"(max {req.max_unlock_items_per_meal})."
                    ),
                    suggested_fix=f"Pick a recipe needing at most {req.max_unlock_items_per_meal} missing items.",
                )
            )

        # 3. Title allergen scan (catches e.g. 'Peanut Noodles' if omitted from list)
        title_hits = detect_allergens_in_ingredient(meal.title, allergens)
        if title_hits and "free" not in meal.title.lower():
            violations.append(
                ConstraintViolation(
                    meal_title=meal.title,
                    day_or_slot=meal.day_or_slot,
                    rule="allergen",
                    severity="hard_block",
                    detail=f"Meal title references declared allergen(s): {', '.join(title_hits)}.",
                    suggested_fix="Replace with an allergen-free recipe from search_recipes_by_ingredients.",
                )
            )

        # 4. Per-ingredient checks
        for raw_ing in meal.ingredients:
            canon = canonicalize_ingredient(raw_ing)
            if canon in ALWAYS_AVAILABLE_BASICS:
                continue

            hits = detect_allergens_in_ingredient(raw_ing, allergens)
            if hits:
                violations.append(
                    ConstraintViolation(
                        meal_title=meal.title,
                        day_or_slot=meal.day_or_slot,
                        rule="allergen",
                        severity="hard_block",
                        detail=f"Ingredient '{raw_ing}' triggers declared allergen(s): {', '.join(hits)}.",
                        suggested_fix="Remove this recipe or use an allergen-safe swap from lookup_pantry_substitutions.",
                    )
                )
                continue

            # Food-safety temperature reminders.
            if any(k in canon for k in ("chicken", "poultry", "turkey")):
                safety_notes.add(
                    "Cook fresh poultry to 74 C (165 F) internal temperature."
                )
            if any(k in canon for k in ("salmon", "fish", "cod")):
                safety_notes.add("Cook fish to 63 C (145 F) internal temperature.")
            if canon == "eggs":
                safety_notes.add("Cook egg dishes until set (71 C / 160 F).")
            if canon == "cooked rice" or "cooked rice" in reused:
                safety_notes.add(
                    "Chill leftover cooked rice within 1 hour and reheat steaming hot (74 C / 165 F) within 2 days."
                )

            if canon in reused and canon in _KNOWN_CHAIN_LEFTOVERS:
                continue

            rec = inv_map.get(canon)
            if rec is not None and rec.is_expired:
                if rec.risk_class == "high" and not (
                    meal.is_unlock_option and canon in declared_unlock
                ):
                    violations.append(
                        ConstraintViolation(
                            meal_title=meal.title,
                            day_or_slot=meal.day_or_slot,
                            rule="expired_high_risk",
                            severity="hard_block",
                            detail=(
                                f"'{canon}' expired on {rec.expires_on} "
                                f"({abs(rec.days_until_expiry or 0)} day(s) ago) and is high-risk."
                            ),
                            suggested_fix=(
                                f"Never cook with expired '{canon}'. Choose a safe "
                                "alternative and offer to purge it."
                            ),
                        )
                    )
                    continue
                if rec.risk_class == "medium" and (rec.days_until_expiry or 0) < -3:
                    violations.append(
                        ConstraintViolation(
                            meal_title=meal.title,
                            day_or_slot=meal.day_or_slot,
                            rule="expired_high_risk",
                            severity="hard_block",
                            detail=f"'{canon}' is more than 3 days past expiry ({rec.expires_on}).",
                            suggested_fix=f"Exclude '{canon}' and substitute a fresh item.",
                        )
                    )
                    continue
                if rec.risk_class in {"low", "medium"}:
                    warnings.append(
                        f"{meal.title}: '{canon}' passed its best-by date ({rec.expires_on}); "
                        "inspect for spoilage before cooking."
                    )

            if rec is None or rec.quantity <= 0:
                if meal.is_unlock_option and canon in declared_unlock:
                    continue
                violations.append(
                    ConstraintViolation(
                        meal_title=meal.title,
                        day_or_slot=meal.day_or_slot,
                        rule="unowned_ingredient",
                        severity="hard_block",
                        detail=f"Ingredient '{canon}' is not currently in stock.",
                        suggested_fix=(
                            f"Check lookup_pantry_substitutions('{canon}'), remove it, "
                            "or declare it under unlock_options (max 2 items)."
                        ),
                    )
                )

    hard_blocks = sum(1 for v in violations if v.severity == "hard_block")
    return ValidateMealPlanOutput(
        passed=hard_blocks == 0,
        hard_block_count=hard_blocks,
        warning_count=len(warnings),
        violations=violations,
        warnings=warnings,
        food_safety_notes=sorted(safety_notes),
    ).model_dump(mode="json")


# ---------------------------------------------------------------------------
# 10-11. Weekend shopping list tools
# ---------------------------------------------------------------------------


def generate_weekend_shopping_list(
    extra_items: list[str] | None = None,
    include_low_stock_staples: bool = True,
    include_expired_replacements: bool = True,
    title: str = "Weekend Restock List",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Generate and save a consolidated, categorized weekend shopping list.

    Combines low-stock pantry staples, optional replacements for expired items,
    and user-requested or unlock items while deduplicating and automatically
    skipping any item that triggers a declared household allergen.

    Args:
        extra_items: Optional additional ingredient names to include (e.g.
            ``["tortillas", "coconut milk", "broccoli"]``).
        include_low_stock_staples: Include items at or below ``low_stock_threshold``.
        include_expired_replacements: Include fresh replacements for expired items.
        title: Display title for the saved list.

    Returns:
        A dict with ``status="success"``, ``list_id``, ``total_items``,
        ``by_category``, and ``skipped_allergens``.
    """
    try:
        req = GenerateShoppingListInput.model_validate(
            {
                "extra_items": extra_items or [],
                "include_low_stock_staples": include_low_stock_staples,
                "include_expired_replacements": include_expired_replacements,
                "title": title,
            }
        )
    except ValidationError as exc:
        return _validation_error(exc, "generate_weekend_shopping_list")

    today = dt.date.today()
    store = get_kitchen_store()
    hid = _household_id(tool_context)
    inv = [_enrich_item(r, today) for r in store.list_inventory(hid)]
    allergens = [a["allergen"] for a in store.get_allergens(hid)]

    collected: dict[str, ShoppingListItem] = {}
    skipped_allergens: list[str] = []

    def _add(name: str, qty: float, unit: str, category: str, reason: str) -> None:
        canon = canonicalize_ingredient(name)
        if detect_allergens_in_ingredient(canon, allergens):
            skipped_allergens.append(canon)
            return
        if canon in collected:
            return
        collected[canon] = ShoppingListItem(
            name=canon,
            quantity=round(max(1.0, qty), 2),
            unit=unit,
            category=category,
            reason=reason,
        )

    if req.include_low_stock_staples:
        for rec in inv:
            if rec.is_low_stock and rec.low_stock_threshold is not None:
                target = max(rec.low_stock_threshold * 2 - rec.quantity, 1.0)
                _add(
                    rec.name,
                    target,
                    rec.unit,
                    rec.category,
                    f"Low stock ({rec.quantity:g} {rec.unit} left; threshold {rec.low_stock_threshold:g} {rec.unit})",
                )

    if req.include_expired_replacements:
        for rec in inv:
            if rec.is_expired:
                _add(
                    rec.name,
                    rec.quantity,
                    rec.unit,
                    rec.category,
                    f"Replace expired item (expired {rec.expires_on})",
                )

    for raw in req.extra_items:
        if not raw.strip():
            continue
        canon = canonicalize_ingredient(raw)
        _, cat, _, _, default_unit = infer_item_metadata(canon)
        unit = "pack" if default_unit in {"g", "ml"} else default_unit
        _add(canon, 1.0, unit, cat, "Requested / recipe unlock")

    by_category: dict[str, list[ShoppingListItem]] = {}
    for item in sorted(collected.values(), key=lambda i: (i.category, i.name)):
        by_category.setdefault(item.category, []).append(item)

    list_id = f"list-{uuid.uuid4().hex[:10]}"
    created_at = dt.datetime.now(dt.UTC).isoformat()
    output = GenerateShoppingListOutput(
        list_id=list_id,
        title=req.title,
        created_at=created_at,
        total_items=len(collected),
        by_category=by_category,
        skipped_allergens=sorted(set(skipped_allergens)),
    )
    store.save_shopping_list(hid, list_id, output.model_dump(mode="json"))
    if tool_context is not None and getattr(tool_context, "state", None) is not None:
        tool_context.state["last_shopping_list_id"] = list_id
    return output.model_dump(mode="json")


def export_weekend_shopping_list(
    list_id: str,
    destination: ExportDestination = "local_markdown",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Export a saved weekend shopping list to a local file or external webhook.

    Exporting to ``"webhook"`` sends data outside the application and therefore
    triggers ADK human-in-the-loop confirmation, enforces HTTPS + SSRF checks,
    and signs the payload with HMAC-SHA256 when a webhook secret is configured
    in Secret Manager.

    Args:
        list_id: The ``list_id`` returned by ``generate_weekend_shopping_list``.
        destination: One of ``"local_markdown"``, ``"local_json"``, or ``"webhook"``.

    Returns:
        A dict with ``status="success"``, ``list_id``, ``destination``,
        ``location``, ``item_count``, and ``signed``. Returns a guided error if
        the list is missing or the webhook is unconfigured/unsafe.
    """
    try:
        req = ExportShoppingListInput.model_validate(
            {"list_id": list_id, "destination": destination}
        )
    except ValidationError as exc:
        return _validation_error(exc, "export_weekend_shopping_list")

    store = get_kitchen_store()
    hid = _household_id(tool_context)
    saved = store.get_shopping_list(hid, req.list_id)
    if saved is None:
        return guided_error(
            error_code="SHOPPING_LIST_NOT_FOUND",
            message=f"No saved shopping list found with id '{req.list_id}'.",
            recovery_hint="Call generate_weekend_shopping_list first, then export the returned list_id.",
        )

    settings = get_settings()
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", req.list_id)
    if req.destination == "local_markdown":
        settings.exports_dir.mkdir(parents=True, exist_ok=True)
        path = settings.exports_dir / f"{safe_id}.md"
        lines = [f"# {saved['title']}", "", f"Generated: {saved['created_at']}", ""]
        for cat, items in saved.get("by_category", {}).items():
            lines.append(f"## {cat.title()}")
            for it in items:
                lines.append(
                    f"- [ ] {it['name']} ({it['quantity']:g} {it['unit']}) — {it['reason']}"
                )
            lines.append("")
        path.write_text("\n".join(lines), encoding="utf-8")
        return ExportShoppingListOutput(
            list_id=req.list_id,
            destination="local_markdown",
            location=str(path),
            item_count=int(saved.get("total_items", 0)),
            signed=False,
        ).model_dump(mode="json")

    if req.destination == "local_json":
        settings.exports_dir.mkdir(parents=True, exist_ok=True)
        path = settings.exports_dir / f"{safe_id}.json"
        path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
        return ExportShoppingListOutput(
            list_id=req.list_id,
            destination="local_json",
            location=str(path),
            item_count=int(saved.get("total_items", 0)),
            signed=False,
        ).model_dump(mode="json")

    # External webhook (URL and optional HMAC signing secret from Secret Manager / env).
    resolver = get_secret_resolver()
    webhook_url = resolver.get_secret(
        env_var="SHOPPING_LIST_WEBHOOK_URL",
        secret_id=settings.webhook_url_secret_id,
    )
    if not webhook_url:
        return guided_error(
            error_code="WEBHOOK_NOT_CONFIGURED",
            message="No external shopping-list webhook URL is configured.",
            recovery_hint=(
                "Offer to export with destination='local_markdown' or 'local_json' "
                "instead, or ask the operator to configure SHOPPING_LIST_WEBHOOK_URL "
                "in Secret Manager."
            ),
        )
    ok, reason = _is_safe_webhook_url(webhook_url)
    if not ok:
        return guided_error(
            error_code="WEBHOOK_URL_BLOCKED",
            message=f"Webhook export blocked by egress policy: {reason}",
            recovery_hint="Export to 'local_markdown' instead and ask the operator to set a public HTTPS webhook URL.",
        )

    body = json.dumps(saved, sort_keys=True).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    signing_secret = resolver.get_secret(
        env_var="SHOPPING_LIST_WEBHOOK_SECRET",
        secret_id=settings.webhook_secret_id,
    )
    signed = False
    if signing_secret:
        digest = hmac.new(
            signing_secret.encode("utf-8"), body, hashlib.sha256
        ).hexdigest()
        headers["X-Webhook-Signature"] = f"sha256={digest}"
        signed = True

    try:
        with httpx.Client(timeout=8.0) as client:
            resp = client.post(webhook_url, content=body, headers=headers)
            resp.raise_for_status()
    except Exception as exc:
        logger.warning("shopping_list.webhook_failed", error_type=type(exc).__name__)
        return guided_error(
            error_code="WEBHOOK_DELIVERY_FAILED",
            message=f"Webhook delivery failed ({type(exc).__name__}).",
            recovery_hint="Fall back to destination='local_markdown' so the user keeps their list.",
        )

    parsed_host = urlparse(webhook_url).hostname or "webhook"
    return ExportShoppingListOutput(
        list_id=req.list_id,
        destination="webhook",
        location=f"https://{parsed_host}/[redacted-path]",
        item_count=int(saved.get("total_items", 0)),
        signed=signed,
    ).model_dump(mode="json")


# ---------------------------------------------------------------------------
# 12-15. Preferences, taste memory & allergen tools
# ---------------------------------------------------------------------------


def get_household_preferences(
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Retrieve active household allergens, dietary rules, taste memories, and recent meals.

    Call this before suggesting recipes or multi-day plans so recommendations
    honor both hard allergens and learned taste preferences (e.g. spice level,
    disliked ingredients, favorite dishes).

    Returns:
        A dict with ``status="success"``, ``allergens``, ``dietary_rules``,
        ``taste_memories``, and ``recent_meals``.
    """
    store = get_kitchen_store()
    hid = _household_id(tool_context)
    return HouseholdPreferencesOutput(
        allergens=store.get_allergens(hid),
        dietary_rules=store.get_dietary_rules(hid),
        taste_memories=store.list_taste_memories(hid),
        recent_meals=store.list_recent_meals(hid, limit=7),
    ).model_dump(mode="json")


def record_meal_feedback(
    meal_name: str,
    feedback_text: str,
    rating: int | None = None,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Record PII-scrubbed meal feedback and trigger async taste-memory consolidation.

    Saves the sanitized feedback immediately and schedules a non-blocking
    background ``asyncio`` task to extract and consolidate durable likes,
    dislikes, spice level, and cooking notes without delaying the reply.

    Args:
        meal_name: Name of the meal the user is commenting on.
        feedback_text: The user's feedback (e.g. ``"Loved it, less chili next time"``).
        rating: Optional 1-5 star rating.

    Returns:
        A dict with ``status="success"``, ``feedback_id``, ``pii_redacted_counts``,
        and ``consolidation_status`` (``"scheduled_async"`` or ``"completed_inline"``).
    """
    try:
        req = RecordFeedbackInput.model_validate(
            {
                "meal_name": meal_name,
                "feedback_text": feedback_text,
                "rating": rating,
            }
        )
    except ValidationError as exc:
        return _validation_error(exc, "record_meal_feedback")

    redactor = get_pii_redactor()
    scrubbed_meal = redactor.redact_text(req.meal_name, allow_remote=True)
    scrubbed_text = redactor.redact_text(req.feedback_text, allow_remote=True)
    counts = dict(scrubbed_text.redacted_counts)
    for k, v in scrubbed_meal.redacted_counts.items():
        counts[k] = counts.get(k, 0) + v

    store = get_kitchen_store()
    hid = _household_id(tool_context)
    feedback_id = f"fb-{uuid.uuid4().hex[:10]}"
    store.save_feedback(
        hid,
        {
            "feedback_id": feedback_id,
            "meal_name": scrubbed_meal.text,
            "feedback_text": scrubbed_text.text,
            "rating": req.rating,
            "created_at": dt.datetime.now(dt.UTC).isoformat(),
        },
    )
    status = schedule_taste_consolidation(
        household_id=hid,
        meal_name=scrubbed_meal.text,
        feedback_text=scrubbed_text.text,
        rating=req.rating,
        store=store,
    )
    return RecordFeedbackOutput(
        feedback_id=feedback_id,
        meal_name=scrubbed_meal.text,
        pii_redacted_counts=counts,
        consolidation_status=status,  # type: ignore[arg-type]
        message="Feedback saved and taste-memory consolidation dispatched.",
    ).model_dump(mode="json")


def add_household_allergen(
    allergen: str,
    severity: Literal["severe", "moderate", "intolerance"] = "severe",
    notes: str = "",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Add or update a hard household allergen restriction immediately.

    Adding an allergen tightens safety and does not require confirmation.
    Removing one uses ``remove_household_allergen`` and DOES require confirmation.

    Args:
        allergen: Allergen name (e.g. ``"peanuts"``, ``"dairy"``, ``"gluten"``,
            ``"shellfish"``, ``"sesame"``, ``"soy"``, ``"eggs"``, ``"tree nuts"``).
        severity: ``"severe"``, ``"moderate"``, or ``"intolerance"``.
        notes: Optional short note (PII-scrubbed before storage).

    Returns:
        A dict with ``status="success"``, ``action`` (``"added"`` or
        ``"updated"``), canonical ``allergen``, and ``active_allergens``.
    """
    try:
        req = AddAllergenInput.model_validate(
            {"allergen": allergen, "severity": severity, "notes": notes}
        )
    except ValidationError as exc:
        return _validation_error(exc, "add_household_allergen")

    canon = canonicalize_allergen(req.allergen)
    clean_notes = get_pii_redactor().redact_text(req.notes, allow_remote=True).text
    store = get_kitchen_store()
    hid = _household_id(tool_context)
    action = store.upsert_allergen(hid, canon, req.severity, clean_notes)
    return AllergenMutationOutput(
        action=action,  # type: ignore[arg-type]
        allergen=canon,
        active_allergens=store.get_allergens(hid),
    ).model_dump(mode="json")


def remove_household_allergen(
    allergen: str,
    reason: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Remove a recorded household allergen restriction (high-stakes safety action).

    Always gated by ADK human-in-the-loop confirmation because relaxing an
    allergen filter allows previously blocked ingredients into meal plans.

    Args:
        allergen: Name of the allergen to remove (e.g. ``"peanuts"``).
        reason: Brief user-stated reason for removing the restriction.

    Returns:
        A dict with ``status="success"``, ``action="removed"``, ``allergen``,
        and remaining ``active_allergens``. Returns a guided error if the
        allergen is not currently recorded.
    """
    try:
        req = RemoveAllergenInput.model_validate(
            {"allergen": allergen, "reason": reason}
        )
    except ValidationError as exc:
        return _validation_error(exc, "remove_household_allergen")

    canon = canonicalize_allergen(req.allergen)
    store = get_kitchen_store()
    hid = _household_id(tool_context)
    removed = store.delete_allergen(hid, canon)
    if not removed:
        # Also try exact normalized form in case of a custom allergen.
        removed = store.delete_allergen(hid, normalize_name(req.allergen))
    if not removed:
        return guided_error(
            error_code="ALLERGEN_NOT_FOUND",
            message=f"Allergen '{canon}' is not currently in the household profile.",
            recovery_hint="Call get_household_preferences to inspect active allergens.",
            details={"active_allergens": store.get_allergens(hid)},
        )

    logger.info(
        "safety.allergen_removed",
        allergen=canon,
        reason=get_pii_redactor().redact_text(req.reason, allow_remote=False).text,
    )
    return AllergenMutationOutput(
        action="removed",
        allergen=canon,
        active_allergens=store.get_allergens(hid),
    ).model_dump(mode="json")


# ---------------------------------------------------------------------------
# HITL-gated FunctionTool wrappers
# ---------------------------------------------------------------------------


def export_requires_confirmation(destination: str = "local_markdown", **_: Any) -> bool:
    """Require explicit human confirmation only when sending a list externally."""
    return str(destination).strip().lower() == "webhook"


commit_receipt_inventory_batch_tool = FunctionTool(
    commit_receipt_inventory_batch, require_confirmation=True
)
purge_expired_inventory_items_tool = FunctionTool(
    purge_expired_inventory_items, require_confirmation=True
)
remove_household_allergen_tool = FunctionTool(
    remove_household_allergen, require_confirmation=True
)
export_weekend_shopping_list_tool = FunctionTool(
    export_weekend_shopping_list, require_confirmation=export_requires_confirmation
)

__all__ = [
    "PlannedMealInput",
    "add_household_allergen",
    "add_or_update_inventory_items",
    "commit_receipt_inventory_batch",
    "commit_receipt_inventory_batch_tool",
    "deduct_cooked_meal_ingredients",
    "export_requires_confirmation",
    "export_weekend_shopping_list",
    "export_weekend_shopping_list_tool",
    "generate_weekend_shopping_list",
    "get_household_preferences",
    "list_kitchen_inventory",
    "lookup_pantry_substitutions",
    "parse_grocery_receipt_text",
    "purge_expired_inventory_items",
    "purge_expired_inventory_items_tool",
    "record_meal_feedback",
    "remove_household_allergen",
    "remove_household_allergen_tool",
    "search_recipes_by_ingredients",
    "validate_meal_plan_constraints",
]
