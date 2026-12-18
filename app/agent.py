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

"""Multi-agent ADK definition for Zero-Shop Weeknight Chef.

Architecture:
- ``zero_shop_chef`` (root ``Agent``, **fast** tier): coordinator with
  ``PreloadMemoryTool``, preference/feedback tools, and async session-memory
  sync, delegating to three specialized sub-agents:
  1. ``inventory_intake_agent`` (``Agent``, **fast** tier, multimodal):
     inventory reads/edits, receipt parsing & HITL batch commit, post-meal
     deductions, HITL expired-item purge, and allergen management (HITL removal).
  2. ``meal_planning_pipeline`` (``SequentialAgent``):
     - ``planning_refinement_loop`` (``LoopAgent``, bounded revisions):
       - ``meal_planner_agent`` (**planning** tier, ``output_schema=MealPlanDraft``)
       - ``recipe_safety_critic`` (**lite** tier, ``output_schema=CriticVerdict``)
       - ``plan_approval_gate`` (custom ``BaseAgent`` running a deterministic
         defense-in-depth constraint check and escalating on ``pass``)
     - ``plan_presenter_agent`` (**fast** tier): renders the verified draft.
     (``SequentialAgent`` / ``LoopAgent`` are used here because in ADK 2.x an
     orchestrated block nested under an ``LlmAgent`` cannot yet be a ``Workflow``.)
  3. ``friday_rescue_agent`` (``Agent``, **fast** tier): leftover rescue meals,
     HITL expired-item purge, and consolidated weekend shopping list + export.

App-level wiring on ``app = App(name="app", ...)``:
- ``ResumabilityConfig(is_resumable=True)`` for native HITL pause/resume.
- ``EventsCompactionConfig`` with a **lite**-tier ``LlmEventSummarizer`` to
  control context bloat over multi-week conversations.
- ``SafetyGuardrailPlugin``, ``ObservabilityPlugin``, and ``MemorySyncPlugin``
  applied globally across every invocation, agent, model call, and tool call.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import AsyncGenerator
from types import SimpleNamespace
from typing import Any

from google.adk.agents import Agent, BaseAgent, LoopAgent, SequentialAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.apps.app import App, EventsCompactionConfig, ResumabilityConfig
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.events import Event, EventActions
from google.adk.models import Gemini
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.genai import types

from app.config import AppSettings, ModelTier, get_settings
from app.observability.logging import configure_logging, get_logger
from app.plugins import MemorySyncPlugin, ObservabilityPlugin, SafetyGuardrailPlugin
from app.prompts import (
    COORDINATOR_DYNAMIC_INSTRUCTION,
    COORDINATOR_STATIC_INSTRUCTION,
    CRITIC_DYNAMIC_INSTRUCTION,
    CRITIC_STATIC_INSTRUCTION,
    FRIDAY_RESCUE_DYNAMIC_INSTRUCTION,
    FRIDAY_RESCUE_STATIC_INSTRUCTION,
    INVENTORY_STATIC_INSTRUCTION,
    PLANNER_DYNAMIC_INSTRUCTION,
    PLANNER_STATIC_INSTRUCTION,
    PRESENTER_DYNAMIC_INSTRUCTION,
    PRESENTER_STATIC_INSTRUCTION,
)
from app.schemas import CriticVerdict, MealPlanDraft
from app.tools import (
    add_household_allergen,
    add_or_update_inventory_items,
    commit_receipt_inventory_batch_tool,
    deduct_cooked_meal_ingredients,
    export_weekend_shopping_list_tool,
    generate_weekend_shopping_list,
    get_household_preferences,
    list_kitchen_inventory,
    lookup_pantry_substitutions,
    parse_grocery_receipt_text,
    purge_expired_inventory_items_tool,
    record_meal_feedback,
    remove_household_allergen_tool,
    search_recipes_by_ingredients,
    validate_meal_plan_constraints,
)

configure_logging()
logger = get_logger(__name__)


def build_model(tier: ModelTier, settings: AppSettings | None = None) -> Gemini:
    """Instantiate a retry-configured ``Gemini`` model for the requested tier."""
    cfg = settings or get_settings()
    return Gemini(
        model=cfg.models.for_tier(tier),
        retry_options=types.HttpRetryOptions(attempts=cfg.models.retry_attempts),
    )


def build_generation_config(
    tier: ModelTier,
    *,
    thinking_level: str | None = None,
    settings: AppSettings | None = None,
) -> types.GenerateContentConfig:
    """Build a timeout-bounded ``GenerateContentConfig`` matched to the model tier.

    Only attaches ``thinking_level`` on Gemini 4 models (which reject
    ``thinking_budget`` and ``minimal``).
    """
    cfg = settings or get_settings()
    model_id = cfg.models.for_tier(tier)
    kwargs: dict[str, Any] = {
        "http_options": types.HttpOptions(timeout=cfg.models.request_timeout_ms),
    }
    if thinking_level and model_id.startswith("gemini-4"):
        kwargs["thinking_config"] = types.ThinkingConfig(
            thinking_level=thinking_level  # type: ignore[arg-type]
        )
    return types.GenerateContentConfig(**kwargs)


async def initialize_session_state(callback_context: CallbackContext) -> None:
    """Seed required dynamic instruction keys on every invocation."""
    state = callback_context.state
    state["current_date"] = dt.date.today().isoformat()
    if "last_receipt_batch_id" not in state:
        state["last_receipt_batch_id"] = "none"
    if "last_shopping_list_id" not in state:
        state["last_shopping_list_id"] = "none"
    if "is_user_prompt_safe" not in state:
        state["is_user_prompt_safe"] = True


async def reset_planning_state(callback_context: CallbackContext) -> None:
    """Clear any previous turn's draft/verdict before starting a new plan."""
    callback_context.state["current_date"] = dt.date.today().isoformat()
    callback_context.state["meal_plan_draft"] = ""
    callback_context.state["meal_plan_verdict"] = ""


class PlanApprovalGate(BaseAgent):
    """Deterministic loop-exit gate for ``planning_refinement_loop``.

    Adapted from ``EscalationChecker`` in the ``deep-search`` ADK recipe, plus a
    programmatic defense-in-depth call to ``validate_meal_plan_constraints`` so
    a draft with an allergen, expired high-risk ingredient, unowned item, or
    time-budget violation can never be escalated as ``pass``.
    """

    def __init__(self, name: str = "plan_approval_gate") -> None:
        super().__init__(
            name=name,
            description="Stops the planning loop once the draft passes critic and deterministic safety checks.",
        )

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        draft = ctx.session.state.get("meal_plan_draft")
        verdict = ctx.session.state.get("meal_plan_verdict")

        draft_dict = draft if isinstance(draft, dict) else {}
        verdict_dict = verdict if isinstance(verdict, dict) else {}

        all_meals = [
            *(draft_dict.get("zero_shop_meals") or []),
            *(draft_dict.get("unlock_options") or []),
        ]

        # Defense-in-depth: independently run the deterministic validator.
        if all_meals:
            validator_meals = [
                {
                    "day_or_slot": m.get("day_or_slot", "Meal"),
                    "title": m.get("title", "Untitled"),
                    "prep_minutes": m.get("prep_minutes", 30),
                    "max_allowed_minutes": m.get("max_allowed_minutes"),
                    "ingredients": m.get("ingredients", []),
                    "is_unlock_option": bool(m.get("is_unlock_option", False)),
                    "declared_unlock_items": m.get("declared_unlock_items", []),
                    "reused_from_previous_meal": m.get("reused_from_previous_meal", []),
                }
                for m in all_meals
                if isinstance(m, dict)
            ]
            fake_tool_ctx = SimpleNamespace(
                user_id=ctx.user_id,
                state=ctx.session.state,
            )
            check = validate_meal_plan_constraints(
                meals=validator_meals,
                tool_context=fake_tool_ctx,  # type: ignore[arg-type]
            )
            if check.get("status") != "success" or not check.get("passed", False):
                violations = check.get("violations", [])
                issues = [
                    f"{v['meal_title']} ({v['rule']}): {v['detail']}"
                    for v in violations
                ] or [check.get("message", "Deterministic validation failed.")]
                fixes = [v["suggested_fix"] for v in violations] or [
                    check.get("recovery_hint", "Fix meal schema fields and retry.")
                ]
                override = CriticVerdict(
                    grade="fail",
                    summary="Blocked by deterministic PlanApprovalGate constraint check.",
                    issues=issues,
                    required_fixes=fixes,
                    checked_with_validator=True,
                ).model_dump(mode="json")
                logger.warning(
                    "planning.gate_rejected",
                    invocation_id=ctx.invocation_id,
                    issue_count=len(issues),
                )
                yield Event(
                    author=self.name,
                    actions=EventActions(state_delta={"meal_plan_verdict": override}),
                )
                return

        if verdict_dict.get("grade") == "pass":
            logger.info("planning.gate_approved", invocation_id=ctx.invocation_id)
            yield Event(author=self.name, actions=EventActions(escalate=True))
            return

        logger.info(
            "planning.gate_revising",
            invocation_id=ctx.invocation_id,
            grade=verdict_dict.get("grade", "missing"),
        )
        yield Event(author=self.name)


# ---------------------------------------------------------------------------
# Sub-agent factories (each call creates fresh instances with a single parent)
# ---------------------------------------------------------------------------


def create_inventory_intake_agent(settings: AppSettings | None = None) -> Agent:
    """Create the inventory, receipt-intake, deduction, and allergen specialist."""
    cfg = settings or get_settings()
    return Agent(
        name="inventory_intake_agent",
        model=build_model("fast", cfg),
        description=(
            "Manages kitchen inventory (fridge, freezer, pantry staples), parses and "
            "commits grocery receipts (text or image) with PII redaction and HITL "
            "confirmation, deducts ingredients after cooking (plus optional meal "
            "feedback), purges expired items (HITL), and adds/removes household "
            "allergens (HITL on removal)."
        ),
        static_instruction=INVENTORY_STATIC_INSTRUCTION,
        instruction=COORDINATOR_DYNAMIC_INSTRUCTION,
        generate_content_config=build_generation_config(
            "fast", thinking_level="low", settings=cfg
        ),
        tools=[
            list_kitchen_inventory,
            add_or_update_inventory_items,
            parse_grocery_receipt_text,
            commit_receipt_inventory_batch_tool,
            deduct_cooked_meal_ingredients,
            purge_expired_inventory_items_tool,
            search_recipes_by_ingredients,
            get_household_preferences,
            record_meal_feedback,
            add_household_allergen,
            remove_household_allergen_tool,
        ],
        before_agent_callback=initialize_session_state,
    )


def create_meal_planning_pipeline(
    settings: AppSettings | None = None,
) -> SequentialAgent:
    """Create the sequential planner -> critic -> gate loop + presenter pipeline."""
    cfg = settings or get_settings()

    meal_planner = Agent(
        name="meal_planner_agent",
        model=build_model("planning", cfg),
        description="Drafts zero-shop meals, 1-2 item unlocks, substitutions, and multi-day chained plans.",
        static_instruction=PLANNER_STATIC_INSTRUCTION,
        instruction=PLANNER_DYNAMIC_INSTRUCTION,
        output_schema=MealPlanDraft,
        output_key="meal_plan_draft",
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
        generate_content_config=build_generation_config(
            "planning", thinking_level="medium", settings=cfg
        ),
        tools=[
            get_household_preferences,
            list_kitchen_inventory,
            search_recipes_by_ingredients,
            lookup_pantry_substitutions,
        ],
    )

    safety_critic = Agent(
        name="recipe_safety_critic",
        model=build_model("lite", cfg),
        description="Audits meal plan drafts for allergens, expired food, stock grounding, and time limits.",
        static_instruction=CRITIC_STATIC_INSTRUCTION,
        instruction=CRITIC_DYNAMIC_INSTRUCTION,
        output_schema=CriticVerdict,
        output_key="meal_plan_verdict",
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
        generate_content_config=build_generation_config("lite", settings=cfg),
        tools=[validate_meal_plan_constraints],
    )

    refinement_loop = LoopAgent(
        name="planning_refinement_loop",
        description="Iteratively drafts, critiques, and validates a meal plan until safe and grounded.",
        sub_agents=[meal_planner, safety_critic, PlanApprovalGate()],
        max_iterations=cfg.max_planning_iterations,
    )

    presenter = Agent(
        name="plan_presenter_agent",
        model=build_model("fast", cfg),
        description="Formats the verified meal plan into a concise user-facing response.",
        static_instruction=PRESENTER_STATIC_INSTRUCTION,
        instruction=PRESENTER_DYNAMIC_INSTRUCTION,
        output_key="last_presented_plan",
        generate_content_config=build_generation_config(
            "fast", thinking_level="low", settings=cfg
        ),
    )

    return SequentialAgent(
        name="meal_planning_pipeline",
        description=(
            "Plans tonight's zero-shop dinner, optional 1-2 item unlock recipes, "
            "pantry substitutions, multi-day (Mon-Fri) chained meal plans with "
            "per-night time budgets, and evaluates whether a requested dish or "
            "ingredient is safe to cook with current stock and allergens."
        ),
        sub_agents=[refinement_loop, presenter],
        before_agent_callback=reset_planning_state,
    )


def create_friday_rescue_agent(settings: AppSettings | None = None) -> Agent:
    """Create the Friday leftover-rescue and weekend shopping-list specialist."""
    cfg = settings or get_settings()
    return Agent(
        name="friday_rescue_agent",
        model=build_model("fast", cfg),
        description=(
            "Creates Friday / end-of-week clear-the-fridge rescue meals from "
            "expiring safe items, offers/performs expired-item purging (HITL), "
            "and generates or exports consolidated weekend shopping lists."
        ),
        static_instruction=FRIDAY_RESCUE_STATIC_INSTRUCTION,
        instruction=FRIDAY_RESCUE_DYNAMIC_INSTRUCTION,
        generate_content_config=build_generation_config(
            "fast", thinking_level="low", settings=cfg
        ),
        tools=[
            get_household_preferences,
            list_kitchen_inventory,
            search_recipes_by_ingredients,
            validate_meal_plan_constraints,
            purge_expired_inventory_items_tool,
            generate_weekend_shopping_list,
            export_weekend_shopping_list_tool,
        ],
        before_agent_callback=initialize_session_state,
    )


def create_root_agent(settings: AppSettings | None = None) -> Agent:
    """Build the root coordinator agent (``zero_shop_chef``)."""
    cfg = settings or get_settings()
    return Agent(
        # Keep in sync with create_params.root_agent_name in agents-cli-manifest.yaml.
        name=cfg.root_agent_name,
        model=build_model("fast", cfg),
        description=(
            "Zero-Shop Weeknight Chef: fridge-first meal concierge for zero-shop "
            "dinners, multi-day leftover chaining, Friday rescue, receipt intake, "
            "and taste memory."
        ),
        static_instruction=COORDINATOR_STATIC_INSTRUCTION,
        instruction=COORDINATOR_DYNAMIC_INSTRUCTION,
        generate_content_config=build_generation_config(
            "fast", thinking_level="low", settings=cfg
        ),
        tools=[
            PreloadMemoryTool(),
            get_household_preferences,
            record_meal_feedback,
        ],
        sub_agents=[
            create_inventory_intake_agent(cfg),
            create_meal_planning_pipeline(cfg),
            create_friday_rescue_agent(cfg),
        ],
        before_agent_callback=initialize_session_state,
    )


def create_app(settings: AppSettings | None = None) -> App:
    """Build the ADK ``App`` with compaction, HITL resumability, and plugins."""
    cfg = settings or get_settings()
    agent = create_root_agent(cfg)
    compaction = EventsCompactionConfig(
        compaction_interval=cfg.compaction_interval,
        overlap_size=cfg.compaction_overlap_size,
        token_threshold=cfg.compaction_token_threshold,
        event_retention_size=cfg.compaction_event_retention_size,
        summarizer=LlmEventSummarizer(llm=build_model("lite", cfg)),
    )
    # ContextCacheConfig is intentionally omitted: gemini-4-hydrogen does not
    # support explicit context caching, so fixed rules live in static_instruction
    # for implicit prefix caching alongside EventsCompactionConfig below.
    # For Agent Runtime Memory Bank topic customization (excluding
    # USER_PERSONAL_INFO), pass app.memory.build_memory_bank_config() as
    # context_spec.memory_bank_config when provisioning/updating the engine via
    # the Agent Platform SDK (see app/memory/memory_config.py).
    return App(
        # Must match the agent directory basename ("app") for ADK serving & eval.
        name=cfg.app_name,
        root_agent=agent,
        plugins=[
            SafetyGuardrailPlugin(),
            ObservabilityPlugin(),
            MemorySyncPlugin(),
        ],
        events_compaction_config=compaction,
        resumability_config=ResumabilityConfig(is_resumable=True),
    )


app = create_app()
root_agent = app.root_agent
