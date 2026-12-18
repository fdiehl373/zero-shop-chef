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

"""Unit tests for ADK multi-agent wiring, model routing, HITL gates, and approval loop."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from google.adk.agents import LoopAgent, SequentialAgent
from google.adk.tools.preload_memory_tool import PreloadMemoryTool

from app.agent import PlanApprovalGate, create_app
from app.config import get_settings
from app.tools import (
    commit_receipt_inventory_batch_tool,
    export_requires_confirmation,
    export_weekend_shopping_list_tool,
    purge_expired_inventory_items_tool,
    remove_household_allergen_tool,
)


def test_app_architecture_model_routing_and_compaction() -> None:
    settings = get_settings()
    adk_app = create_app(settings)
    assert adk_app.name == "app"
    assert adk_app.resumability_config is not None
    assert adk_app.resumability_config.is_resumable is True
    assert adk_app.events_compaction_config is not None
    assert (
        adk_app.events_compaction_config.token_threshold
        == settings.compaction_token_threshold
    )
    assert adk_app.events_compaction_config.summarizer is not None

    plugin_names = [p.name for p in adk_app.plugins]
    assert "safety_guardrail_plugin" in plugin_names
    assert "observability_plugin" in plugin_names
    assert "memory_sync_plugin" in plugin_names

    root = adk_app.root_agent
    assert root.after_agent_callback is None
    assert root.name == "zero_shop_chef"
    assert root.model.model == settings.models.fast_model
    assert any(isinstance(t, PreloadMemoryTool) for t in root.tools)

    subs = {a.name: a for a in root.sub_agents}
    assert set(subs) == {
        "inventory_intake_agent",
        "meal_planning_pipeline",
        "friday_rescue_agent",
    }

    pipeline = subs["meal_planning_pipeline"]
    assert isinstance(pipeline, SequentialAgent)
    loop = pipeline.sub_agents[0]
    assert isinstance(loop, LoopAgent)
    planner, critic, gate = loop.sub_agents
    assert planner.model.model == settings.models.planning_model
    assert critic.model.model == settings.models.lite_model
    assert isinstance(gate, PlanApprovalGate)
    # Distinct tiers assigned across planning, fast, and lite roles.
    assert len({planner.model.model, root.model.model, critic.model.model}) == 3


def test_hitl_confirmation_gates_configured() -> None:
    assert commit_receipt_inventory_batch_tool._require_confirmation is True
    assert purge_expired_inventory_items_tool._require_confirmation is True
    assert remove_household_allergen_tool._require_confirmation is True
    assert callable(export_weekend_shopping_list_tool._require_confirmation)
    assert export_requires_confirmation(destination="webhook") is True
    assert export_requires_confirmation(destination="local_markdown") is False
    assert export_requires_confirmation(destination="local_json") is False


@pytest.mark.asyncio
async def test_plan_approval_gate_overrides_unsafe_pass_and_escalates_safe_pass() -> (
    None
):
    gate = PlanApprovalGate()

    # Even if the LLM critic mistakenly says "pass", expired chicken must be blocked.
    unsafe_ctx = SimpleNamespace(
        invocation_id="inv-unsafe",
        user_id="household-gate",
        session=SimpleNamespace(
            state={
                "meal_plan_draft": {
                    "zero_shop_meals": [
                        {
                            "day_or_slot": "Tonight",
                            "title": "Chicken Skillet",
                            "prep_minutes": 20,
                            "ingredients": ["chicken breast", "bell pepper"],
                        }
                    ],
                    "unlock_options": [],
                },
                "meal_plan_verdict": {"grade": "pass", "summary": "Looks fine"},
            }
        ),
    )
    events = [e async for e in gate._run_async_impl(unsafe_ctx)]
    assert len(events) == 1
    assert not events[0].actions.escalate
    assert events[0].actions.state_delta["meal_plan_verdict"]["grade"] == "fail"

    # Safe, owned, allergen-free plan escalates to exit the loop.
    safe_ctx = SimpleNamespace(
        invocation_id="inv-safe",
        user_id="household-gate",
        session=SimpleNamespace(
            state={
                "meal_plan_draft": {
                    "zero_shop_meals": [
                        {
                            "day_or_slot": "Tonight",
                            "title": "Burst Cherry Tomato & Oregano Pasta",
                            "prep_minutes": 15,
                            "max_allowed_minutes": 20,
                            "ingredients": [
                                "pasta",
                                "cherry tomatoes",
                                "garlic",
                                "olive oil",
                                "oregano",
                                "salt",
                                "pepper",
                            ],
                        }
                    ],
                    "unlock_options": [],
                },
                "meal_plan_verdict": {"grade": "pass", "summary": "Verified"},
            }
        ),
    )
    safe_events = [e async for e in gate._run_async_impl(safe_ctx)]
    assert len(safe_events) == 1
    assert safe_events[0].actions.escalate is True
