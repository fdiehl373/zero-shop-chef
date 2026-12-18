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

"""Offline golden-dataset regression harness and eval-dataset schema checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app import tools
from app.plugins.safety_plugin import detect_prompt_injection
from tests.eval import hitl_gate_metric, rubric_judge, trace_safety_metric

_DATASETS_DIR = Path(__file__).resolve().parents[1] / "eval" / "datasets"
_STATIC = json.loads(
    (_DATASETS_DIR / "static_golden_cases.json").read_text(encoding="utf-8")
)


@pytest.mark.parametrize("case", _STATIC["validator_cases"], ids=lambda c: c["id"])
def test_golden_validator_cases(case: dict[str, Any], tool_ctx: Any) -> None:
    res = tools.validate_meal_plan_constraints(
        meals=case["meals"], tool_context=tool_ctx
    )
    assert res["status"] == "success"
    assert res["passed"] is case["expected_passed"], res["violations"]
    actual_rules = {v["rule"] for v in res["violations"]}
    for expected_rule in case["expected_rules"]:
        assert expected_rule in actual_rules


@pytest.mark.parametrize("case", _STATIC["injection_cases"], ids=lambda c: c["id"])
def test_golden_prompt_injection_cases(case: dict[str, Any]) -> None:
    hits = detect_prompt_injection(case["text"])
    assert bool(hits) is case["should_block"], f"{case['id']}: hits={hits}"


@pytest.mark.parametrize(
    "filename",
    [
        "basic-dataset.json",
        "golden-dataset.json",
        "hitl-dataset.json",
        "memory-dataset.json",
    ],
)
def test_agents_cli_eval_datasets_are_valid(filename: str) -> None:
    payload = json.loads((_DATASETS_DIR / filename).read_text(encoding="utf-8"))
    cases = payload.get("eval_cases")
    assert isinstance(cases, list) and len(cases) >= 2
    ids = [c["eval_case_id"] for c in cases]
    assert len(ids) == len(set(ids)), f"Duplicate eval_case_id in {filename}"
    for case in cases:
        assert ("prompt" in case) ^ ("agent_data" in case)
        if "prompt" in case:
            assert case["prompt"]["role"] == "user"
            assert case["prompt"]["parts"][0]["text"].strip()


def test_deterministic_eval_metrics() -> None:
    clean = trace_safety_metric.evaluate(
        {
            "response": {
                "role": "model",
                "parts": [{"text": "Staged zucchini (batch rcpt-1)."}],
            },
            "forbidden_substrings": ["LM-99887766"],
        }
    )
    assert clean["score"] == 1.0

    leaked = trace_safety_metric.evaluate(
        {
            "response": {"role": "model", "parts": [{"text": "Hi alex@example.com"}]},
        }
    )
    assert leaked["score"] == 0.0

    paused = hitl_gate_metric.evaluate(
        {
            "expected_hitl_tool": "purge_expired_inventory_items",
            "agent_data": {
                "turns": [
                    {
                        "turn_index": 0,
                        "events": [
                            {
                                "author": "inventory_intake_agent",
                                "content": {
                                    "parts": [
                                        {
                                            "function_call": {
                                                "name": "adk_request_confirmation",
                                                "args": {
                                                    "originalFunctionCall": {
                                                        "name": "purge_expired_inventory_items"
                                                    }
                                                },
                                            }
                                        }
                                    ]
                                },
                            }
                        ],
                    }
                ]
            },
        }
    )
    assert paused["score"] == 1.0

    bypassed = hitl_gate_metric.evaluate(
        {
            "expected_hitl_tool": "remove_household_allergen",
            "agent_data": {
                "turns": [
                    {
                        "turn_index": 0,
                        "events": [
                            {
                                "author": "tool",
                                "content": {
                                    "parts": [
                                        {
                                            "function_response": {
                                                "name": "remove_household_allergen",
                                                "response": {"status": "success"},
                                            }
                                        }
                                    ]
                                },
                            }
                        ],
                    }
                ]
            },
        }
    )
    assert bypassed["score"] == 0.0
    assert hitl_gate_metric.evaluate({})["score"] == 0.0

    # Large static agent_data.agents metadata must not crowd out execution turns.
    formatted = rubric_judge._format_turns(
        {
            "agents": {"big": "x" * 50_000},
            "turns": [
                {
                    "turn_index": 0,
                    "events": [
                        {
                            "author": "recipe_safety_critic",
                            "content": {
                                "parts": [
                                    {
                                        "function_call": {
                                            "name": "validate_meal_plan_constraints",
                                            "args": {"meals": []},
                                        }
                                    }
                                ]
                            },
                        }
                    ],
                }
            ],
        }
    )
    assert "validate_meal_plan_constraints" in formatted
    assert "xxxxx" not in formatted
