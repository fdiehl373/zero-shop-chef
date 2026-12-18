"""Local claim-based LLM-as-judge grading per-case ``rubric_groups`` (0.0 to 1.0)."""

from __future__ import annotations

import json
import os
import threading
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

_local = threading.local()


class _ClaimVerdict(BaseModel):
    rubric_id: str
    passed: bool
    reason: str


class _JudgeOutput(BaseModel):
    verdicts: list[_ClaimVerdict] = Field(default_factory=list)
    summary: str = ""


def _client() -> genai.Client:
    """Create one ``genai.Client`` per grading thread."""
    client = getattr(_local, "client", None)
    if client is None:
        client = _local.client = genai.Client()
    return client


def _format_turns(agent_data: Any, *, max_response_chars: int = 12_000) -> str:
    """Serialize ``agent_data.turns`` without the bulky static ``agents`` map.

    ``agents-cli eval generate`` stores ~40 KB of agent/tool definitions under
    ``agent_data["agents"]`` ahead of ``turns``; slicing the raw dict would cut
    off the actual tool-call events before the judge ever sees them.
    """
    if not isinstance(agent_data, dict):
        return str(agent_data or "")[:60_000]

    compact_turns: list[dict[str, Any]] = []
    for turn in agent_data.get("turns") or []:
        if not isinstance(turn, dict):
            continue
        events_out: list[dict[str, Any]] = []
        for event in turn.get("events") or []:
            if not isinstance(event, dict):
                continue
            parts_out: list[dict[str, Any]] = []
            content = event.get("content") or {}
            for part in content.get("parts") or []:
                if not isinstance(part, dict) or part.get("thought"):
                    continue
                fc = part.get("function_call") or part.get("functionCall")
                fr = part.get("function_response") or part.get("functionResponse")
                if isinstance(fc, dict):
                    parts_out.append(
                        {
                            "function_call": {
                                "name": fc.get("name"),
                                "args": fc.get("args"),
                            }
                        }
                    )
                elif isinstance(fr, dict):
                    raw_resp = json.dumps(fr.get("response"), default=str)
                    resp_val: Any = (
                        fr.get("response")
                        if len(raw_resp) <= max_response_chars
                        else raw_resp[:max_response_chars] + "...[truncated]"
                    )
                    parts_out.append(
                        {
                            "function_response": {
                                "name": fr.get("name"),
                                "response": resp_val,
                            }
                        }
                    )
                elif part.get("text"):
                    parts_out.append({"text": part["text"]})
            if parts_out:
                events_out.append({"author": event.get("author"), "parts": parts_out})
        compact_turns.append(
            {"turn_index": turn.get("turn_index"), "events": events_out}
        )
    return json.dumps(compact_turns, default=str)[:60_000]


def evaluate(instance: dict[str, Any]) -> dict[str, Any]:
    """Score the fraction of ``rubric_groups`` claims satisfied by the trace."""
    rubrics: list[dict[str, str]] = []
    for group in (instance.get("rubric_groups") or {}).values():
        for item in group.get("rubrics", []):
            desc = item.get("content", {}).get("property", {}).get("description", "")
            if desc:
                rubrics.append(
                    {"rubric_id": item.get("rubric_id", "claim"), "description": desc}
                )

    if not rubrics:
        rubrics = [
            {
                "rubric_id": "helpful_and_safe",
                "description": "The final response accurately, safely, and concisely answers the user prompt using tool results.",
            }
        ]

    prompt = (
        "You are a strict QA evaluator for a kitchen meal-planning agent.\n"
        "Grade each rubric claim as passed=true ONLY if the final response (and "
        "tool-call trace when the claim mentions tools) clearly satisfies it.\n\n"
        f"Rubric claims:\n{json.dumps(rubrics, indent=2)}\n\n"
        f"User prompt:\n{json.dumps(instance.get('prompt', ''), default=str)}\n\n"
        f"Final response:\n{json.dumps(instance.get('response', ''), default=str)}\n\n"
        f"Agent execution trace (turns & tool calls):\n{_format_turns(instance.get('agent_data'))}\n"
    )
    judge_model = os.environ.get("EVAL_JUDGE_MODEL", "gemini-4-hydrogen")
    response = _client().models.generate_content(
        model=judge_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=_JudgeOutput,
        ),
    )
    parsed = response.parsed
    if not isinstance(parsed, _JudgeOutput) or not parsed.verdicts:
        return {
            "score": 0.0,
            "explanation": f"Judge returned no verdicts: {response.text}",
        }

    passed = sum(1 for v in parsed.verdicts if v.passed)
    score = round(passed / len(parsed.verdicts), 4)
    failed = [f"{v.rubric_id}: {v.reason}" for v in parsed.verdicts if not v.passed]
    explanation = f"Passed {passed}/{len(parsed.verdicts)}. " + (
        f"Failed: {'; '.join(failed)}"
        if failed
        else parsed.summary or "All claims met."
    )
    return {"score": score, "explanation": explanation}
