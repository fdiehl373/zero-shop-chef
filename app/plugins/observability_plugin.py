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

"""App-wide ADK plugin for structured JSON logging, intent/outcome, and OTel spans.

Records:
- ``invocation.started`` / ``invocation.completed`` (with duration)
- ``agent.started`` / ``agent.completed``
- ``tool.intent`` in ``before_tool_callback`` (what the agent *intended* to run,
  with PII-scrubbed, size-bounded arguments)
- ``tool.outcome`` in ``after_tool_callback`` and ``on_tool_error_callback``
  (actual status, error code, duration, and whether a confirmation pause or
  error occurred)
- Linked OpenTelemetry child spans (``zero_shop_chef.tool.<name>``) so every
  tool call links cleanly from query to answer.
- Graceful guided-error recovery if any tool raises an unexpected exception.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

from app.observability.logging import get_logger
from app.observability.pii import get_pii_redactor
from app.observability.tracing import get_tracer
from app.schemas import guided_error

logger = get_logger(__name__)


def _summarize_payload(value: Any, *, max_str: int = 240) -> Any:
    """Redact PII and cap oversized strings/lists before logging."""
    redacted = get_pii_redactor().redact_value(value, allow_remote=False)
    if isinstance(redacted, str):
        return (
            redacted
            if len(redacted) <= max_str
            else f"{redacted[:max_str]}...[truncated:{len(redacted)}]"
        )
    if isinstance(redacted, dict):
        return {
            str(k): _summarize_payload(v, max_str=max_str)
            for k, v in list(redacted.items())[:20]
        }
    if isinstance(redacted, list):
        if len(redacted) <= 8:
            return [_summarize_payload(item, max_str=120) for item in redacted]
        return {
            "count": len(redacted),
            "sample": [_summarize_payload(item, max_str=120) for item in redacted[:3]],
        }
    return redacted


@dataclass
class _InFlightTool:
    started_at: float
    tool_name: str
    intended_args: Any
    span: Span


class ObservabilityPlugin(BasePlugin):
    """Captures structured JSON logs, intent-vs-outcome records, and OTel spans."""

    def __init__(self, name: str = "observability_plugin") -> None:
        super().__init__(name=name)
        self._run_starts: dict[str, tuple[float, Span]] = {}
        self._agent_starts: dict[str, float] = {}
        self._tool_calls: dict[str, _InFlightTool] = {}

    @staticmethod
    def _tool_key(tool: BaseTool, tool_context: ToolContext) -> str:
        call_id = getattr(tool_context, "function_call_id", None)
        if call_id:
            return str(call_id)
        return f"{tool_context.invocation_id}:{tool_context.agent_name}:{tool.name}"

    async def before_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> types.Content | None:
        inv_id = invocation_context.invocation_id
        session_id = invocation_context.session.id
        root_agent_name = (
            invocation_context.agent.name
            if invocation_context.agent is not None
            else "unknown"
        )
        span = get_tracer().start_span(
            "zero_shop_chef.invocation",
            attributes={
                "app.invocation_id": inv_id,
                "app.session_id": session_id,
                "app.root_agent": root_agent_name,
            },
        )
        self._run_starts[inv_id] = (time.perf_counter(), span)
        with trace.use_span(span, end_on_exit=False):
            logger.info(
                "invocation.started",
                invocation_id=inv_id,
                session_id=session_id,
                agent=root_agent_name,
            )
        return None

    async def after_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> None:
        inv_id = invocation_context.invocation_id
        entry = self._run_starts.pop(inv_id, None)
        duration_ms = None
        if entry is not None:
            started_at, span = entry
            duration_ms = round((time.perf_counter() - started_at) * 1000, 2)
            span.set_attribute("app.duration_ms", duration_ms)
            with trace.use_span(span, end_on_exit=False):
                logger.info(
                    "invocation.completed",
                    invocation_id=inv_id,
                    session_id=invocation_context.session.id,
                    duration_ms=duration_ms,
                )
            span.end()
        else:
            logger.info(
                "invocation.completed",
                invocation_id=inv_id,
                session_id=invocation_context.session.id,
                duration_ms=duration_ms,
            )

    async def before_agent_callback(
        self, *, agent: BaseAgent, callback_context: CallbackContext
    ) -> types.Content | None:
        key = f"{callback_context.invocation_id}:{agent.name}"
        self._agent_starts[key] = time.perf_counter()
        logger.info(
            "agent.started",
            invocation_id=callback_context.invocation_id,
            session_id=callback_context.session.id,
            agent=agent.name,
            agent_type=type(agent).__name__,
        )
        return None

    async def after_agent_callback(
        self, *, agent: BaseAgent, callback_context: CallbackContext
    ) -> types.Content | None:
        key = f"{callback_context.invocation_id}:{agent.name}"
        started = self._agent_starts.pop(key, None)
        duration_ms = (
            round((time.perf_counter() - started) * 1000, 2)
            if started is not None
            else None
        )
        logger.info(
            "agent.completed",
            invocation_id=callback_context.invocation_id,
            session_id=callback_context.session.id,
            agent=agent.name,
            duration_ms=duration_ms,
        )
        return None

    async def before_model_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> LlmResponse | None:
        logger.info(
            "model.intent",
            invocation_id=callback_context.invocation_id,
            session_id=callback_context.session.id,
            agent=callback_context.agent_name,
            model=str(llm_request.model or ""),
            message_count=len(llm_request.contents or []),
        )
        return None

    async def after_model_callback(
        self, *, callback_context: CallbackContext, llm_response: LlmResponse
    ) -> LlmResponse | None:
        usage = getattr(llm_response, "usage_metadata", None)
        parts = (
            llm_response.content.parts
            if llm_response.content and llm_response.content.parts
            else []
        )
        tool_calls = [
            p.function_call.name
            for p in parts
            if p.function_call is not None and p.function_call.name
        ]
        logger.info(
            "model.outcome",
            invocation_id=callback_context.invocation_id,
            session_id=callback_context.session.id,
            agent=callback_context.agent_name,
            finish_reason=str(getattr(llm_response, "finish_reason", "") or ""),
            requested_tools=tool_calls,
            prompt_tokens=getattr(usage, "prompt_token_count", None),
            candidate_tokens=getattr(usage, "candidates_token_count", None),
            thought_tokens=getattr(usage, "thoughts_token_count", None),
        )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        key = self._tool_key(tool, tool_context)
        intended_args = _summarize_payload(tool_args)
        span = get_tracer().start_span(
            f"zero_shop_chef.tool.{tool.name}",
            attributes={
                "tool.name": tool.name,
                "app.agent": tool_context.agent_name,
                "app.invocation_id": tool_context.invocation_id,
                "app.session_id": tool_context.session.id,
                "tool.arg_keys": ",".join(sorted(str(k) for k in tool_args)),
            },
        )
        self._tool_calls[key] = _InFlightTool(
            started_at=time.perf_counter(),
            tool_name=tool.name,
            intended_args=intended_args,
            span=span,
        )
        with trace.use_span(span, end_on_exit=False):
            logger.info(
                "tool.intent",
                phase="intent",
                invocation_id=tool_context.invocation_id,
                session_id=tool_context.session.id,
                function_call_id=getattr(tool_context, "function_call_id", None),
                agent=tool_context.agent_name,
                tool=tool.name,
                intended_action=f"execute:{tool.name}",
                intended_args=intended_args,
            )
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        key = self._tool_key(tool, tool_context)
        inflight = self._tool_calls.pop(key, None)
        duration_ms = (
            round((time.perf_counter() - inflight.started_at) * 1000, 2)
            if inflight is not None
            else None
        )
        outcome_status = (
            str(result.get("status", "success"))
            if isinstance(result, dict)
            else "success"
        )
        error_code = result.get("error_code") if isinstance(result, dict) else None
        if (
            isinstance(result, dict)
            and "error" in result
            and outcome_status == "success"
        ):
            outcome_status = "error"

        log_fields: dict[str, Any] = {
            "phase": "outcome",
            "invocation_id": tool_context.invocation_id,
            "session_id": tool_context.session.id,
            "function_call_id": getattr(tool_context, "function_call_id", None),
            "agent": tool_context.agent_name,
            "tool": tool.name,
            "intended_action": f"execute:{tool.name}",
            "actual_status": outcome_status,
            "error_code": error_code,
            "matched_intent": outcome_status == "success",
            "duration_ms": duration_ms,
            "result_keys": (
                sorted(str(k) for k in result.keys())
                if isinstance(result, dict)
                else []
            ),
        }
        if inflight is not None:
            inflight.span.set_attribute("tool.outcome_status", outcome_status)
            if duration_ms is not None:
                inflight.span.set_attribute("tool.duration_ms", duration_ms)
            if error_code:
                inflight.span.set_attribute("tool.error_code", str(error_code))
                inflight.span.set_status(Status(StatusCode.ERROR, str(error_code)))
            else:
                inflight.span.set_status(Status(StatusCode.OK))
            with trace.use_span(inflight.span, end_on_exit=False):
                logger.info("tool.outcome", **log_fields)
            inflight.span.end()
        else:
            logger.info("tool.outcome", **log_fields)
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        key = self._tool_key(tool, tool_context)
        inflight = self._tool_calls.pop(key, None)
        duration_ms = (
            round((time.perf_counter() - inflight.started_at) * 1000, 2)
            if inflight is not None
            else None
        )
        err_fields: dict[str, Any] = {
            "phase": "outcome",
            "invocation_id": tool_context.invocation_id,
            "session_id": tool_context.session.id,
            "function_call_id": getattr(tool_context, "function_call_id", None),
            "agent": tool_context.agent_name,
            "tool": tool.name,
            "intended_action": f"execute:{tool.name}",
            "actual_status": "exception",
            "error_type": type(error).__name__,
            "matched_intent": False,
            "duration_ms": duration_ms,
        }
        if inflight is not None:
            inflight.span.record_exception(error)
            inflight.span.set_attribute("tool.outcome_status", "exception")
            inflight.span.set_status(Status(StatusCode.ERROR, type(error).__name__))
            with trace.use_span(inflight.span, end_on_exit=False):
                logger.error("tool.outcome", **err_fields)
            inflight.span.end()
        else:
            logger.error("tool.outcome", **err_fields)
        return guided_error(
            error_code="UNEXPECTED_TOOL_ERROR",
            message=f"Tool '{tool.name}' failed with {type(error).__name__}.",
            recovery_hint=(
                "Verify the tool arguments match the documented schema and retry "
                "once. If the error persists, inform the user without guessing data."
            ),
        )
