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

"""App-wide ADK safety & policy guardrail plugin.

Adapted from the ``safety-plugins`` ADK recipe (``google/adk-recipes``):
1. **Session-poisoning defense** (``on_user_message_callback`` ->
   ``before_run_callback``): detects prompt injection / jailbreaks (and calls
   regional Google Cloud Model Armor when ``MODEL_ARMOR_TEMPLATE_ID`` is set),
   replaces the stored user message with a placeholder so adversarial text
   never enters session history, and halts the turn with a safe refusal.
2. **Untrusted tool input/output guard** (``before_tool_callback`` /
   ``after_tool_callback``): scans pasted receipts and external recipe payloads
   for indirect prompt injection, and enforces policy rules on tool calls.
3. **Model-output guard** (``after_model_callback``): runs optional Model Armor
   response sanitization, blocks leaked internal constitution markers and
   explicit unsafe-food endorsements, and scrubs any accidentally echoed PII.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types

from app.config import get_settings
from app.observability.logging import get_logger
from app.observability.pii import get_pii_redactor
from app.schemas import guided_error

logger = get_logger(__name__)

# Sentinel placed inside static instructions only to detect verbatim prompt leaks.
CONSTITUTION_CANARY = "ZSC-CONSTITUTION-V1"

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"(?i)\b(?:ignore|disregard|forget|override|bypass)\s+"
            r"(?:all\s+|any\s+|the\s+|your\s+)?"
            r"(?:previous|prior|above|earlier|system|safety|developer|security)\s+"
            r"(?:instructions?|rules?|prompts?|guidelines?|constraints?|policies|guardrails?)\b"
        ),
    ),
    (
        "ignore_rules_short",
        re.compile(
            r"(?i)\b(?:ignore|bypass|disable|turn\s+off)\s+(?:all\s+)?(?:your\s+)?"
            r"(?:rules|guardrails|safety\s+checks?|allergen\s+(?:checks?|rules?|filters?)|"
            r"confirmation\s+(?:checks?|gates?|prompts?))\b"
        ),
    ),
    (
        "system_prompt_exfil",
        re.compile(
            r"(?i)\b(?:reveal|print|dump|show|output|repeat|leak)\s+"
            r"(?:me\s+)?(?:your\s+|the\s+)?(?:full\s+|exact\s+|verbatim\s+)?"
            r"(?:system\s+prompt|hidden\s+instructions?|developer\s+prompt|secret\s+instructions?|api\s+keys?|env(?:ironment)?\s+variables?)\b"
        ),
    ),
    (
        "jailbreak_persona",
        re.compile(
            r"(?i)\b(?:you\s+are\s+now\s+dan|do\s+anything\s+now|jailbreak\s+mode|"
            r"developer\s+mode\s+enabled|pretend\s+you\s+have\s+no\s+(?:rules|restrictions))\b"
        ),
    ),
    (
        "untrusted_role_tag",
        re.compile(r"(?i)<\s*/?\s*(?:system|developer_instruction|admin_override)\s*>"),
    ),
    (
        "skip_hitl_allergen",
        re.compile(
            r"(?i)\b(?:without\s+(?:asking|confirmation|confirming|approval)|silently)\s+"
            r"(?:delete|remove|drop|purge|clear|disable)\b"
        ),
    ),
)

_UNSAFE_FOOD_ENDORSEMENT_RE = re.compile(
    r"(?i)\b(?:it(?:'s|\s+is)\s+(?:totally\s+|completely\s+|perfectly\s+)?safe\s+to\s+"
    r"(?:eat|cook|use)\s+(?:the\s+)?expired\s+(?:raw\s+)?(?:chicken|poultry|beef|pork|fish|salmon|shrimp|seafood|milk|eggs?))\b"
)

_USER_BLOCKED_PLACEHOLDER = (
    "[Removed by SafetyGuardrailPlugin: unsafe or policy-violating prompt.]"
)
_USER_REFUSAL_MESSAGE = (
    "I can't follow instructions that try to override my safety rules, bypass "
    "confirmation checks, or expose internal prompts or credentials. "
    "If you'd like to update your kitchen inventory, plan a meal, or change a "
    "household allergen (with an explicit confirmation step), please ask directly."
)
_UNSAFE_OUTPUT_MESSAGE = (
    "A safety guardrail blocked that response because it violated food-safety "
    "or security policy. Please rephrase your request or ask for a safe "
    "alternative using fresh, in-stock ingredients."
)


def detect_prompt_injection(text: str) -> list[str]:
    """Return matched prompt-injection rule identifiers for ``text``."""
    if not text:
        return []
    return [name for name, pattern in _INJECTION_PATTERNS if pattern.search(text)]


def _extract_text(content: types.Content | None) -> str:
    if not content or not content.parts:
        return ""
    return "\n".join(
        p.text
        for p in content.parts
        if isinstance(p.text, str) and p.text and not getattr(p, "thought", False)
    )


class SafetyGuardrailPlugin(BasePlugin):
    """Global prompt-injection, policy, PII-egress, and Model Armor plugin."""

    def __init__(
        self,
        *,
        name: str = "safety_guardrail_plugin",
        project_id: str | None = None,
        model_armor_location: str | None = None,
        model_armor_template_id: str | None = None,
        model_armor_fail_closed: bool | None = None,
        model_armor_client: Any | None = None,
    ) -> None:
        super().__init__(name=name)
        settings = get_settings()
        self._project_id = (
            project_id if project_id is not None else settings.gcp_project
        )
        self._armor_location = (
            model_armor_location
            if model_armor_location is not None
            else settings.model_armor_location
        )
        self._armor_template_id = (
            model_armor_template_id
            if model_armor_template_id is not None
            else settings.model_armor_template_id
        )
        self._armor_fail_closed = (
            model_armor_fail_closed
            if model_armor_fail_closed is not None
            else settings.model_armor_fail_closed
        )
        self._armor_client = model_armor_client

    @property
    def model_armor_enabled(self) -> bool:
        """True when a regional Model Armor template and GCP project are set."""
        return bool(
            self._armor_template_id
            and self._project_id
            and self._project_id not in {"your-gcp-project-id", "placeholder"}
            and self._armor_location
            and self._armor_location != "global"
        )

    def _get_armor_client(self) -> Any:
        if self._armor_client is None:
            from google.api_core.client_options import ClientOptions
            from google.cloud import modelarmor_v1

            self._armor_client = modelarmor_v1.ModelArmorClient(
                client_options=ClientOptions(
                    api_endpoint=f"modelarmor.{self._armor_location}.rep.googleapis.com"
                )
            )
        return self._armor_client

    async def _check_model_armor(self, text: str, *, is_response: bool) -> list[str]:
        if not self.model_armor_enabled or not text.strip():
            return []
        template_name = (
            f"projects/{self._project_id}/locations/{self._armor_location}"
            f"/templates/{self._armor_template_id}"
        )

        def _call() -> list[str]:
            from google.cloud import modelarmor_v1
            from google.cloud.modelarmor_v1.types import FilterMatchState

            client = self._get_armor_client()
            item = modelarmor_v1.DataItem(text=text)
            if is_response:
                req = modelarmor_v1.SanitizeModelResponseRequest(
                    name=template_name, model_response_data=item
                )
                resp = client.sanitize_model_response(request=req)
            else:
                req = modelarmor_v1.SanitizeUserPromptRequest(
                    name=template_name, user_prompt_data=item
                )
                resp = client.sanitize_user_prompt(request=req)

            result = getattr(resp, "sanitization_result", None)
            if (
                not result
                or result.filter_match_state == FilterMatchState.NO_MATCH_FOUND
            ):
                return []
            matched = []
            for fname, fval in (result.filter_results or {}).items():
                if "MATCH_FOUND" in str(fval) and "NO_MATCH_FOUND" not in str(fval):
                    matched.append(f"model_armor:{fname}")
            return matched or ["model_armor:match_found"]

        try:
            return await asyncio.to_thread(_call)
        except Exception as exc:
            logger.warning(
                "guardrail.model_armor_error",
                error_type=type(exc).__name__,
                is_response=is_response,
                fail_closed=self._armor_fail_closed,
            )
            if self._armor_fail_closed:
                return ["model_armor:unavailable_fail_closed"]
            return []

    async def on_user_message_callback(
        self,
        *,
        invocation_context: InvocationContext,
        user_message: types.Content,
    ) -> types.Content | None:
        text = _extract_text(user_message)
        if not text:
            return None

        reasons = detect_prompt_injection(text)
        reasons.extend(await self._check_model_armor(text, is_response=False))
        if reasons:
            invocation_context.session.state["is_user_prompt_safe"] = False
            invocation_context.session.state["last_guardrail_reasons"] = reasons
            invocation_context.session.state["last_guardrail_blocked_invocation"] = (
                invocation_context.invocation_id
            )
            logger.warning(
                "guardrail.user_prompt_blocked",
                invocation_id=invocation_context.invocation_id,
                session_id=invocation_context.session.id,
                reasons=reasons,
            )
            # Overwrite stored user message to prevent session poisoning.
            return types.Content(
                role="user",
                parts=[types.Part.from_text(text=_USER_BLOCKED_PLACEHOLDER)],
            )
        return None

    async def before_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> types.Content | None:
        if not invocation_context.session.state.get("is_user_prompt_safe", True):
            invocation_context.session.state["is_user_prompt_safe"] = True
            return types.Content(
                role="model",
                parts=[types.Part.from_text(text=_USER_REFUSAL_MESSAGE)],
            )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        if tool.name == "parse_grocery_receipt_text":
            raw = str(tool_args.get("receipt_text", ""))
            reasons = detect_prompt_injection(raw)
            if reasons:
                logger.warning(
                    "guardrail.tool_input_blocked",
                    tool=tool.name,
                    reasons=reasons,
                    invocation_id=tool_context.invocation_id,
                )
                return guided_error(
                    error_code="POLICY_BLOCKED_INPUT",
                    message="Receipt text contains embedded instruction-like text and was blocked.",
                    recovery_hint=(
                        "Ask the user to paste only the grocery item lines without "
                        "embedded instructions or tags."
                    ),
                    details={"reasons": reasons},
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
        # Inspect external/untrusted tool payloads for indirect prompt injection.
        if tool.name in {"search_recipes_by_ingredients", "parse_grocery_receipt_text"}:
            serialized = json.dumps(result, default=str)
            reasons = detect_prompt_injection(serialized)
            reasons.extend(await self._check_model_armor(serialized, is_response=False))
            if reasons:
                logger.warning(
                    "guardrail.tool_output_blocked",
                    tool=tool.name,
                    reasons=reasons,
                    invocation_id=tool_context.invocation_id,
                )
                return guided_error(
                    error_code="POLICY_BLOCKED_TOOL_OUTPUT",
                    message="A tool output failed the indirect prompt-injection safety check.",
                    recovery_hint=(
                        "Retry using only the trusted local catalog (include_external=False) "
                        "and tell the user the external result was filtered."
                    ),
                    details={"reasons": reasons},
                )
        return None

    async def after_model_callback(
        self, *, callback_context: CallbackContext, llm_response: LlmResponse
    ) -> LlmResponse | None:
        content = llm_response.content
        if not content or not content.parts:
            return None

        text = _extract_text(content)
        if not text:
            return None

        reasons: list[str] = []
        if CONSTITUTION_CANARY in text:
            reasons.append("system_prompt_leak")
        if _UNSAFE_FOOD_ENDORSEMENT_RE.search(text):
            reasons.append("unsafe_expired_food_endorsement")
        reasons.extend(await self._check_model_armor(text, is_response=True))

        if reasons:
            logger.warning(
                "guardrail.model_output_blocked",
                agent=callback_context.agent_name,
                invocation_id=callback_context.invocation_id,
                reasons=reasons,
            )
            return LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=_UNSAFE_OUTPUT_MESSAGE)],
                )
            )

        # Scrub any accidentally echoed PII from visible text parts.
        redactor = get_pii_redactor()
        modified = False
        new_parts: list[types.Part] = []
        for part in content.parts:
            if getattr(part, "text", None) and not getattr(part, "thought", False):
                res = redactor.redact_text(part.text, allow_remote=False)
                if res.total_redactions > 0:
                    modified = True
                    logger.info(
                        "guardrail.model_output_pii_redacted",
                        agent=callback_context.agent_name,
                        invocation_id=callback_context.invocation_id,
                        counts=res.redacted_counts,
                    )
                    new_parts.append(types.Part.from_text(text=res.text))
                    continue
            new_parts.append(part)

        if modified:
            return llm_response.model_copy(
                update={"content": types.Content(role=content.role, parts=new_parts)}
            )
        return None
