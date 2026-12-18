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

"""Non-blocking asynchronous memory consolidation and ADK session-memory sync.

Expensive memory extraction and consolidation run as tracked background
``asyncio.Task`` instances so user-facing replies are never blocked. Every
feedback string is scrubbed through ``PiiRedactor`` before storage or LLM
extraction, and callers (such as FastAPI lifespan shutdown or tests) can await
``drain_background_memory_tasks()`` for clean teardown.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Coroutine
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.sessions.session import Session
from google.genai import types

from app.config import get_settings
from app.observability.logging import get_logger
from app.observability.pii import get_pii_redactor
from app.observability.tracing import traced_span
from app.schemas import ExtractedTastePreferences
from app.storage import get_kitchen_store
from app.storage.base import KitchenStore

logger = get_logger(__name__)

# Strong references keep fire-and-forget tasks from being garbage-collected.
_BACKGROUND_TASKS: set[asyncio.Task[Any]] = set()

_DISLIKE_RE = re.compile(
    r"(?i)\b(?:hate|hated|dislike|disliked|no more|skip|avoid|don't like|do not like|less)\s+"
    r"([a-z][a-z\s-]{1,30}?)(?=[.,;!]|$|\s+(?:next|please|in|on|and|but)\b)"
)
_LIKE_RE = re.compile(
    r"(?i)\b(?:love|loved|really liked|enjoyed|favorite|favourite|more)\s+"
    r"([a-z][a-z\s-]{1,30}?)(?=[.,;!]|$|\s+(?:next|please|and|but)\b)"
)
_STOP_PHRASES = frozenset({"it", "this", "that", "the meal", "the dish", "dinner"})


def _track_task(coro: Coroutine[Any, Any, Any], *, name: str) -> asyncio.Task[Any]:
    task = asyncio.create_task(coro, name=name)
    _BACKGROUND_TASKS.add(task)

    def _on_done(done: asyncio.Task[Any]) -> None:
        _BACKGROUND_TASKS.discard(done)
        if done.cancelled():
            return
        exc = done.exception()
        if exc is not None:
            logger.warning(
                "memory.background_task_failed",
                task_name=done.get_name(),
                error_type=type(exc).__name__,
            )

    task.add_done_callback(_on_done)
    return task


def pending_background_task_count() -> int:
    """Return the number of currently active background memory tasks."""
    return len(_BACKGROUND_TASKS)


async def drain_background_memory_tasks(timeout: float = 10.0) -> int:
    """Await all in-flight background memory tasks up to ``timeout`` seconds."""
    if not _BACKGROUND_TASKS:
        return 0
    snapshot = list(_BACKGROUND_TASKS)
    done, pending = await asyncio.wait(snapshot, timeout=timeout)
    for task in pending:
        task.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)
    return len(done)


def extract_preferences_heuristic(
    meal_name: str, feedback_text: str, rating: int | None = None
) -> ExtractedTastePreferences:
    """Deterministic, zero-network extraction of taste preferences."""
    lower = feedback_text.lower()
    likes: list[str] = []
    dislikes: list[str] = []
    notes: list[str] = []
    spice = "unchanged"

    if any(
        phrase in lower
        for phrase in (
            "too spicy",
            "less spicy",
            "less chili",
            "less chilli",
            "too hot",
            "milder",
            "mild",
        )
    ):
        spice = "mild"
    elif any(
        phrase in lower
        for phrase in (
            "spicier",
            "more spicy",
            "more chili",
            "extra heat",
            "love spicy",
        )
    ):
        spice = "spicy"
    elif "medium spice" in lower or "just right spice" in lower:
        spice = "medium"

    if (rating is not None and rating >= 4) or any(
        phrase in lower
        for phrase in (
            "loved it",
            "loved this",
            "delicious",
            "amazing",
            "great meal",
            "make again",
        )
    ):
        likes.append(meal_name.strip())
    elif (rating is not None and rating <= 2) or any(
        phrase in lower
        for phrase in ("hated it", "didn't like it", "too bland", "never again")
    ):
        dislikes.append(meal_name.strip())

    for match in _DISLIKE_RE.finditer(feedback_text):
        phrase = match.group(1).strip().lower()
        if phrase and phrase not in _STOP_PHRASES and "spicy" not in phrase:
            dislikes.append(phrase)

    for match in _LIKE_RE.finditer(feedback_text):
        phrase = match.group(1).strip().lower()
        if phrase and phrase not in _STOP_PHRASES and "spicy" not in phrase:
            likes.append(phrase)

    if "one-pan" in lower or "fewer dishes" in lower or "less cleanup" in lower:
        notes.append("prefers minimal-cleanup / one-pan meals")
    if "too salty" in lower or "less salt" in lower:
        notes.append("prefers lighter salt seasoning")
    if "quicker" in lower or "took too long" in lower:
        notes.append("prefers shorter active prep times on weeknights")

    return ExtractedTastePreferences(
        likes=sorted(set(likes)),
        dislikes=sorted(set(dislikes)),
        spice_preference=spice,  # type: ignore[arg-type]
        cooking_notes=sorted(set(notes)),
    )


async def _extract_preferences_llm(
    meal_name: str, scrubbed_feedback: str, rating: int | None
) -> ExtractedTastePreferences | None:
    """Use the configured ``lite`` Gemini tier to consolidate taste feedback."""
    settings = get_settings()
    if not settings.enable_llm_memory_consolidation:
        return None
    try:
        from google import genai
        from google.genai import types

        def _call() -> ExtractedTastePreferences | None:
            client = genai.Client()
            prompt = (
                "Extract durable culinary taste preferences from this single meal "
                "feedback. Do NOT include any personal identifiers, names, emails, "
                "or addresses. Only return preferences clearly stated.\n"
                f"Meal: {meal_name}\n"
                f"Rating (1-5 or None): {rating}\n"
                f"Feedback: {scrubbed_feedback}\n"
            )
            response = client.models.generate_content(
                model=settings.models.lite_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ExtractedTastePreferences,
                ),
            )
            parsed = response.parsed
            if isinstance(parsed, ExtractedTastePreferences):
                return parsed
            return None

        return await asyncio.to_thread(_call)
    except Exception as exc:
        logger.warning(
            "memory.llm_consolidation_fallback",
            model=settings.models.lite_model,
            error_type=type(exc).__name__,
        )
        return None


async def consolidate_taste_feedback(
    *,
    household_id: str,
    meal_name: str,
    feedback_text: str,
    rating: int | None = None,
    store: KitchenStore | None = None,
) -> int:
    """Scrub, extract, and persist durable taste preferences asynchronously."""
    with traced_span(
        "memory.consolidate_taste_feedback",
        {"memory.household_scoped": True},
    ) as span:
        redactor = get_pii_redactor()
        # Run in a worker thread so optional Cloud DLP RPCs do not block the loop.
        scrubbed_meal_res, scrubbed_feedback_res = await asyncio.gather(
            asyncio.to_thread(redactor.redact_text, meal_name, allow_remote=True),
            asyncio.to_thread(redactor.redact_text, feedback_text, allow_remote=True),
        )
        scrubbed_meal = scrubbed_meal_res.text
        scrubbed_feedback = scrubbed_feedback_res.text

        extracted = await _extract_preferences_llm(
            scrubbed_meal, scrubbed_feedback, rating
        )
        source_mode = "llm_lite"
        if extracted is None:
            extracted = extract_preferences_heuristic(
                scrubbed_meal, scrubbed_feedback, rating
            )
            source_mode = "heuristic"

        records: list[dict[str, Any]] = []
        for item in extracted.likes:
            clean = redactor.redact_text(item, allow_remote=False).text
            records.append(
                {
                    "category": "like",
                    "value": clean,
                    "source_meal": scrubbed_meal,
                    "confidence": 0.9 if source_mode == "llm_lite" else 0.8,
                }
            )
        for item in extracted.dislikes:
            clean = redactor.redact_text(item, allow_remote=False).text
            records.append(
                {
                    "category": "dislike",
                    "value": clean,
                    "source_meal": scrubbed_meal,
                    "confidence": 0.9 if source_mode == "llm_lite" else 0.8,
                }
            )
        if extracted.spice_preference != "unchanged":
            records.append(
                {
                    "category": "spice_preference",
                    "value": extracted.spice_preference,
                    "source_meal": scrubbed_meal,
                    "confidence": 0.95,
                }
            )
        for note in extracted.cooking_notes:
            clean = redactor.redact_text(note, allow_remote=False).text
            records.append(
                {
                    "category": "note",
                    "value": clean,
                    "source_meal": scrubbed_meal,
                    "confidence": 0.85,
                }
            )

        target_store = store or get_kitchen_store()
        stored = await asyncio.to_thread(
            target_store.upsert_taste_memories, household_id, records
        )
        span.set_attribute("memory.mode", source_mode)
        span.set_attribute("memory.stored_count", stored)
        logger.info(
            "memory.taste_consolidated",
            mode=source_mode,
            stored_count=stored,
            meal_name=scrubbed_meal,
        )
        return stored


def schedule_taste_consolidation(
    *,
    household_id: str,
    meal_name: str,
    feedback_text: str,
    rating: int | None = None,
    store: KitchenStore | None = None,
) -> str:
    """Dispatch taste-memory consolidation without blocking the active turn.

    Returns ``"scheduled_async"`` when an event loop is running, or
    ``"completed_inline"`` when called from a synchronous context (e.g. a
    standalone script).
    """
    coro = consolidate_taste_feedback(
        household_id=household_id,
        meal_name=meal_name,
        feedback_text=feedback_text,
        rating=rating,
        store=store,
    )
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(coro)
        return "completed_inline"

    _track_task(coro, name=f"taste-memory:{household_id}")
    return "scheduled_async"


def sanitize_session_for_memory(
    session: Session, *, allow_remote: bool = True
) -> Session:
    """Return a deep copy of ``session`` with PII scrubbed before memory storage.

    Redacts event text, tool-call arguments, tool responses, and session/delta
    state, and replaces inline binary payloads (such as uploaded receipt photos)
    with a placeholder so raw PII never reaches ``SqliteMemoryService`` or
    Vertex AI Memory Bank. The live ADK session object is not mutated.
    """
    redactor = get_pii_redactor()
    copied = session.model_copy(deep=True)
    if copied.state:
        copied.state = redactor.redact_value(copied.state, allow_remote=False)

    for event in copied.events:
        if event.actions and event.actions.state_delta:
            event.actions.state_delta = redactor.redact_value(
                event.actions.state_delta, allow_remote=False
            )
        content = event.content
        if not content or not content.parts:
            continue
        new_parts: list[types.Part] = []
        for part in content.parts:
            if getattr(part, "inline_data", None) is not None:
                new_parts.append(
                    types.Part.from_text(
                        text="[Attachment omitted from long-term memory]"
                    )
                )
                continue
            updated = part
            if isinstance(part.text, str) and part.text:
                clean_text = redactor.redact_text(
                    part.text, allow_remote=allow_remote
                ).text
                updated = updated.model_copy(update={"text": clean_text})
            if part.function_call is not None and part.function_call.args:
                clean_args = redactor.redact_value(
                    part.function_call.args, allow_remote=allow_remote
                )
                updated = updated.model_copy(
                    update={
                        "function_call": part.function_call.model_copy(
                            update={"args": clean_args}
                        )
                    }
                )
            if part.function_response is not None and part.function_response.response:
                clean_resp = redactor.redact_value(
                    part.function_response.response, allow_remote=False
                )
                updated = updated.model_copy(
                    update={
                        "function_response": part.function_response.model_copy(
                            update={"response": clean_resp}
                        )
                    }
                )
            new_parts.append(updated)
        content.parts = new_parts
    return copied


def schedule_invocation_memory_sync(invocation_context: InvocationContext) -> bool:
    """Schedule a PII-scrubbed background sync of the session to the memory service.

    Called from ``MemorySyncPlugin.after_run_callback`` so every completed
    invocation syncs once, including turns delegated to sub-agents (where the
    root agent's ``after_agent_callback`` does not fire). Returns ``True`` when
    a background task was scheduled.
    """
    memory_service = getattr(invocation_context, "memory_service", None)
    session = getattr(invocation_context, "session", None)
    inv_id = getattr(invocation_context, "invocation_id", "unknown")
    agent = getattr(invocation_context, "agent", None)
    agent_name = agent.name if agent is not None else "unknown"

    if memory_service is None or session is None:
        logger.debug(
            "memory.session_sync_skipped",
            reason="no_memory_service",
            agent=agent_name,
            invocation_id=inv_id,
        )
        return False

    if not getattr(session, "events", None):
        return False

    if session.state.get("last_guardrail_blocked_invocation") == inv_id:
        logger.info(
            "memory.session_sync_skipped",
            reason="blocked_by_guardrail",
            agent=agent_name,
            invocation_id=inv_id,
        )
        return False

    # Snapshot synchronously before a subsequent turn mutates session.events.
    snapshot = session.model_copy(deep=True)

    async def _sync() -> None:
        with traced_span("memory.sync_session_to_memory_service"):
            try:
                sanitized = await asyncio.to_thread(
                    sanitize_session_for_memory, snapshot, allow_remote=True
                )
                await memory_service.add_session_to_memory(sanitized)
                logger.info(
                    "memory.session_synced",
                    agent=agent_name,
                    invocation_id=inv_id,
                    pii_scrubbed=True,
                )
            except Exception as exc:
                logger.warning(
                    "memory.session_sync_failed",
                    agent=agent_name,
                    invocation_id=inv_id,
                    error_type=type(exc).__name__,
                )

    _track_task(_sync(), name=f"session-memory:{inv_id}")
    return True


async def schedule_session_memory_sync(
    callback_context: CallbackContext,
) -> None:
    """ADK ``after_agent_callback`` wrapper delegating to sanitized memory sync."""
    inv_ctx = getattr(callback_context, "_invocation_context", None)
    if inv_ctx is None:
        logger.debug(
            "memory.session_sync_skipped",
            reason="no_invocation_context",
            agent=callback_context.agent_name,
        )
        return
    schedule_invocation_memory_sync(inv_ctx)
