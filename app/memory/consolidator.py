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
        scrubbed_meal = redactor.redact_text(meal_name, allow_remote=True).text
        scrubbed_feedback = redactor.redact_text(feedback_text, allow_remote=True).text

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


async def schedule_session_memory_sync(
    callback_context: CallbackContext,
) -> None:
    """ADK ``after_agent_callback`` that syncs the session to memory in background.

    Adapted from the ``cross-session-memory`` ADK recipe, wrapped in a tracked
    ``asyncio.Task`` so calls to ``SqliteMemoryService`` or Vertex AI Memory
    Bank never delay the user's streamed response.
    """

    async def _sync() -> None:
        with traced_span("memory.sync_session_to_memory_service"):
            try:
                await callback_context.add_session_to_memory()
                logger.info(
                    "memory.session_synced",
                    agent=callback_context.agent_name,
                    invocation_id=callback_context.invocation_id,
                )
            except ValueError:
                # Raised by ADK when a standalone Runner has no memory_service configured.
                logger.debug(
                    "memory.session_sync_skipped",
                    reason="no_memory_service",
                    agent=callback_context.agent_name,
                )
            except Exception as exc:
                logger.warning(
                    "memory.session_sync_failed",
                    agent=callback_context.agent_name,
                    error_type=type(exc).__name__,
                )

    _track_task(_sync(), name=f"session-memory:{callback_context.invocation_id}")
