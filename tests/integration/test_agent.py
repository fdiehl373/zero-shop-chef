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

"""Live integration test exercising the full ADK ``App`` (plugins + memory + stream)."""

from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.memory.in_memory_memory_service import InMemoryMemoryService
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from app.agent import app as adk_app


def test_agent_stream() -> None:
    """Verify the agent streams at least one text event through the full App."""
    session_service = InMemorySessionService()
    memory_service = InMemoryMemoryService()

    session = session_service.create_session_sync(
        user_id="integration_test_user", app_name=adk_app.name
    )
    runner = Runner(
        app=adk_app,
        session_service=session_service,
        memory_service=memory_service,
    )

    message = types.Content(
        role="user",
        parts=[types.Part.from_text(text="Hi! What can you help me cook this week?")],
    )

    events = list(
        runner.run(
            new_message=message,
            user_id="integration_test_user",
            session_id=session.id,
            run_config=RunConfig(streaming_mode=StreamingMode.SSE),
        )
    )
    assert len(events) > 0, "Expected at least one event"
    assert any(
        event.content
        and event.content.parts
        and any(part.text for part in event.content.parts)
        for event in events
    ), "Expected at least one event with text content"
