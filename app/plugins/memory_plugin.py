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

"""App-wide ADK plugin that syncs PII-scrubbed sessions to memory after each run."""

from __future__ import annotations

from google.adk.agents.invocation_context import InvocationContext
from google.adk.plugins.base_plugin import BasePlugin

from app.memory.consolidator import schedule_invocation_memory_sync


class MemorySyncPlugin(BasePlugin):
    """Dispatches non-blocking, PII-redacted session-memory sync on run completion.

    Hooking ``after_run_callback`` at the ``App`` level ensures turns delegated
    to specialist sub-agents (inventory, meal planning, Friday rescue) are synced
    exactly once, rather than relying on the root agent's ``after_agent_callback``.
    """

    def __init__(self, name: str = "memory_sync_plugin") -> None:
        super().__init__(name=name)

    async def after_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> None:
        schedule_invocation_memory_sync(invocation_context)
