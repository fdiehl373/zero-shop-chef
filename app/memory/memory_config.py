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

"""Shared Vertex AI / Agent Platform Memory Bank configuration.

Adapted from the ``cross-session-memory`` ADK recipe. Deliberately omits
``USER_PERSONAL_INFO`` to minimize PII retention, extracting only culinary
preferences, explicit cooking instructions, and a custom taste-profile topic.

Apply this config when creating or updating an Agent Runtime instance via the
Agent Platform SDK (``context_spec={"memory_bank_config": build_memory_bank_config()}``).
"""

from __future__ import annotations

from typing import Any


def build_memory_bank_config() -> Any:
    """Build the ``ReasoningEngineContextSpecMemoryBankConfig`` for Agent Runtime."""
    from agentplatform._genai.types import (
        ManagedTopicEnum,
    )
    from agentplatform._genai.types import (
        MemoryBankCustomizationConfig as CustomizationConfig,
    )
    from agentplatform._genai.types import (
        MemoryBankCustomizationConfigMemoryTopic as MemoryTopic,
    )
    from agentplatform._genai.types import (
        MemoryBankCustomizationConfigMemoryTopicCustomMemoryTopic as CustomMemoryTopic,
    )
    from agentplatform._genai.types import (
        MemoryBankCustomizationConfigMemoryTopicManagedMemoryTopic as ManagedMemoryTopic,
    )
    from agentplatform._genai.types import (
        ReasoningEngineContextSpecMemoryBankConfig as MemoryBankConfig,
    )

    return MemoryBankConfig(
        customization_configs=[
            CustomizationConfig(
                memory_topics=[
                    MemoryTopic(
                        managed_memory_topic=ManagedMemoryTopic(
                            managed_topic_enum=ManagedTopicEnum.USER_PREFERENCES,
                        ),
                    ),
                    MemoryTopic(
                        managed_memory_topic=ManagedMemoryTopic(
                            managed_topic_enum=ManagedTopicEnum.EXPLICIT_INSTRUCTIONS,
                        ),
                    ),
                    MemoryTopic(
                        custom_memory_topic=CustomMemoryTopic(
                            label="CULINARY_TASTE_PROFILE",
                            description=(
                                "Durable cooking preferences: liked/disliked dishes "
                                "and ingredients, spice tolerance, weeknight prep-time "
                                "limits, and cleanup preferences. Exclude all PII."
                            ),
                        ),
                    ),
                ],
            ),
        ],
    )
