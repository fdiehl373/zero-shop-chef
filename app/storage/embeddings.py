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

"""Vector embedding providers for semantic recipe retrieval.

- ``LocalHashEmbeddingProvider``: deterministic, zero-network, L2-normalized
  feature-hashing vector over unigrams, bigrams, and culinary synonyms so
  vector search works offline on local machines and in CI.
- ``GeminiEmbeddingProvider``: calls ``gemini-embedding-001`` (or configured
  ``EMBEDDING_MODEL``) via ``google-genai`` with automatic fallback to the
  local provider if the API call fails.
"""

from __future__ import annotations

import abc
import hashlib
import itertools
import math
import re
from typing import Any

from app.config import get_settings
from app.observability.logging import get_logger

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SYNONYM_EXPANSION: dict[str, tuple[str, ...]] = {
    "fast": ("quick", "15", "minute"),
    "quick": ("fast", "easy", "weeknight"),
    "spicy": ("chili", "red", "pepper", "flakes", "curry", "paprika"),
    "creamy": ("yogurt", "coconut", "cheese", "feta", "comfort"),
    "healthy": ("vegan", "vegetarian", "spinach", "lentils", "bowl"),
    "cozy": ("soup", "curry", "comfort", "warm"),
    "leftover": ("rescue", "fried", "rice", "frittata", "soup"),
    "leftovers": ("rescue", "fried", "rice", "frittata", "soup"),
    "noodles": ("pasta", "spaghetti"),
    "veggie": ("vegetarian", "spinach", "pepper", "carrot", "mushrooms"),
    "protein": ("tofu", "eggs", "chickpeas", "lentils", "salmon", "chicken"),
}


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length float vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def recipe_to_document(recipe: dict[str, Any]) -> str:
    """Serialize a recipe dict into a rich searchable text document."""
    ing_names = " ".join(str(i["name"]) for i in recipe.get("ingredients", []))
    tags = " ".join(recipe.get("tags", []))
    return (
        f"{recipe['title']} | {recipe.get('cuisine', '')} | {tags} | "
        f"{recipe.get('prep_minutes', 0)} minutes | {ing_names}"
    )


class EmbeddingProvider(abc.ABC):
    """Interface for converting text into dense float vectors."""

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Identifier of the embedding backend/model."""

    @abc.abstractmethod
    def embed(self, text: str) -> list[float]:
        """Return an embedding vector for ``text``."""


class LocalHashEmbeddingProvider(EmbeddingProvider):
    """Deterministic L2-normalized signed feature-hashing embedder."""

    def __init__(self, dims: int = 256) -> None:
        self._dims = dims

    @property
    def name(self) -> str:
        return f"local-hash-{self._dims}"

    def embed(self, text: str) -> list[float]:
        tokens = _TOKEN_RE.findall(text.lower())
        expanded: list[str] = list(tokens)
        for tok in tokens:
            expanded.extend(_SYNONYM_EXPANSION.get(tok, ()))
        bigrams = [f"{a}_{b}" for a, b in itertools.pairwise(tokens)]

        vec = [0.0] * self._dims
        for feature, weight in [
            *((t, 1.0) for t in expanded),
            *((bg, 0.7) for bg in bigrams),
        ]:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dims
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Vertex AI / Gemini API embedding provider with local fallback.

    Requests a fixed ``output_dimensionality`` (default 768, matching the
    Firestore vector index and staying under Firestore's 2048-dimension limit)
    and L2-normalizes truncated Matryoshka vectors for cosine similarity.
    """

    def __init__(
        self,
        model: str | None = None,
        output_dimensionality: int | None = None,
        client: Any | None = None,
        fallback: EmbeddingProvider | None = None,
    ) -> None:
        settings = get_settings()
        self._model = model or settings.models.embedding_model
        self._dims = (
            output_dimensionality
            if output_dimensionality is not None
            else settings.models.embedding_dimensions
        )
        self._client = client
        self._fallback = fallback or LocalHashEmbeddingProvider(dims=self._dims)

    @property
    def name(self) -> str:
        return f"gemini:{self._model}:{self._dims}"

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai

            self._client = genai.Client()
        return self._client

    def embed(self, text: str) -> list[float]:
        try:
            from google.genai import types

            response = self._get_client().models.embed_content(
                model=self._model,
                contents=text,
                config=types.EmbedContentConfig(output_dimensionality=self._dims),
            )
            embeddings = getattr(response, "embeddings", None) or []
            if embeddings and getattr(embeddings[0], "values", None):
                vec = [float(v) for v in embeddings[0].values]
                norm = math.sqrt(sum(v * v for v in vec))
                return [v / norm for v in vec] if norm > 0.0 else vec
        except Exception as exc:
            logger.warning(
                "embeddings.gemini_fallback",
                model=self._model,
                error_type=type(exc).__name__,
            )
        return self._fallback.embed(text)


def build_embedding_provider() -> EmbeddingProvider:
    """Construct the configured ``EmbeddingProvider``."""
    settings = get_settings()
    if settings.embedding_backend == "gemini":
        return GeminiEmbeddingProvider()
    return LocalHashEmbeddingProvider()
