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

"""Synthetic seed catalog, allergen map, substitutions, and shelf-life data."""

from app.data.seed_catalog import (
    ALLERGEN_DERIVATIVES,
    ALWAYS_AVAILABLE_BASICS,
    INGREDIENT_ALIASES,
    SEED_RECIPES,
    SHELF_LIFE_DEFAULTS,
    SUBSTITUTIONS,
    build_demo_household_seed,
    canonicalize_ingredient,
    detect_allergens_in_ingredient,
    infer_item_metadata,
)

__all__ = [
    "ALLERGEN_DERIVATIVES",
    "ALWAYS_AVAILABLE_BASICS",
    "INGREDIENT_ALIASES",
    "SEED_RECIPES",
    "SHELF_LIFE_DEFAULTS",
    "SUBSTITUTIONS",
    "build_demo_household_seed",
    "canonicalize_ingredient",
    "detect_allergens_in_ingredient",
    "infer_item_metadata",
]
