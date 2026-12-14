"""Recipe registry: 24 parameterized 32x32 generators + silhouette index."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from shunya_factory.recipes import characters, items, props_and_ornaments, silhouettes, tiles
from shunya_factory.schema import RecipeOutput
from shunya_rag.index import IconRAGIndex

RecipeFn = Callable[..., RecipeOutput]

ALL_RECIPES: dict[str, RecipeFn] = {}
ALL_RECIPES.update(characters.RECIPES)
ALL_RECIPES.update(items.RECIPES)
ALL_RECIPES.update(tiles.RECIPES)
ALL_RECIPES.update(props_and_ornaments.RECIPES)


def list_recipe_ids() -> list[str]:
    return sorted(ALL_RECIPES.keys())


def get_recipe(recipe_id: str) -> RecipeFn:
    if recipe_id not in ALL_RECIPES:
        raise KeyError(f"unknown recipe_id: {recipe_id}")
    return ALL_RECIPES[recipe_id]


def run_recipe(recipe_id: str, seed: int = 0, **kwargs: Any) -> RecipeOutput:
    return get_recipe(recipe_id)(seed=seed, **kwargs)


def build_silhouette_index(encode_fn: Callable[[Sequence[str]], Any] | None = None) -> IconRAGIndex:
    return silhouettes.build_silhouette_index(encode_fn=encode_fn)


__all__ = [
    "ALL_RECIPES",
    "build_silhouette_index",
    "get_recipe",
    "list_recipe_ids",
    "run_recipe",
]
