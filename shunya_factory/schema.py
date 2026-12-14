"""RPG tag vocabularies and recipe output schema."""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from shunya_rag.schemas import BlockoutPart

RPG_TAG_SCHEMA: dict[str, list[str]] = {
    "type": [
        "character",
        "monster",
        "weapon",
        "item",
        "tile",
        "tile_edge",
        "prop",
        "structure",
        "fx",
        "frame_ornament",
    ],
    "view": ["side", "topdown", "isometric", "ui_flat"],
    "biome": [
        "dungeon",
        "forest",
        "village",
        "tavern",
        "desert",
        "winter",
        "swamp",
        "lava",
        "harbor",
    ],
    "facing": ["left", "right", "front", "back", "iso_left", "iso_right"],
    "pose": ["idle", "walk", "attack", "cast", "hurt", "open", "closed"],
    "class": [
        "knight",
        "mage",
        "archer",
        "rogue",
        "goblin",
        "skeleton",
        "civilian",
        "animal",
    ],
    "color": [
        "red",
        "blue",
        "green",
        "gold",
        "silver",
        "purple",
        "pink",
        "brown",
        "black",
        "white",
        "cyan",
        "orange",
    ],
    "item": [
        "sword",
        "staff",
        "bow",
        "dagger",
        "shield",
        "potion",
        "key",
        "scroll",
        "chest",
        "lantern",
        "crown",
        "book",
        "none",
    ],
}


class RecipeOutput(BaseModel):
    """One generated 32x32 sprite plus metadata."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    rgba_32: np.ndarray
    guide_rgba: np.ndarray | None = None
    tags: dict[str, str] = Field(default_factory=dict)
    blockout_parts: list[BlockoutPart] | None = None
    recipe_id: str
    seed: int

    @field_validator("rgba_32")
    @classmethod
    def validate_rgba_array(cls, value: Any) -> np.ndarray:
        arr = np.asarray(value)
        if arr.shape != (32, 32, 4):
            raise ValueError(f"rgba_32 must be (32, 32, 4), got {arr.shape}")
        if arr.dtype != np.uint8:
            arr = arr.astype(np.uint8)
        return arr

    @field_validator("guide_rgba")
    @classmethod
    def validate_guide_array(cls, value: Any) -> np.ndarray | None:
        if value is None:
            return None
        arr = np.asarray(value)
        if arr.shape != (32, 32, 4):
            raise ValueError(f"guide_rgba must be (32, 32, 4), got {arr.shape}")
        return arr
