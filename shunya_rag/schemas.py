"""Shared Pydantic v2 schemas for Shunya RAG / blockout tooling."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

AssetKind = Literal[
    "sprite",
    "tile",
    "tile_edge",
    "prop",
    "ornament",
    "fx",
    "blockout",
    "poster",
    "sheet",
    "scene",
]

BlockoutSlot = Literal[
    "center",
    "head",
    "body",
    "hand_left",
    "hand_right",
    "back",
    "ground",
    "top_left",
    "top_right",
]

_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


class AssetRef(BaseModel):
    """Unified handle returned by every Shunya editor tool."""

    asset_id: str
    kind: AssetKind
    editor: str
    palette_id: str | None = None
    uri: str
    tags: dict[str, str] = Field(default_factory=dict)


class BlockoutPart(BaseModel):
    """One composited element in a blockout layout."""

    query: str
    color: str
    slot: BlockoutSlot = "center"
    scale: float = Field(default=0.85, ge=0.15, le=1.0)
    offset_xy: tuple[int, int] = (0, 0)

    @field_validator("color")
    @classmethod
    def validate_hex_color(cls, value: str) -> str:
        if not _HEX_COLOR_RE.match(value):
            raise ValueError("color must be #RRGGBB")
        return value.upper()


class EntityRecord(BaseModel):
    """Reusable character / prop definition with palette and parts."""

    entity_id: str
    name: str
    palette: list[str]
    parts: list[BlockoutPart]
    asset_ref: AssetRef


class ExperienceRecord(BaseModel):
    """Logged layout attempt used for few-shot retrieval."""

    prompt: str
    parts: list[BlockoutPart]
    reward: float = Field(ge=0.0, le=1.0)
    tags: dict[str, str] = Field(default_factory=dict)
