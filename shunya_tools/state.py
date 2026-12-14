"""Compact Studio State Snapshots between tool calls."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from shunya_rag.schemas import AssetRef, BlockoutPart

EditorName = Literal[
    "pixel_illustrator",
    "image_canvas",
    "game_maker",
    "animation",
    "studio_3d",
    "audio",
    "video",
]


class StudioState(BaseModel):
    """Minimal cross-editor state carried through a tool trajectory."""

    active_editor: EditorName = "image_canvas"
    selected_asset_id: str | None = None
    last_asset: AssetRef | None = None
    entity_id: str | None = None
    blockout_parts: list[BlockoutPart] = Field(default_factory=list)
    undo_stack: list[str] = Field(default_factory=list)
    scene_nodes: list[str] = Field(default_factory=list)
    tags: dict[str, str] = Field(default_factory=dict)
    step: int = 0

    def snapshot(self) -> dict[str, Any]:
        """Compact JSON-serializable snapshot for RL logs."""
        return {
            "active_editor": self.active_editor,
            "selected_asset_id": self.selected_asset_id,
            "entity_id": self.entity_id,
            "last_asset_id": self.last_asset.asset_id if self.last_asset else None,
            "last_asset_kind": self.last_asset.kind if self.last_asset else None,
            "n_parts": len(self.blockout_parts),
            "n_undo": len(self.undo_stack),
            "n_nodes": len(self.scene_nodes),
            "step": self.step,
            "tags": dict(self.tags),
        }
