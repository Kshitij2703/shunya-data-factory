"""Lightweight Pydantic v2 tool registry with editor-scoped filtering."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, PrivateAttr

from shunya_rag.memory import ProjectMemory
from shunya_rag.schemas import AssetRef, BlockoutPart, BlockoutSlot, EntityRecord
from shunya_tools.backends import stub_compose_blockout_rgba, stub_generate_sprite
from shunya_tools.state import EditorName, StudioState

EDITORS: tuple[EditorName, ...] = (
    "pixel_illustrator",
    "image_canvas",
    "game_maker",
    "animation",
    "studio_3d",
    "audio",
    "video",
)

GLOBAL_TOOLS: tuple[str, ...] = (
    "switch_editor",
    "query_memory",
    "inspect_asset",
    "undo_last_step",
)

ToolHandler = Callable[..., Any]


class ToolSpec(BaseModel):
    """One callable tool exposed to the multi-editor agent loop."""

    name: str
    description: str
    editors: list[EditorName | Literal["*"]] = Field(default_factory=lambda: ["*"])
    parameters: dict[str, Any] = Field(default_factory=dict)
    returns_asset_ref: bool = False
    handler_name: str = ""


class ToolCall(BaseModel):
    """A single tool invocation in a trajectory."""

    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    """Normalized tool execution result."""

    ok: bool
    tool: str
    asset_ref: AssetRef | None = None
    data: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    state_snapshot: dict[str, Any] = Field(default_factory=dict)


class ToolRegistry(BaseModel):
    """Editor-scoped registry of tools + live execution against StudioState."""

    model_config = {"arbitrary_types_allowed": True}

    tools: dict[str, ToolSpec] = Field(default_factory=dict)
    memory: ProjectMemory | None = None
    state: StudioState = Field(default_factory=StudioState)
    asset_store: dict[str, AssetRef] = Field(default_factory=dict)
    _handlers: dict[str, ToolHandler] = PrivateAttr(default_factory=dict)

    def register(self, spec: ToolSpec, handler: ToolHandler) -> None:
        self.tools[spec.name] = spec
        self._handlers[spec.name] = handler

    def get_tools_for_editor(self, editor: EditorName | str) -> list[ToolSpec]:
        """Return only the 6–10 tools available in ``editor`` (locals + globals)."""
        if editor not in EDITORS:
            raise KeyError(f"unknown editor: {editor}")
        selected: list[ToolSpec] = []
        for spec in self.tools.values():
            if "*" in spec.editors or editor in spec.editors:
                selected.append(spec)
        # Stable order: globals first (fixed set), then editor locals by name.
        global_set = set(GLOBAL_TOOLS)
        globals_list = sorted(
            (s for s in selected if s.name in global_set),
            key=lambda s: GLOBAL_TOOLS.index(s.name) if s.name in GLOBAL_TOOLS else s.name,
        )
        locals_list = sorted(
            (s for s in selected if s.name not in global_set),
            key=lambda s: s.name,
        )
        ordered = globals_list + locals_list
        # Enforce the 6–10 tool budget per editor surface.
        if len(ordered) < 6 or len(ordered) > 10:
            raise RuntimeError(
                f"editor {editor!r} exposes {len(ordered)} tools; expected 6–10"
            )
        return ordered

    def list_tool_names(self, editor: EditorName | str | None = None) -> list[str]:
        if editor is None:
            return sorted(self.tools.keys())
        return [t.name for t in self.get_tools_for_editor(editor)]

    def call(self, tool: str, arguments: Mapping[str, Any] | None = None) -> ToolResult:
        """Execute a tool against the live studio state / project memory."""
        args = dict(arguments or {})
        spec = self.tools.get(tool)
        if spec is None:
            return ToolResult(ok=False, tool=tool, error=f"unknown tool: {tool}")
        # Editor gating: global tools always ok; others must match active editor.
        if tool not in GLOBAL_TOOLS and "*" not in spec.editors:
            if self.state.active_editor not in spec.editors:
                return ToolResult(
                    ok=False,
                    tool=tool,
                    error=(
                        f"tool {tool!r} not available in editor "
                        f"{self.state.active_editor!r}"
                    ),
                    state_snapshot=self.state.snapshot(),
                )
        handler = self._handlers.get(tool)
        if handler is None:
            return ToolResult(ok=False, tool=tool, error=f"no handler for {tool}")
        try:
            result = handler(self, **args)
        except Exception as exc:  # noqa: BLE001 — surface as tool error for verifier
            return ToolResult(
                ok=False,
                tool=tool,
                error=str(exc),
                state_snapshot=self.state.snapshot(),
            )
        if not isinstance(result, ToolResult):
            raise TypeError(f"handler {tool} must return ToolResult")
        self.state.step += 1
        if result.asset_ref is not None:
            self.asset_store[result.asset_ref.asset_id] = result.asset_ref
            self.state.last_asset = result.asset_ref
            self.state.selected_asset_id = result.asset_ref.asset_id
            self.state.undo_stack.append(result.asset_ref.asset_id)
        result.state_snapshot = self.state.snapshot()
        result.tool = tool
        return result


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def _tool_compose_blockout(
    registry: ToolRegistry,
    parts: Sequence[dict[str, Any] | BlockoutPart] | None = None,
    prompt: str = "",
    seed: int = 0,
) -> ToolResult:
    parsed = [
        p if isinstance(p, BlockoutPart) else BlockoutPart.model_validate(p)
        for p in (parts or [])
    ]
    if not parsed:
        parsed = [
            BlockoutPart(query="hero body", color="#3C6EC4", slot="body", scale=0.9),
            BlockoutPart(query="held item", color="#C0C0C0", slot="hand_right", scale=0.45),
        ]
    rgba = stub_compose_blockout_rgba(parsed, seed=seed)
    asset_id = _new_id("blockout")
    uri = f"memory://{asset_id}"
    ref = AssetRef(
        asset_id=asset_id,
        kind="blockout",
        editor=registry.state.active_editor,
        uri=uri,
        tags={"prompt": prompt or "blockout", "seed": str(seed)},
    )
    registry.state.blockout_parts = list(parsed)
    # Persist a lightweight entity shell for later swap / memory queries.
    if registry.memory is not None:
        entity_id = registry.state.entity_id or _new_id("ent")
        registry.state.entity_id = entity_id
        registry.memory.save_entity(
            EntityRecord(
                entity_id=entity_id,
                name=prompt or "blockout entity",
                palette=[p.color for p in parsed],
                parts=parsed,
                asset_ref=ref,
            )
        )
    return ToolResult(
        ok=True,
        tool="compose_blockout",
        asset_ref=ref,
        data={"n_parts": len(parsed), "rgba_shape": list(rgba.shape)},
    )


def _tool_generate_sprite(
    registry: ToolRegistry,
    prompt: str = "hero sprite",
    seed: int = 0,
    onnx_path: str | None = None,
) -> ToolResult:
    parts = list(registry.state.blockout_parts)
    rgba = stub_generate_sprite(prompt, parts, seed=seed, onnx_path=onnx_path)
    asset_id = _new_id("sprite")
    ref = AssetRef(
        asset_id=asset_id,
        kind="sprite",
        editor=registry.state.active_editor,
        uri=f"memory://{asset_id}",
        palette_id="stub_v1",
        tags={"prompt": prompt, "seed": str(seed), "backend": "stub_or_onnx"},
    )
    return ToolResult(
        ok=True,
        tool="generate_sprite",
        asset_ref=ref,
        data={"rgba_shape": list(rgba.shape), "coverage": float((rgba[:, :, 3] == 255).mean())},
    )


def _tool_swap_entity_item(
    registry: ToolRegistry,
    entity_id: str | None = None,
    slot: BlockoutSlot = "hand_right",
    query: str = "sword",
    color: str = "#C0C0C0",
) -> ToolResult:
    if registry.memory is None:
        raise RuntimeError("ProjectMemory is required for swap_entity_item")
    eid = entity_id or registry.state.entity_id
    if not eid:
        raise ValueError("entity_id is required")
    entity = registry.memory.get_entity(eid)
    if entity is None:
        raise KeyError(f"unknown entity_id: {eid}")
    new_part = BlockoutPart(query=query, color=color, slot=slot, scale=0.5)
    updated = registry.memory.swap_entity_part(eid, slot, new_part)
    registry.state.entity_id = eid
    registry.state.blockout_parts = list(updated.parts)
    ref = updated.asset_ref.model_copy(
        update={
            "asset_id": _new_id("entity"),
            "tags": {**updated.asset_ref.tags, "swapped_slot": slot, "query": query},
            "editor": registry.state.active_editor,
        }
    )
    return ToolResult(
        ok=True,
        tool="swap_entity_item",
        asset_ref=ref,
        data={"entity_id": eid, "slot": slot, "query": query},
    )


def _tool_compose_poster(
    registry: ToolRegistry,
    title: str = "Shunya Poster",
    seed: int = 0,
) -> ToolResult:
    if registry.state.last_asset is None:
        raise RuntimeError("compose_poster requires a prior asset (generate_sprite)")
    asset_id = _new_id("poster")
    ref = AssetRef(
        asset_id=asset_id,
        kind="poster",
        editor=registry.state.active_editor,
        uri=f"memory://{asset_id}",
        tags={
            "title": title,
            "source_asset": registry.state.last_asset.asset_id,
            "seed": str(seed),
        },
    )
    return ToolResult(ok=True, tool="compose_poster", asset_ref=ref, data={"title": title})


def _tool_spawn_game_node(
    registry: ToolRegistry,
    node_type: str = "actor",
    name: str | None = None,
) -> ToolResult:
    if registry.state.active_editor != "game_maker":
        raise RuntimeError("spawn_game_node requires active_editor == 'game_maker'")
    if registry.state.last_asset is None or registry.state.last_asset.kind not in {
        "sprite",
        "blockout",
        "prop",
    }:
        raise RuntimeError("spawn_game_node requires a sprite/blockout asset selected")
    node_id = _new_id("node")
    registry.state.scene_nodes.append(node_id)
    asset_id = _new_id("scene")
    ref = AssetRef(
        asset_id=asset_id,
        kind="scene",
        editor="game_maker",
        uri=f"memory://{asset_id}",
        tags={
            "node_id": node_id,
            "node_type": node_type,
            "name": name or registry.state.last_asset.asset_id,
            "source_asset": registry.state.last_asset.asset_id,
        },
    )
    return ToolResult(
        ok=True,
        tool="spawn_game_node",
        asset_ref=ref,
        data={"node_id": node_id, "scene_nodes": list(registry.state.scene_nodes)},
    )


def _tool_switch_editor(registry: ToolRegistry, editor: EditorName) -> ToolResult:
    if editor not in EDITORS:
        raise ValueError(f"unknown editor: {editor}")
    registry.state.active_editor = editor
    return ToolResult(
        ok=True,
        tool="switch_editor",
        data={"active_editor": editor},
    )


def _tool_query_memory(
    registry: ToolRegistry,
    entity_id: str | None = None,
) -> ToolResult:
    if registry.memory is None:
        raise RuntimeError("ProjectMemory is required for query_memory")
    eid = entity_id or registry.state.entity_id
    if eid:
        entity = registry.memory.get_entity(eid)
        if entity is None:
            raise KeyError(f"unknown entity_id: {eid}")
        registry.state.entity_id = eid
        registry.state.blockout_parts = list(entity.parts)
        return ToolResult(
            ok=True,
            tool="query_memory",
            asset_ref=entity.asset_ref,
            data={
                "entity_id": eid,
                "name": entity.name,
                "n_parts": len(entity.parts),
            },
        )
    entities = list(registry.memory.list_entities())
    return ToolResult(
        ok=True,
        tool="query_memory",
        data={"n_entities": len(entities), "entity_ids": [e.entity_id for e in entities]},
    )


def _tool_inspect_asset(
    registry: ToolRegistry,
    asset_id: str | None = None,
) -> ToolResult:
    aid = asset_id or registry.state.selected_asset_id
    if not aid:
        raise ValueError("asset_id is required")
    ref = registry.asset_store.get(aid) or (
        registry.state.last_asset if registry.state.last_asset and registry.state.last_asset.asset_id == aid else None
    )
    if ref is None and registry.memory is not None and registry.state.entity_id:
        ent = registry.memory.get_entity(registry.state.entity_id)
        if ent and ent.asset_ref.asset_id == aid:
            ref = ent.asset_ref
    if ref is None:
        raise KeyError(f"unknown asset_id: {aid}")
    return ToolResult(
        ok=True,
        tool="inspect_asset",
        asset_ref=ref,
        data={"asset_id": ref.asset_id, "kind": ref.kind, "editor": ref.editor},
    )


def _tool_undo_last_step(registry: ToolRegistry) -> ToolResult:
    if not registry.state.undo_stack:
        raise RuntimeError("nothing to undo")
    popped = registry.state.undo_stack.pop()
    registry.asset_store.pop(popped, None)
    if registry.state.selected_asset_id == popped:
        registry.state.selected_asset_id = registry.state.undo_stack[-1] if registry.state.undo_stack else None
        registry.state.last_asset = (
            registry.asset_store.get(registry.state.selected_asset_id)
            if registry.state.selected_asset_id
            else None
        )
    return ToolResult(ok=True, tool="undo_last_step", data={"undone_asset_id": popped})


# Editor-local cosmetic tools (keep each editor in the 6–10 band with globals).
def _tool_draw_pixel(registry: ToolRegistry, x: int = 16, y: int = 16, color: str = "#FFFFFF") -> ToolResult:
    asset_id = _new_id("px")
    ref = AssetRef(
        asset_id=asset_id,
        kind="sprite",
        editor="pixel_illustrator",
        uri=f"memory://{asset_id}",
        tags={"x": str(x), "y": str(y), "color": color},
    )
    return ToolResult(ok=True, tool="draw_pixel", asset_ref=ref, data={"x": x, "y": y})


def _tool_flood_fill(registry: ToolRegistry, color: str = "#3C6EC4") -> ToolResult:
    asset_id = _new_id("fill")
    ref = AssetRef(
        asset_id=asset_id,
        kind="sprite",
        editor="pixel_illustrator",
        uri=f"memory://{asset_id}",
        tags={"color": color},
    )
    return ToolResult(ok=True, tool="flood_fill", asset_ref=ref, data={"color": color})


def _tool_place_tile(registry: ToolRegistry, tile_id: str = "grass") -> ToolResult:
    asset_id = _new_id("tile")
    ref = AssetRef(
        asset_id=asset_id,
        kind="tile",
        editor="game_maker",
        uri=f"memory://{asset_id}",
        tags={"tile_id": tile_id},
    )
    return ToolResult(ok=True, tool="place_tile", asset_ref=ref, data={"tile_id": tile_id})


def _tool_add_keyframe(registry: ToolRegistry, frame: int = 0) -> ToolResult:
    asset_id = _new_id("frame")
    ref = AssetRef(
        asset_id=asset_id,
        kind="sheet",
        editor="animation",
        uri=f"memory://{asset_id}",
        tags={"frame": str(frame)},
    )
    return ToolResult(ok=True, tool="add_keyframe", asset_ref=ref, data={"frame": frame})


def _tool_set_orbit(registry: ToolRegistry, yaw: float = 0.0, pitch: float = 0.0) -> ToolResult:
    asset_id = _new_id("cam")
    ref = AssetRef(
        asset_id=asset_id,
        kind="scene",
        editor="studio_3d",
        uri=f"memory://{asset_id}",
        tags={"yaw": str(yaw), "pitch": str(pitch)},
    )
    return ToolResult(ok=True, tool="set_orbit", asset_ref=ref, data={"yaw": yaw, "pitch": pitch})


def _tool_sculpt_block(registry: ToolRegistry, size: int = 8) -> ToolResult:
    asset_id = _new_id("sculpt")
    ref = AssetRef(
        asset_id=asset_id,
        kind="blockout",
        editor="studio_3d",
        uri=f"memory://{asset_id}",
        tags={"size": str(size)},
    )
    return ToolResult(ok=True, tool="sculpt_block", asset_ref=ref, data={"size": size})


def _tool_mix_clip(registry: ToolRegistry, clip_id: str = "bgm") -> ToolResult:
    asset_id = _new_id("audio")
    ref = AssetRef(
        asset_id=asset_id,
        kind="sheet",
        editor="audio",
        uri=f"memory://{asset_id}",
        tags={"clip_id": clip_id},
    )
    return ToolResult(ok=True, tool="mix_clip", asset_ref=ref, data={"clip_id": clip_id})


def _tool_set_bpm(registry: ToolRegistry, bpm: int = 120) -> ToolResult:
    asset_id = _new_id("bpm")
    ref = AssetRef(
        asset_id=asset_id,
        kind="sheet",
        editor="audio",
        uri=f"memory://{asset_id}",
        tags={"bpm": str(bpm)},
    )
    return ToolResult(ok=True, tool="set_bpm", asset_ref=ref, data={"bpm": bpm})


def _tool_add_clip(registry: ToolRegistry, clip_id: str = "shot") -> ToolResult:
    asset_id = _new_id("video")
    ref = AssetRef(
        asset_id=asset_id,
        kind="sheet",
        editor="video",
        uri=f"memory://{asset_id}",
        tags={"clip_id": clip_id},
    )
    return ToolResult(ok=True, tool="add_clip", asset_ref=ref, data={"clip_id": clip_id})


def _tool_export_sheet(registry: ToolRegistry, scale: int = 4) -> ToolResult:
    asset_id = _new_id("sheet")
    ref = AssetRef(
        asset_id=asset_id,
        kind="sheet",
        editor=registry.state.active_editor,
        uri=f"memory://{asset_id}",
        tags={"scale": str(scale)},
    )
    return ToolResult(ok=True, tool="export_sheet", asset_ref=ref, data={"scale": scale})


def build_default_registry(
    memory: ProjectMemory | None = None,
    *,
    active_editor: EditorName = "image_canvas",
    root: str | Path | None = None,
) -> ToolRegistry:
    """Construct the default multi-editor tool surface."""
    mem = memory
    if mem is None and root is not None:
        mem = ProjectMemory(root)
    registry = ToolRegistry(memory=mem, state=StudioState(active_editor=active_editor))

    specs_and_handlers: list[tuple[ToolSpec, ToolHandler]] = [
        (
            ToolSpec(
                name="switch_editor",
                description="Switch the active Shunya editor surface.",
                editors=["*"],
                parameters={"editor": {"type": "string", "enum": list(EDITORS)}},
                handler_name="switch_editor",
            ),
            _tool_switch_editor,
        ),
        (
            ToolSpec(
                name="query_memory",
                description="Read entities / parts from ProjectMemory.",
                editors=["*"],
                parameters={"entity_id": {"type": "string", "optional": True}},
                returns_asset_ref=True,
                handler_name="query_memory",
            ),
            _tool_query_memory,
        ),
        (
            ToolSpec(
                name="inspect_asset",
                description="Inspect an AssetRef by id.",
                editors=["*"],
                parameters={"asset_id": {"type": "string", "optional": True}},
                returns_asset_ref=True,
                handler_name="inspect_asset",
            ),
            _tool_inspect_asset,
        ),
        (
            ToolSpec(
                name="undo_last_step",
                description="Undo the last asset-producing tool call.",
                editors=["*"],
                parameters={},
                handler_name="undo_last_step",
            ),
            _tool_undo_last_step,
        ),
        (
            ToolSpec(
                name="compose_blockout",
                description="Compose a 32x32 blockout from BlockoutPart slots.",
                editors=["image_canvas", "pixel_illustrator"],
                parameters={"parts": {"type": "array"}, "prompt": {"type": "string"}, "seed": {"type": "integer"}},
                returns_asset_ref=True,
                handler_name="compose_blockout",
            ),
            _tool_compose_blockout,
        ),
        (
            ToolSpec(
                name="generate_sprite",
                description="Generate a sprite from the active blockout (stub/ONNX).",
                editors=["image_canvas", "pixel_illustrator", "animation"],
                parameters={"prompt": {"type": "string"}, "seed": {"type": "integer"}, "onnx_path": {"type": "string"}},
                returns_asset_ref=True,
                handler_name="generate_sprite",
            ),
            _tool_generate_sprite,
        ),
        (
            ToolSpec(
                name="swap_entity_item",
                description="Swap a ProjectMemory entity part (item/hand slot).",
                editors=["image_canvas", "pixel_illustrator", "game_maker"],
                parameters={
                    "entity_id": {"type": "string"},
                    "slot": {"type": "string"},
                    "query": {"type": "string"},
                    "color": {"type": "string"},
                },
                returns_asset_ref=True,
                handler_name="swap_entity_item",
            ),
            _tool_swap_entity_item,
        ),
        (
            ToolSpec(
                name="compose_poster",
                description="Compose a poster from the current sprite asset.",
                editors=["image_canvas", "video"],
                parameters={"title": {"type": "string"}, "seed": {"type": "integer"}},
                returns_asset_ref=True,
                handler_name="compose_poster",
            ),
            _tool_compose_poster,
        ),
        (
            ToolSpec(
                name="spawn_game_node",
                description="Spawn a game node from the selected sprite in Game Maker.",
                editors=["game_maker"],
                parameters={"node_type": {"type": "string"}, "name": {"type": "string"}},
                returns_asset_ref=True,
                handler_name="spawn_game_node",
            ),
            _tool_spawn_game_node,
        ),
        (
            ToolSpec(
                name="draw_pixel",
                description="Paint a single pixel.",
                editors=["pixel_illustrator"],
                parameters={"x": {"type": "integer"}, "y": {"type": "integer"}, "color": {"type": "string"}},
                returns_asset_ref=True,
                handler_name="draw_pixel",
            ),
            _tool_draw_pixel,
        ),
        (
            ToolSpec(
                name="flood_fill",
                description="Flood-fill the active sprite.",
                editors=["pixel_illustrator"],
                parameters={"color": {"type": "string"}},
                returns_asset_ref=True,
                handler_name="flood_fill",
            ),
            _tool_flood_fill,
        ),
        (
            ToolSpec(
                name="export_sheet",
                description="Export a contact/sprite sheet.",
                editors=["image_canvas", "pixel_illustrator", "animation"],
                parameters={"scale": {"type": "integer"}},
                returns_asset_ref=True,
                handler_name="export_sheet",
            ),
            _tool_export_sheet,
        ),
        (
            ToolSpec(
                name="place_tile",
                description="Place a tile in the game scene.",
                editors=["game_maker"],
                parameters={"tile_id": {"type": "string"}},
                returns_asset_ref=True,
                handler_name="place_tile",
            ),
            _tool_place_tile,
        ),
        (
            ToolSpec(
                name="add_keyframe",
                description="Add an animation keyframe.",
                editors=["animation"],
                parameters={"frame": {"type": "integer"}},
                returns_asset_ref=True,
                handler_name="add_keyframe",
            ),
            _tool_add_keyframe,
        ),
        (
            ToolSpec(
                name="set_orbit",
                description="Set the 3D studio camera orbit.",
                editors=["studio_3d"],
                parameters={"yaw": {"type": "number"}, "pitch": {"type": "number"}},
                returns_asset_ref=True,
                handler_name="set_orbit",
            ),
            _tool_set_orbit,
        ),
        (
            ToolSpec(
                name="sculpt_block",
                description="Sculpt a blockout volume in 3D Studio.",
                editors=["studio_3d"],
                parameters={"size": {"type": "integer"}},
                returns_asset_ref=True,
                handler_name="sculpt_block",
            ),
            _tool_sculpt_block,
        ),
        (
            ToolSpec(
                name="mix_clip",
                description="Mix an audio clip into the timeline.",
                editors=["audio"],
                parameters={"clip_id": {"type": "string"}},
                returns_asset_ref=True,
                handler_name="mix_clip",
            ),
            _tool_mix_clip,
        ),
        (
            ToolSpec(
                name="set_bpm",
                description="Set the audio timeline BPM.",
                editors=["audio"],
                parameters={"bpm": {"type": "integer"}},
                returns_asset_ref=True,
                handler_name="set_bpm",
            ),
            _tool_set_bpm,
        ),
        (
            ToolSpec(
                name="add_clip",
                description="Add a video clip to the timeline.",
                editors=["video"],
                parameters={"clip_id": {"type": "string"}},
                returns_asset_ref=True,
                handler_name="add_clip",
            ),
            _tool_add_clip,
        ),
    ]

    for spec, handler in specs_and_handlers:
        registry.register(spec, handler)
    return registry
