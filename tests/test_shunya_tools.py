"""Tests for multi-editor tool registry and trajectory RL verifier."""

from __future__ import annotations

from pathlib import Path

from shunya_rag.memory import ProjectMemory
from shunya_rag.schemas import AssetRef, BlockoutPart
from shunya_tools.registry import EDITORS, GLOBAL_TOOLS, ToolCall, build_default_registry
from shunya_tools.trajectory_gen import (
    TOOL_DEPENDENCIES,
    generate_trajectory,
    generate_trajectories,
    verify_trajectory,
)


def test_editor_scoped_tool_filtering() -> None:
    reg = build_default_registry(active_editor="image_canvas")
    for editor in EDITORS:
        tools = reg.get_tools_for_editor(editor)
        names = [t.name for t in tools]
        assert 6 <= len(tools) <= 10
        for g in GLOBAL_TOOLS:
            assert g in names
        # Locals must be scoped to this editor or wildcard.
        for spec in tools:
            if spec.name in GLOBAL_TOOLS:
                continue
            assert "*" in spec.editors or editor in spec.editors

    canvas = set(reg.list_tool_names("image_canvas"))
    game = set(reg.list_tool_names("game_maker"))
    assert "compose_blockout" in canvas
    assert "spawn_game_node" in game
    assert "spawn_game_node" not in canvas
    assert "compose_blockout" not in game


def test_core_tools_return_asset_ref(tmp_path: Path) -> None:
    reg = build_default_registry(memory=ProjectMemory(tmp_path / "mem"))
    block = reg.call(
        "compose_blockout",
        {
            "parts": [
                BlockoutPart(query="knight", color="#C0C0C0", slot="body").model_dump(),
            ],
            "prompt": "knight",
            "seed": 1,
        },
    )
    assert block.ok
    assert isinstance(block.asset_ref, AssetRef)
    assert block.asset_ref.kind == "blockout"

    sprite = reg.call("generate_sprite", {"prompt": "knight sprite", "seed": 1})
    assert sprite.ok
    assert sprite.asset_ref is not None
    assert sprite.asset_ref.kind == "sprite"


def test_open_world_four_step_workflow(tmp_path: Path) -> None:
    reg = build_default_registry(
        memory=ProjectMemory(tmp_path / "mem"),
        active_editor="image_canvas",
    )
    parts = [
        BlockoutPart(query="girl in pink nightdress", color="#FF69B4", slot="body", scale=0.9),
        BlockoutPart(query="brown teddy bear", color="#8B5A2B", slot="hand_right", scale=0.5),
    ]
    r1 = reg.call(
        "compose_blockout",
        {"parts": [p.model_dump() for p in parts], "prompt": "nightdress girl", "seed": 0},
    )
    assert r1.ok and r1.asset_ref is not None

    r2 = reg.call("generate_sprite", {"prompt": "girl sprite", "seed": 0})
    assert r2.ok and r2.asset_ref is not None
    assert r2.asset_ref.kind == "sprite"

    r3 = reg.call("switch_editor", {"editor": "game_maker"})
    assert r3.ok
    assert reg.state.active_editor == "game_maker"

    r4 = reg.call("spawn_game_node", {"node_type": "actor", "name": "hero"})
    assert r4.ok and r4.asset_ref is not None
    assert r4.asset_ref.kind == "scene"
    assert reg.state.scene_nodes


def test_trajectory_verifier_valid_vs_out_of_order(tmp_path: Path) -> None:
    mem = ProjectMemory(tmp_path / "mem")

    valid = [
        ToolCall(
            tool="compose_blockout",
            arguments={
                "parts": [BlockoutPart(query="hero", color="#3C6EC4", slot="body").model_dump()],
                "prompt": "hero",
                "seed": 0,
            },
        ),
        ToolCall(tool="generate_sprite", arguments={"prompt": "hero", "seed": 0}),
        ToolCall(tool="switch_editor", arguments={"editor": "game_maker"}),
        ToolCall(tool="spawn_game_node", arguments={"node_type": "actor"}),
    ]
    good = verify_trajectory(
        valid,
        registry_factory=lambda: build_default_registry(memory=ProjectMemory(tmp_path / "mem_a")),
        expected_tools=[c.tool for c in valid],
    )
    assert good.ok
    assert good.parts["dependency_order"] == 1.0
    assert good.parts["schema_runtime"] == 1.0
    assert good.total_reward >= 0.7

    # Out-of-order: spawn before generate_sprite / without game_maker switch.
    bad = [
        ToolCall(tool="spawn_game_node", arguments={"node_type": "actor"}),
        ToolCall(tool="generate_sprite", arguments={"prompt": "x", "seed": 1}),
        ToolCall(tool="compose_blockout", arguments={"prompt": "late", "seed": 1}),
    ]
    poor = verify_trajectory(
        bad,
        registry_factory=lambda: build_default_registry(memory=ProjectMemory(tmp_path / "mem_b")),
        expected_tools=["compose_blockout", "generate_sprite", "spawn_game_node"],
    )
    assert poor.parts["dependency_order"] < 1.0
    assert poor.parts["tool_name_accuracy"] < 1.0
    assert poor.total_reward < good.total_reward
    assert not poor.ok


def test_dependency_graph_edges() -> None:
    assert TOOL_DEPENDENCIES["compose_blockout"] == ("generate_sprite",)
    assert "spawn_game_node" in TOOL_DEPENDENCIES["generate_sprite"]
    assert "compose_poster" in TOOL_DEPENDENCIES["generate_sprite"]
    assert TOOL_DEPENDENCIES["query_memory"] == ("swap_entity_item",)
    assert TOOL_DEPENDENCIES["swap_entity_item"] == ("generate_sprite",)


def test_generate_trajectory_and_batch(tmp_path: Path) -> None:
    traj = generate_trajectory(seed=11, memory_root=tmp_path / "t11")
    assert 2 <= len(traj.steps) <= 5
    assert traj.verified
    assert traj.score >= 0.7
    assert traj.steps[0].state_before
    assert traj.steps[0].state_after

    out = tmp_path / "traj.jsonl"
    batch = generate_trajectories(5, seed=100, out_jsonl=out, require_verified=True)
    assert len(batch) == 5
    assert out.exists()
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 5
