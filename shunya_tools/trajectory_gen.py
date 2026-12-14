"""Directed tool trajectories + 5-part deterministic verifier for tool-RL."""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from shunya_rag.memory import ProjectMemory
from shunya_rag.schemas import BlockoutPart
from shunya_tools.registry import (
    GLOBAL_TOOLS,
    ToolCall,
    ToolRegistry,
    ToolResult,
    build_default_registry,
)
from shunya_tools.state import EditorName, StudioState

# Directed dependency edges: prerequisite -> dependents.
TOOL_DEPENDENCIES: dict[str, tuple[str, ...]] = {
    "compose_blockout": ("generate_sprite",),
    "generate_sprite": ("spawn_game_node", "compose_poster"),
    "query_memory": ("swap_entity_item",),
    "swap_entity_item": ("generate_sprite",),
}

# Reverse map: tool -> required prior tools (any one branch may apply).
_REQUIRED_PRIORS: dict[str, tuple[str, ...]] = {}
for prior, dependents in TOOL_DEPENDENCIES.items():
    for dep in dependents:
        _REQUIRED_PRIORS.setdefault(dep, ())
        if prior not in _REQUIRED_PRIORS[dep]:
            _REQUIRED_PRIORS[dep] = _REQUIRED_PRIORS[dep] + (prior,)


class TrajectoryStep(BaseModel):
    call: ToolCall
    result: ToolResult | None = None
    state_before: dict[str, Any] = Field(default_factory=dict)
    state_after: dict[str, Any] = Field(default_factory=dict)


class Trajectory(BaseModel):
    trajectory_id: str
    seed: int
    steps: list[TrajectoryStep]
    verified: bool = False
    score: float = 0.0
    score_breakdown: dict[str, float] = Field(default_factory=dict)


class VerifyReport(BaseModel):
    ok: bool
    total_reward: float
    parts: dict[str, float]
    details: dict[str, Any] = Field(default_factory=dict)


def _deps_satisfied(tool: str, prior_tools: Sequence[str]) -> bool:
    req = _REQUIRED_PRIORS.get(tool)
    if not req:
        return True
    return any(r in prior_tools for r in req)


def _canonical_chains() -> list[list[ToolCall]]:
    """Seed templates for valid 2–5 step multi-editor workflows."""
    parts = [
        BlockoutPart(query="girl in pink nightdress", color="#FF69B4", slot="body", scale=0.9),
        BlockoutPart(query="brown teddy bear", color="#8B5A2B", slot="hand_right", scale=0.5),
    ]
    parts_dump = [p.model_dump(mode="json") for p in parts]
    return [
        [
            ToolCall(tool="compose_blockout", arguments={"parts": parts_dump, "prompt": "nightdress girl", "seed": 0}),
            ToolCall(tool="generate_sprite", arguments={"prompt": "girl sprite", "seed": 0}),
            ToolCall(tool="switch_editor", arguments={"editor": "game_maker"}),
            ToolCall(tool="spawn_game_node", arguments={"node_type": "actor", "name": "hero"}),
        ],
        [
            ToolCall(tool="compose_blockout", arguments={"parts": parts_dump, "prompt": "poster hero", "seed": 1}),
            ToolCall(tool="generate_sprite", arguments={"prompt": "poster sprite", "seed": 1}),
            ToolCall(tool="compose_poster", arguments={"title": "Shunya Night", "seed": 1}),
        ],
        [
            ToolCall(tool="compose_blockout", arguments={"parts": parts_dump, "prompt": "memory hero", "seed": 2}),
            ToolCall(tool="query_memory", arguments={}),
            ToolCall(tool="swap_entity_item", arguments={"slot": "hand_right", "query": "lantern", "color": "#D47828"}),
            ToolCall(tool="generate_sprite", arguments={"prompt": "lantern hero", "seed": 2}),
            ToolCall(tool="compose_poster", arguments={"title": "Lantern Walk", "seed": 2}),
        ],
        [
            ToolCall(tool="compose_blockout", arguments={"parts": parts_dump[:1], "prompt": "solo", "seed": 3}),
            ToolCall(tool="generate_sprite", arguments={"prompt": "solo sprite", "seed": 3}),
        ],
        [
            ToolCall(tool="compose_blockout", arguments={"parts": parts_dump, "prompt": "scene", "seed": 4}),
            ToolCall(tool="generate_sprite", arguments={"prompt": "scene sprite", "seed": 4}),
            ToolCall(tool="switch_editor", arguments={"editor": "game_maker"}),
            ToolCall(tool="place_tile", arguments={"tile_id": "forest_grass"}),
            ToolCall(tool="spawn_game_node", arguments={"node_type": "actor"}),
        ],
    ]


def generate_trajectory(
    seed: int = 0,
    *,
    n_steps: int | None = None,
    memory_root: str | Path | None = None,
    registry: ToolRegistry | None = None,
) -> Trajectory:
    """Generate one 2–5 step trajectory with studio snapshots between calls."""
    rng = random.Random(seed)
    templates = _canonical_chains()
    base = [ToolCall.model_validate(c.model_dump()) for c in templates[seed % len(templates)]]

    # Optional trim/extend within 2..5.
    target = n_steps if n_steps is not None else len(base)
    target = max(2, min(5, target))
    if len(base) > target:
        # Prefer keeping a dependency-valid prefix ending on an AssetRef tool when possible.
        base = base[:target]
    elif len(base) < target:
        # Pad with inspect/export that does not break deps.
        while len(base) < target:
            if base[-1].tool in {"generate_sprite", "compose_poster", "spawn_game_node"}:
                base.append(ToolCall(tool="inspect_asset", arguments={}))
            else:
                break

    mem_root = Path(memory_root) if memory_root else Path(f".cache/traj_mem_{seed}")
    reg = registry or build_default_registry(
        memory=ProjectMemory(mem_root),
        active_editor="image_canvas",
    )
    # Perturb prompt/seed args deterministically.
    for i, call in enumerate(base):
        args = dict(call.arguments)
        if "seed" in args:
            args["seed"] = seed + i
        if call.tool == "compose_blockout":
            args["prompt"] = f"{args.get('prompt', 'hero')}_{seed}"
        if call.tool == "generate_sprite":
            args["prompt"] = f"{args.get('prompt', 'sprite')}_{seed}"
        if call.tool == "compose_poster" and rng.random() < 0.5:
            args["title"] = f"{args.get('title', 'Poster')} #{seed}"
        base[i] = ToolCall(tool=call.tool, arguments=args)

    steps: list[TrajectoryStep] = []
    for call in base:
        before = reg.state.snapshot()
        result = reg.call(call.tool, call.arguments)
        after = reg.state.snapshot()
        steps.append(
            TrajectoryStep(
                call=call,
                result=result,
                state_before=before,
                state_after=after,
            )
        )

    traj = Trajectory(
        trajectory_id=f"traj_{seed:05d}",
        seed=seed,
        steps=steps,
    )
    report = verify_trajectory(traj, registry_factory=lambda: build_default_registry(
        memory=ProjectMemory(mem_root),
        active_editor="image_canvas",
    ))
    traj.verified = report.ok
    traj.score = report.total_reward
    traj.score_breakdown = report.parts
    return traj


def verify_trajectory(
    trajectory: Trajectory | Sequence[ToolCall] | Sequence[dict[str, Any]],
    *,
    registry_factory: Any | None = None,
    expected_tools: Sequence[str] | None = None,
    call_budget: int = 5,
    memory: ProjectMemory | None = None,
    initial_editor: EditorName = "image_canvas",
) -> VerifyReport:
    """5-part deterministic trajectory verifier.

    1. Per-call schema & runtime execution validity
    2. Dependency-order satisfaction
    3. Call-budget efficiency penalty
    4. Exact tool-name accuracy (vs optional expected chain)
    5. Argument matching against live ProjectMemory entity IDs / active editor state
    """
    # Normalize input into ToolCalls.
    if isinstance(trajectory, Trajectory):
        calls = [step.call for step in trajectory.steps]
        # Prefer replaying recorded calls for a fresh score.
    elif trajectory and isinstance(trajectory[0], ToolCall):
        calls = list(trajectory)  # type: ignore[arg-type]
    else:
        calls = [ToolCall.model_validate(c) for c in trajectory]  # type: ignore[arg-type]

    details: dict[str, Any] = {"n_calls": len(calls), "errors": []}

    if registry_factory is not None:
        reg: ToolRegistry = registry_factory()
    else:
        reg = build_default_registry(
            memory=memory or ProjectMemory(Path(".cache/verify_mem")),
            active_editor=initial_editor,
        )

    # --- Part 1: schema & runtime validity ---
    exec_scores: list[float] = []
    results: list[ToolResult] = []
    for call in calls:
        if call.tool not in reg.tools:
            exec_scores.append(0.0)
            details["errors"].append(f"unknown tool {call.tool}")
            results.append(ToolResult(ok=False, tool=call.tool, error="unknown tool"))
            continue
        # Lightweight schema: arguments must be a dict; required-ish keys soft-checked.
        if not isinstance(call.arguments, dict):
            exec_scores.append(0.0)
            details["errors"].append(f"{call.tool}: arguments not a dict")
            results.append(ToolResult(ok=False, tool=call.tool, error="bad args"))
            continue
        result = reg.call(call.tool, call.arguments)
        results.append(result)
        exec_scores.append(1.0 if result.ok else 0.0)
        if not result.ok:
            details["errors"].append(f"{call.tool}: {result.error}")
    part1 = float(sum(exec_scores) / max(1, len(exec_scores)))

    # --- Part 2: dependency order ---
    prior: list[str] = []
    dep_flags: list[float] = []
    for call in calls:
        if call.tool in GLOBAL_TOOLS or call.tool not in _REQUIRED_PRIORS:
            dep_flags.append(1.0)
        else:
            dep_flags.append(1.0 if _deps_satisfied(call.tool, prior) else 0.0)
        prior.append(call.tool)
    part2 = float(sum(dep_flags) / max(1, len(dep_flags)))

    # --- Part 3: call-budget efficiency ---
    n = len(calls)
    if n <= 0:
        part3 = 0.0
    elif n <= call_budget:
        # Reward shorter valid chains slightly (2 best among valid), mild penalty as n→budget.
        part3 = 1.0 - 0.08 * max(0, n - 2)
    else:
        part3 = max(0.0, 1.0 - 0.25 * (n - call_budget))
    part3 = float(max(0.0, min(1.0, part3)))

    # --- Part 4: exact tool-name accuracy ---
    if expected_tools is None:
        # Self-consistency: recorded names must match executed tools 1:1.
        part4 = 1.0 if all(r.tool == c.tool for r, c in zip(results, calls, strict=False)) else 0.0
    else:
        if len(expected_tools) != len(calls):
            part4 = 0.0
        else:
            matches = sum(1 for e, c in zip(expected_tools, calls, strict=True) if e == c.tool)
            part4 = float(matches / len(expected_tools))

    # --- Part 5: argument matching vs live memory / editor state ---
    arg_flags: list[float] = []
    for call, result in zip(calls, results, strict=False):
        score = 1.0
        args = call.arguments
        if call.tool == "switch_editor":
            editor = args.get("editor")
            if editor != result.data.get("active_editor") and result.ok:
                score = 0.0
            if editor not in {"pixel_illustrator", "image_canvas", "game_maker", "animation", "studio_3d", "audio", "video"}:
                score = 0.0
        if call.tool == "spawn_game_node":
            # Must have been in game_maker after switch; runtime result encodes this.
            if not result.ok:
                score = 0.0
        if call.tool in {"swap_entity_item", "query_memory"} and "entity_id" in args and args["entity_id"]:
            eid = args["entity_id"]
            if reg.memory is not None and reg.memory.get_entity(str(eid)) is None and not result.ok:
                score = 0.0
            elif result.ok and result.data.get("entity_id") not in {eid, reg.state.entity_id, None}:
                # Allow state entity when arg omitted; when provided must match.
                if result.data.get("entity_id") != eid:
                    score = 0.5
        if call.tool == "swap_entity_item" and result.ok:
            # Entity must exist in memory after swap.
            eid = result.data.get("entity_id") or reg.state.entity_id
            if not eid or reg.memory is None or reg.memory.get_entity(str(eid)) is None:
                score = 0.0
        arg_flags.append(score)
    part5 = float(sum(arg_flags) / max(1, len(arg_flags)))

    parts = {
        "schema_runtime": part1,
        "dependency_order": part2,
        "call_budget": part3,
        "tool_name_accuracy": part4,
        "argument_memory": part5,
    }
    total = (
        0.30 * part1
        + 0.25 * part2
        + 0.15 * part3
        + 0.15 * part4
        + 0.15 * part5
    )
    total = float(max(0.0, min(1.0, total)))
    ok = total >= 0.7 and part1 == 1.0 and part2 == 1.0
    details["final_editor"] = reg.state.active_editor
    details["entity_id"] = reg.state.entity_id
    details["selected_asset_id"] = reg.state.selected_asset_id
    return VerifyReport(ok=ok, total_reward=total, parts=parts, details=details)


def generate_trajectories(
    count: int,
    seed: int = 0,
    out_jsonl: str | Path | None = None,
    *,
    require_verified: bool = True,
) -> list[Trajectory]:
    """Generate ``count`` trajectories; optionally write JSONL under data/."""
    out: list[Trajectory] = []
    i = 0
    attempts = 0
    max_attempts = count * 20
    while len(out) < count and attempts < max_attempts:
        attempts += 1
        traj = generate_trajectory(seed=seed + i)
        i += 1
        if require_verified and not traj.verified:
            continue
        out.append(traj)

    if len(out) < count:
        raise RuntimeError(f"only produced {len(out)}/{count} verified trajectories")

    if out_jsonl is not None:
        path = Path(out_jsonl)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for traj in out:
                fh.write(traj.model_dump_json() + "\n")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Shunya tool-RL trajectories")
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="data/rl_trajectories.jsonl")
    args = parser.parse_args(argv)
    trajs = generate_trajectories(args.count, seed=args.seed, out_jsonl=args.out)
    verified = sum(1 for t in trajs if t.verified)
    print(
        json.dumps(
            {
                "count": len(trajs),
                "verified": verified,
                "out": args.out,
                "mean_score": sum(t.score for t in trajs) / len(trajs),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
