"""Six prop / ornament / fx recipes with hand-crafted 16-bit templates."""

from __future__ import annotations

import numpy as np

from shunya_factory._draw import (
    COLOR_NAME_TO_HEX,
    blank_rgba,
    ensure_min_opaque_colors,
    finalize,
    make_ramp,
    merge_palettes,
    put,
    stamp_ramp_grid,
)
from shunya_factory.schema import RecipeOutput
from shunya_rag.schemas import BlockoutPart

WOOD = make_ramp("#6A4A2A")
STONE = make_ramp("#B0B8C0")
MOSS = make_ramp("#3CA05A")
IRON = make_ramp("#808080")
GOLD = make_ramp("#D4A017")


def _finalize(canvas: np.ndarray, *ramps) -> np.ndarray:
    palette = merge_palettes(*(r.as_palette() for r in ramps), ["#F0F0F0", "#1A1A1A"])
    rgba = finalize(canvas, palette_hex=palette, min_coverage=0.20)
    return ensure_min_opaque_colors(rgba, palette, minimum=4)


def make_pine_tree(
    seed: int = 0,
    color: str = "green",
    view: str = "side",
    biome: str = "forest",
    **_: object,
) -> RecipeOutput:
    leaf = make_ramp(COLOR_NAME_TO_HEX.get(color, COLOR_NAME_TO_HEX["green"]))
    canvas = blank_rgba()
    if view == "topdown":
        rows = [
            "....0000000000....",
            "...033333333300...",
            "..03222222222300..",
            ".032233333332230..",
            ".032222WWWW22230..",
            ".032233333332230..",
            "..03222222222300..",
            "...033333333300...",
            "....0000000000....",
        ]
        stamp_ramp_grid(canvas, rows, ox=7, oy=11, ramp=leaf, extras={"W": WOOD.base})
    else:
        rows = [
            "........00........",
            ".......0330.......",
            "......032230......",
            ".....0323h230.....",
            "....0032222300....",
            "...03222222230....",
            "..0032333332300...",
            "...03222222230....",
            "..032233h332230...",
            ".003222222222300..",
            "..0322333332230...",
            ".032222222222230..",
            "..0032333332300...",
            "...03222222230....",
            "....0032WW2300....",
            "......0WWWW0......",
            "......0WWWW0......",
            "......0WWWW0......",
            "......00WW00......",
            ".......0000.......",
        ]
        stamp_ramp_grid(
            canvas, rows, ox=6, oy=2, ramp=leaf, extras={"W": WOOD.base, "h": leaf.highlight}
        )
    rgba = _finalize(canvas, leaf, WOOD, MOSS)
    return RecipeOutput(
        rgba_32=rgba,
        tags={
            "type": "prop",
            "view": view,
            "biome": biome,
            "facing": "front",
            "pose": "idle",
            "class": "civilian",
            "color": color,
            "item": "none",
        },
        blockout_parts=[BlockoutPart(query="pine tree", color="#3CA05A", slot="center", scale=0.95)],
        recipe_id="prop.pine_tree",
        seed=seed,
    )


def make_dungeon_torch(
    seed: int = 0,
    color: str = "orange",
    view: str = "side",
    biome: str = "dungeon",
    **_: object,
) -> RecipeOutput:
    flame = make_ramp(COLOR_NAME_TO_HEX.get(color, COLOR_NAME_TO_HEX["orange"]))
    core = make_ramp("#D4A017")
    canvas = blank_rgba()
    if view == "topdown":
        rows = [
            "...00000000...",
            "..0333333300..",
            ".0322cccc2230.",
            ".032222222230.",
            "..0333333300..",
            "...00000000...",
            "....0IIII0....",
            "....000000....",
        ]
        stamp_ramp_grid(
            canvas, rows, ox=9, oy=10, ramp=flame, extras={"c": (255, 250, 200), "I": IRON.base}
        )
    else:
        # Teardrop flame (taller than wide) + iron cup + tapered wood handle.
        rows = [
            ".......00.......",
            "......0330......",
            ".....032c30.....",
            "....0322c230....",
            "....03222230....",
            "...0333hh3300...",
            "...0322222230...",
            "....03333300....",
            ".....0IIII0.....",
            ".....0IIII0.....",
            "......0WW0......",
            "......0WW0......",
            "......0WW0......",
            "......0WW0......",
            "......0WW0......",
            "......0WW0......",
            "......0110......",
            "......0000......",
        ]
        stamp_ramp_grid(
            canvas,
            rows,
            ox=8,
            oy=2,
            ramp=flame,
            extras={
                "c": (255, 252, 220),
                "h": core.highlight,
                "I": IRON.base,
                "W": WOOD.base,
            },
        )
        # Cool shadow on right flame edge.
        for y in range(4, 10):
            if canvas[y, 18, 3] == 255 and tuple(canvas[y, 18, :3]) != flame.outline:
                put(canvas, 18, y, flame.shadow)
    rgba = _finalize(canvas, flame, core, WOOD, IRON)
    return RecipeOutput(
        rgba_32=rgba,
        tags={
            "type": "prop",
            "view": view,
            "biome": biome,
            "facing": "front",
            "pose": "idle",
            "class": "civilian",
            "color": color,
            "item": "lantern",
        },
        blockout_parts=[BlockoutPart(query="dungeon torch", color="#D47828", slot="hand_left", scale=0.6)],
        recipe_id="prop.dungeon_torch",
        seed=seed,
    )


def make_barrel(
    seed: int = 0,
    color: str = "brown",
    view: str = "side",
    biome: str = "tavern",
    **_: object,
) -> RecipeOutput:
    wood = make_ramp(COLOR_NAME_TO_HEX.get(color, COLOR_NAME_TO_HEX["brown"]))
    canvas = blank_rgba()
    if view == "topdown":
        rows = [
            "...0000000000...",
            "..033333333300..",
            ".03222222222300.",
            ".0322IIIIII2230.",
            ".03222222222230.",
            ".0322IIIIII2230.",
            ".03222222222300.",
            "..033333333300..",
            "...0000000000...",
        ]
        stamp_ramp_grid(canvas, rows, ox=8, oy=11, ramp=wood, extras={"I": IRON.base})
    else:
        rows = [
            "...0000000000...",
            "..033333333300..",
            ".03222222222300.",
            ".032222hh222230.",
            ".03IIIIIIIIII30.",
            ".03222222222230.",
            ".03222222222230.",
            ".03IIIIIIIIII30.",
            ".03222222222230.",
            ".03222222222300.",
            "..033333333300..",
            "...0000000000...",
        ]
        stamp_ramp_grid(
            canvas, rows, ox=8, oy=8, ramp=wood, extras={"I": IRON.shadow, "h": wood.highlight}
        )
    rgba = _finalize(canvas, wood, IRON, GOLD)
    return RecipeOutput(
        rgba_32=rgba,
        tags={
            "type": "prop",
            "view": view,
            "biome": biome,
            "facing": "front",
            "pose": "idle",
            "class": "civilian",
            "color": color,
            "item": "none",
        },
        blockout_parts=[BlockoutPart(query="barrel", color="#8B5A2B", slot="ground", scale=0.7)],
        recipe_id="prop.barrel",
        seed=seed,
    )


def make_gravestone(
    seed: int = 0,
    color: str = "silver",
    view: str = "side",
    biome: str = "dungeon",
    **_: object,
) -> RecipeOutput:
    stone = make_ramp(COLOR_NAME_TO_HEX.get(color, COLOR_NAME_TO_HEX["silver"]))
    canvas = blank_rgba()
    if view == "topdown":
        rows = [
            "..000000000000..",
            ".03333333333300.",
            ".03222222222230.",
            ".0322iiiiii2230.",
            ".03222222222230.",
            ".03333333333300.",
            "..000000000000..",
        ]
        stamp_ramp_grid(canvas, rows, ox=8, oy=12, ramp=stone, extras={"i": stone.outline})
    else:
        rows = [
            "....00000000....",
            "...0333333300...",
            "..032222222300..",
            "..0322hhhh2230..",
            "..032222222230..",
            "..0322iiii2230..",
            "..032222222230..",
            "..0322iiii2230..",
            "..032222222230..",
            "..03333333300...",
            ".0000000000000..",
            ".0WWWWWWWWWWWW0.",
            ".0000000000000..",
        ]
        stamp_ramp_grid(
            canvas,
            rows,
            ox=8,
            oy=5,
            ramp=stone,
            extras={"i": stone.outline, "h": stone.highlight, "W": WOOD.base},
        )
        put(canvas, 12, 10, MOSS.base)
    rgba = _finalize(canvas, stone, WOOD, MOSS)
    return RecipeOutput(
        rgba_32=rgba,
        tags={
            "type": "prop",
            "view": view,
            "biome": biome,
            "facing": "front",
            "pose": "idle",
            "class": "civilian",
            "color": color,
            "item": "none",
        },
        blockout_parts=[BlockoutPart(query="gravestone", color="#B0B8C0", slot="ground", scale=0.75)],
        recipe_id="prop.gravestone",
        seed=seed,
    )


def make_ornate_gold_frame(
    seed: int = 0,
    color: str = "gold",
    view: str = "ui_flat",
    biome: str = "village",
    **_: object,
) -> RecipeOutput:
    gold = make_ramp(COLOR_NAME_TO_HEX.get(color, COLOR_NAME_TO_HEX["gold"]))
    canvas = blank_rgba()
    rows = [
        "003300................003300",
        "0322300000000000000000322300",
        "0322333333333333333333322300",
        "003222................222300",
        ".0320..................0230.",
        ".0320..................0230.",
        ".0320..................0230.",
        ".0320..................0230.",
        ".0320..................0230.",
        ".0320..................0230.",
        ".0320..................0230.",
        ".0320..................0230.",
        ".0320..................0230.",
        "003222................222300",
        "0322333333333333333333322300",
        "0322300000000000000000322300",
        "003300................003300",
    ]
    stamp_ramp_grid(canvas, rows, ox=2, oy=7, ramp=gold)
    canvas[10:21, 8:24, :] = 0
    for x, y in ((4, 8), (26, 8), (4, 22), (26, 22)):
        put(canvas, x, y, gold.highlight)
        put(canvas, x + 1, y, (255, 250, 210))
    rgba = _finalize(canvas, gold, WOOD, IRON)
    return RecipeOutput(
        rgba_32=rgba,
        tags={
            "type": "frame_ornament",
            "view": view if view in {"side", "topdown", "isometric", "ui_flat"} else "ui_flat",
            "biome": biome,
            "facing": "front",
            "pose": "idle",
            "class": "civilian",
            "color": color,
            "item": "none",
        },
        blockout_parts=[
            BlockoutPart(query="ornate gold frame", color="#D4A017", slot="center", scale=1.0)
        ],
        recipe_id="ornament.ornate_gold_frame",
        seed=seed,
    )


def make_fireball_fx(
    seed: int = 0,
    color: str = "orange",
    view: str = "side",
    biome: str = "lava",
    **_: object,
) -> RecipeOutput:
    flame = make_ramp(COLOR_NAME_TO_HEX.get(color, COLOR_NAME_TO_HEX["orange"]))
    core = make_ramp("#D4A017")
    canvas = blank_rgba()
    rows = [
        ".....0000000......",
        "....033333300.....",
        "...0322222230.....",
        "..0322cccc2230....",
        "..0322ccccc230....",
        ".03222cccc22230...",
        ".032222cc222230...",
        "..032222222230....",
        "...0333333300.....",
        "....00000000......",
        "..0......0...0....",
        ".030....030.......",
        "..0......0........",
    ]
    stamp_ramp_grid(canvas, rows, ox=7, oy=8, ramp=flame, extras={"c": (255, 252, 220)})
    stamp_ramp_grid(
        canvas,
        ["222", "2c2", "222"],
        ox=13,
        oy=12,
        ramp=core,
        extras={"c": (255, 255, 240)},
    )
    if view == "topdown":
        put(canvas, 11, 11, flame.highlight)
    rgba = _finalize(canvas, flame, core, make_ramp("#C43C3C"))
    return RecipeOutput(
        rgba_32=rgba,
        tags={
            "type": "fx",
            "view": view,
            "biome": biome,
            "facing": "front",
            "pose": "cast",
            "class": "mage",
            "color": color,
            "item": "none",
        },
        blockout_parts=[BlockoutPart(query="fireball", color="#D47828", slot="hand_right", scale=0.55)],
        recipe_id="fx.fireball",
        seed=seed,
    )


RECIPES = {
    "prop.pine_tree": make_pine_tree,
    "prop.dungeon_torch": make_dungeon_torch,
    "prop.barrel": make_barrel,
    "prop.gravestone": make_gravestone,
    "ornament.ornate_gold_frame": make_ornate_gold_frame,
    "fx.fireball": make_fireball_fx,
}
