"""Six item / weapon recipes with hand-crafted 16-bit pixel templates."""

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
STEEL = make_ramp("#C0C0C0")
GOLD = make_ramp("#D4A017")
INK = make_ramp("#2A2A2A")
PAPER = make_ramp("#E8E0C8")
GLASS = make_ramp("#B0D0D8")
RIBBON = make_ramp("#C43C3C")


def _finalize(canvas: np.ndarray, *ramps) -> np.ndarray:
    palette = merge_palettes(*(r.as_palette() for r in ramps), ["#F0F0F0", "#1A1A1A", "#808080"])
    rgba = finalize(canvas, palette_hex=palette, min_coverage=0.20)
    return ensure_min_opaque_colors(rgba, palette, minimum=4)


def make_broadsword(
    seed: int = 0,
    color: str = "silver",
    view: str = "side",
    biome: str = "dungeon",
    **_: object,
) -> RecipeOutput:
    metal = make_ramp(COLOR_NAME_TO_HEX.get(color, COLOR_NAME_TO_HEX["silver"]))
    canvas = blank_rgba()
    if view == "topdown":
        rows = [
            "......................",
            "....00000000000000....",
            "...0333333333333300...",
            "...0322222222222230...",
            "...032222hh22222230...",
            "...0322222222222230...",
            "...0333333333333300...",
            "....0000WWWW000000....",
            "......00WWWW00........",
            "......00WWWW00........",
            ".......000000.........",
        ]
        stamp_ramp_grid(
            canvas, rows, ox=5, oy=10, ramp=metal, extras={"W": WOOD.base, "h": (255, 255, 240)}
        )
    else:
        # Chunky SNES-style broadsword filling ~18x26.
        rows = [
            "......000000......",
            ".....03333300.....",
            ".....03222230.....",
            ".....0322hh30.....",
            ".....03222230.....",
            ".....03222230.....",
            ".....03222230.....",
            ".....03222230.....",
            ".....03222230.....",
            ".....03222230.....",
            ".....03333300.....",
            "...000000000000...",
            "...0WWWWWWWWWW0...",
            "...0WWWWGGWWWW0...",
            "...000000000000...",
            ".....00WWWW00.....",
            ".....00WWWW00.....",
            ".....00WWWW00.....",
            ".....00WWWW00.....",
            ".....00000000.....",
        ]
        stamp_ramp_grid(
            canvas,
            rows,
            ox=7,
            oy=3,
            ramp=metal,
            extras={"W": WOOD.base, "G": GOLD.base, "h": (255, 255, 245)},
        )
        put(canvas, 15, 6, (255, 255, 255))
    rgba = _finalize(canvas, metal, WOOD, GOLD)
    return RecipeOutput(
        rgba_32=rgba,
        tags={
            "type": "weapon",
            "view": view,
            "biome": biome,
            "facing": "right",
            "pose": "idle",
            "class": "knight",
            "color": color,
            "item": "sword",
        },
        blockout_parts=[BlockoutPart(query="broadsword", color="#C0C0C0", slot="hand_right", scale=0.7)],
        recipe_id="item.broadsword",
        seed=seed,
    )


def make_magic_staff(
    seed: int = 0,
    color: str = "purple",
    view: str = "side",
    biome: str = "dungeon",
    **_: object,
) -> RecipeOutput:
    gem = make_ramp(COLOR_NAME_TO_HEX.get(color, COLOR_NAME_TO_HEX["purple"]))
    canvas = blank_rgba()
    if view == "topdown":
        rows = [
            "......................",
            "........000000........",
            ".......03333300.......",
            "......0322gg2230......",
            "......0322222230......",
            ".......03333300.......",
            "........000000........",
            "..000000000...........",
            ".03333333300..........",
            ".03222222230..........",
            ".03333333300..........",
            "..000000000...........",
        ]
        stamp_ramp_grid(canvas, rows, ox=5, oy=9, ramp=WOOD, extras={"g": gem.highlight})
        stamp_ramp_grid(
            canvas,
            ["000000", "333300", "22gg23", "222223", "333300", "000000"],
            ox=12,
            oy=10,
            ramp=gem,
            extras={"g": (255, 245, 200)},
        )
    else:
        rows = [
            ".....0000000.....",
            "....033333300....",
            "...0322ggg2230...",
            "...03222222230...",
            "...0322hhh2230...",
            "....033333300....",
            ".....0000000.....",
            "......0WWW0......",
            "......0WWW0......",
            "......0WWW0......",
            "......0WWW0......",
            "......0WWW0......",
            "......0WWW0......",
            "......0WWW0......",
            "......0WWW0......",
            "......0WWW0......",
            "......01110......",
            "......00000......",
        ]
        stamp_ramp_grid(
            canvas,
            rows,
            ox=7,
            oy=2,
            ramp=WOOD,
            extras={"W": WOOD.base, "g": gem.base, "h": (255, 250, 210)},
        )
        stamp_ramp_grid(
            canvas,
            [
                "0000000",
                "3333300",
                "22ggg23",
                "2222223",
                "22hhh23",
                "3333300",
                "0000000",
            ],
            ox=10,
            oy=2,
            ramp=gem,
            extras={"g": gem.highlight, "h": (255, 252, 220)},
        )
        put(canvas, 13, 5, (255, 255, 255))
    rgba = _finalize(canvas, gem, WOOD, GOLD)
    return RecipeOutput(
        rgba_32=rgba,
        tags={
            "type": "weapon",
            "view": view,
            "biome": biome,
            "facing": "right",
            "pose": "idle",
            "class": "mage",
            "color": color,
            "item": "staff",
        },
        blockout_parts=[
            BlockoutPart(
                query="magic staff",
                color=COLOR_NAME_TO_HEX.get(color, "#7A4CB8").upper(),
                slot="hand_right",
                scale=0.75,
            )
        ],
        recipe_id="item.magic_staff",
        seed=seed,
    )


def make_potion_bottle(
    seed: int = 0,
    color: str = "red",
    view: str = "side",
    biome: str = "village",
    **_: object,
) -> RecipeOutput:
    liquid = make_ramp(COLOR_NAME_TO_HEX.get(color, COLOR_NAME_TO_HEX["red"]))
    canvas = blank_rgba()
    if view == "topdown":
        rows = [
            "....0000000000....",
            "...033333333300...",
            "..0322222222230...",
            "..0322llllll230...",
            "..0322llllll230...",
            "..0322llllll230...",
            "..0322222222230...",
            "...033333333300...",
            "....0000000000....",
        ]
        stamp_ramp_grid(canvas, rows, ox=7, oy=11, ramp=GLASS, extras={"l": liquid.base})
        put(canvas, 12, 14, (255, 255, 255))
    else:
        # Round flask silhouette with cork + liquid + specular.
        rows = [
            "......000000......",
            "......0CCCC0......",
            "......0CCCC0......",
            ".....00000000.....",
            "....0333333300....",
            "...032222222300...",
            "...0322....2230...",
            "...032.llll.230...",
            "..0322.llll.2230..",
            "..0322llllll2230..",
            "..0322llllll2230..",
            "..0322llllll2230..",
            "...0322llll2230...",
            "...03333333300....",
            "....000000000.....",
        ]
        stamp_ramp_grid(
            canvas,
            rows,
            ox=7,
            oy=5,
            ramp=GLASS,
            extras={"C": WOOD.base, "l": liquid.base},
        )
        # Paint liquid belly with 4-ramp.
        for y, tones in {
            12: liquid.highlight,
            13: liquid.base,
            14: liquid.base,
            15: liquid.shadow,
            16: liquid.shadow,
            17: liquid.outline,
        }.items():
            for x in range(11, 21):
                if canvas[y, x, 3] == 255 and tuple(canvas[y, x, :3]) in {
                    liquid.base,
                    GLASS.base,
                    GLASS.highlight,
                    GLASS.shadow,
                }:
                    # Only recolor liquid-marked / interior glass pixels roughly in belly.
                    pass
        for y in range(13, 18):
            for x in range(12, 20):
                if canvas[y, x, 3] == 255:
                    # Keep outline pixels.
                    if tuple(canvas[y, x, :3]) == GLASS.outline:
                        continue
                    ty = (y - 13) / 4.0
                    tone = liquid.highlight if ty < 0.25 else liquid.base if ty < 0.6 else liquid.shadow
                    if x >= 17:
                        tone = liquid.shadow
                    if x <= 13 and y <= 14:
                        tone = liquid.highlight
                    put(canvas, x, y, tone)
        put(canvas, 12, 11, (255, 255, 255))
        put(canvas, 13, 12, GLASS.highlight)
    rgba = _finalize(canvas, liquid, GLASS, WOOD)
    return RecipeOutput(
        rgba_32=rgba,
        tags={
            "type": "item",
            "view": view,
            "biome": biome,
            "facing": "front",
            "pose": "idle",
            "class": "civilian",
            "color": color,
            "item": "potion",
        },
        blockout_parts=[
            BlockoutPart(
                query="potion bottle",
                color=COLOR_NAME_TO_HEX.get(color, "#C43C3C").upper(),
                slot="hand_left",
                scale=0.5,
            )
        ],
        recipe_id="item.potion_bottle",
        seed=seed,
    )


def make_treasure_chest(
    seed: int = 0,
    color: str = "brown",
    view: str = "side",
    biome: str = "dungeon",
    pose: str = "closed",
    **_: object,
) -> RecipeOutput:
    wood = make_ramp(COLOR_NAME_TO_HEX.get(color, COLOR_NAME_TO_HEX["brown"]))
    iron = make_ramp("#808080")
    canvas = blank_rgba()
    if view == "topdown":
        rows = [
            "..0000000000000000..",
            ".033333333333333300.",
            ".032222222222222230.",
            ".0322IIIIIIIIII2230.",
            ".032222222G22222230.",
            ".0322IIIIIIIIII2230.",
            ".032222222222222230.",
            ".033333333333333300.",
            "..0000000000000000..",
        ]
        stamp_ramp_grid(
            canvas, rows, ox=6, oy=11, ramp=wood, extras={"I": iron.base, "G": GOLD.highlight}
        )
    else:
        if pose == "open":
            rows = [
                ".....00000000000.....",
                "....0333333333300....",
                "...032222222222300...",
                "...03222hhhh22230....",
                "....0333GGGG33300....",
                ".....................",
                "...000000000000000...",
                "..03333333333333300..",
                "..03222222222222230..",
                "..03IIIIIIIIIIIII30..",
                "..0322222GG22222230..",
                "..03IIIIIIIIIIIII30..",
                "..03222222222222230..",
                "..03333333333333300..",
                "...000000000000000...",
            ]
            oy = 4
        else:
            rows = [
                ".....00000000000.....",
                "....0333333333300....",
                "...032233333322300...",
                "...032222222222300...",
                "...03222hhhh22230....",
                "...03333333333300....",
                "..00000000000000000..",
                "..03333333333333300..",
                "..03222222222222230..",
                "..03IIIIIIIIIIIII30..",
                "..0322222GG22222230..",
                "..03IIIIIIIIIIIII30..",
                "..03222222222222230..",
                "..03333333333333300..",
                "...000000000000000...",
            ]
            oy = 5
        stamp_ramp_grid(
            canvas,
            rows,
            ox=6,
            oy=oy,
            ramp=wood,
            extras={"I": iron.shadow, "G": GOLD.highlight, "h": wood.highlight},
        )
    rgba = _finalize(canvas, wood, iron, GOLD)
    return RecipeOutput(
        rgba_32=rgba,
        tags={
            "type": "item",
            "view": view,
            "biome": biome,
            "facing": "front",
            "pose": pose if pose in {"open", "closed"} else "closed",
            "class": "civilian",
            "color": color,
            "item": "chest",
        },
        blockout_parts=[BlockoutPart(query="treasure chest", color="#8B5A2B", slot="ground", scale=0.8)],
        recipe_id="item.treasure_chest",
        seed=seed,
    )


def make_key(
    seed: int = 0,
    color: str = "gold",
    view: str = "side",
    biome: str = "dungeon",
    **_: object,
) -> RecipeOutput:
    metal = make_ramp(COLOR_NAME_TO_HEX.get(color, COLOR_NAME_TO_HEX["gold"]))
    canvas = blank_rgba()
    if view == "topdown":
        rows = [
            "..0000000...........",
            ".033333300..........",
            ".032hhh230.00000000.",
            ".033333300032222230.",
            "..0000000.032222230.",
            "..........03TTTT230.",
            "..........03TT0000..",
            "..........0000......",
        ]
        stamp_ramp_grid(
            canvas, rows, ox=6, oy=11, ramp=metal, extras={"T": metal.shadow, "h": (255, 250, 210)}
        )
        for y in range(13, 15):
            for x in range(9, 12):
                canvas[y, x, :] = 0
    else:
        rows = [
            "...0000000........",
            "..033333300.......",
            "..0322hh230.......",
            "..032222230.......",
            "..033333300.......",
            "...0000000000000..",
            ".........03222230.",
            ".........0322hh30.",
            ".........03222230.",
            ".........03TTT230.",
            ".........03TT000..",
            ".........03T0.....",
            ".........0000.....",
        ]
        stamp_ramp_grid(
            canvas, rows, ox=7, oy=7, ramp=metal, extras={"T": metal.shadow, "h": (255, 250, 210)}
        )
        for y in range(9, 12):
            for x in range(10, 14):
                canvas[y, x, :] = 0
    rgba = _finalize(canvas, metal, WOOD, STEEL)
    return RecipeOutput(
        rgba_32=rgba,
        tags={
            "type": "item",
            "view": view,
            "biome": biome,
            "facing": "right",
            "pose": "idle",
            "class": "civilian",
            "color": color,
            "item": "key",
        },
        blockout_parts=[BlockoutPart(query="key", color="#D4A017", slot="hand_left", scale=0.45)],
        recipe_id="item.key",
        seed=seed,
    )


def make_scroll(
    seed: int = 0,
    color: str = "white",
    view: str = "side",
    biome: str = "village",
    **_: object,
) -> RecipeOutput:
    paper = make_ramp(COLOR_NAME_TO_HEX.get(color, "#E8E0C8"))
    canvas = blank_rgba()
    if view == "topdown":
        rows = [
            ".0000000000000000.",
            "033333333333333300",
            "032222222222222230",
            "0322iiiiiiii222230",
            "032222222222222230",
            "0322iiiiiiii222230",
            "033333333333333300",
            ".0000000RR0000000.",
        ]
        stamp_ramp_grid(
            canvas, rows, ox=7, oy=11, ramp=paper, extras={"i": INK.base, "R": RIBBON.base}
        )
    else:
        rows = [
            "..00..........00..",
            ".0330........0330.",
            ".0320000000000320.",
            ".0332222222222330.",
            "..0322iiiiii2230..",
            "..03222222222230..",
            "..0322iiiiii2230..",
            "..0322222R222230..",
            "..0322iiiiii2230..",
            "..03322222222330..",
            ".0320000000000320.",
            ".0330........0330.",
            "..00..........00..",
        ]
        stamp_ramp_grid(
            canvas, rows, ox=7, oy=7, ramp=paper, extras={"i": INK.shadow, "R": RIBBON.base}
        )
        put(canvas, 11, 10, paper.highlight)
    rgba = _finalize(canvas, paper, INK, RIBBON, WOOD)
    return RecipeOutput(
        rgba_32=rgba,
        tags={
            "type": "item",
            "view": view,
            "biome": biome,
            "facing": "front",
            "pose": "idle",
            "class": "mage",
            "color": color,
            "item": "scroll",
        },
        blockout_parts=[BlockoutPart(query="scroll", color="#E8E8E8", slot="hand_left", scale=0.55)],
        recipe_id="item.scroll",
        seed=seed,
    )


RECIPES = {
    "item.broadsword": make_broadsword,
    "item.magic_staff": make_magic_staff,
    "item.potion_bottle": make_potion_bottle,
    "item.treasure_chest": make_treasure_chest,
    "item.key": make_key,
    "item.scroll": make_scroll,
}
