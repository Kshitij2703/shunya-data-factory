"""Six character / monster recipes with hand-crafted 16-bit silhouettes."""

from __future__ import annotations

from typing import Literal

import numpy as np

from shunya_factory._draw import (
    COLOR_NAME_TO_HEX,
    MaterialRamp,
    blank_rgba,
    ensure_min_opaque_colors,
    finalize,
    make_ramp,
    merge_palettes,
    rgb_to_hex,
    stamp_ramp_grid,
)
from shunya_factory.schema import RecipeOutput
from shunya_rag.schemas import BlockoutPart

View = Literal["side", "topdown"]
Facing = Literal["left", "right", "front", "back"]
Pose = Literal["idle", "walk", "attack", "cast", "hurt"]


# Shared body chrome (skin / bone / leather accents).
SKIN = make_ramp("#E0B090")
BONE = make_ramp("#D8D0C0")
LEATHER = make_ramp("#6A4A2A")
STEEL = make_ramp("#C0C0C0")
GOLD = make_ramp("#D4A017")


def _side_knight(primary: MaterialRamp) -> list[str]:
    # 18x26-ish silhouette: helmet, visor eyes, spaulders, breastplate, belt, boots, sword.
    return [
        "......000000......",
        ".....00333300.....",
        "....0032222300....",
        "....032eeee230....",
        "....032eeee230....",
        "....0032222300....",
        ".....00000000.....",
        "...00032222300....",
        "..0033322223300...",
        "..0322222222230...",
        "..0322233332230...",
        "..0322222222230...",
        "..00322LLLL22300..",
        "...0032LLLL2300...",
        "...00322222300....",
        "....0322002230....",
        "....0320..0230....",
        "....0320..0230....",
        "....0000..0000....",
        "....0110..0110....",
        "....0110..0110....",
        "....0000..0000....",
    ]


def _side_mage(primary: MaterialRamp) -> list[str]:
    return [
        ".......000........",
        "......00300.......",
        ".....0032300......",
        "....003222300.....",
        "....032eeee230....",
        "....032eeee230....",
        "....003222300.....",
        ".....0033300......",
        "...000322223000...",
        "..0033333333300...",
        "..0322222222230...",
        "..0322233322230...",
        "..0322222222230...",
        "..0032222222300...",
        "...00322222300....",
        "....032222230.....",
        "....0320..0230....",
        "....0320..0230....",
        "....0000..0000....",
        "....0110..0110....",
        "....0110..0110....",
        "....0000..0000....",
    ]


def _side_archer(primary: MaterialRamp) -> list[str]:
    return [
        ".....0000000......",
        "....003333300.....",
        "....032eeee230....",
        "....032eeee230....",
        "....003222300.....",
        ".....0000000......",
        "...00032222300....",
        "..0032222222300...",
        "..0322233322230...",
        "..03222LLLL2230...",
        "..0322222222230...",
        "..0032222222300...",
        "...00322222300....",
        "....0322002230....",
        "....0320..0230....",
        "....0320..0230....",
        "....0000..0000....",
        "....0110..0110....",
        "....0110..0110....",
        "....0000..0000....",
    ]


def _side_rogue(primary: MaterialRamp) -> list[str]:
    return [
        ".....0000000......",
        "....001111100.....",
        "....01eeee110.....",
        "....01eeee110.....",
        "....001111100.....",
        ".....0000000......",
        "...00022222300....",
        "..0022222222300...",
        "..0222233322230...",
        "..02222LLLL2230...",
        "..0222222222230...",
        "..0022222222300...",
        "...00222222300....",
        "....0222002230....",
        "....0220..0230....",
        "....0220..0230....",
        "....0000..0000....",
        "....0110..0110....",
        "....0110..0110....",
        "....0000..0000....",
    ]


def _side_goblin(primary: MaterialRamp) -> list[str]:
    return [
        "...0..........0...",
        "..00.00000000.00..",
        "..0.003333300.0...",
        "....032eeee230....",
        "....032eeee230....",
        "....003222300.....",
        ".....0000000......",
        "...00032222300....",
        "..0032222222300...",
        "..0322233322230...",
        "..0322222222230...",
        "..0032222222300...",
        "...00322222300....",
        "....0322002230....",
        "....0320..0230....",
        "....0320..0230....",
        "....0000..0000....",
        "....0110..0110....",
        "....0110..0110....",
        "....0000..0000....",
    ]


def _side_skeleton(primary: MaterialRamp) -> list[str]:
    return [
        ".....0000000......",
        "....003333300.....",
        "....032eeee230....",
        "....032eeee230....",
        "....003222300.....",
        ".....0000000......",
        "......032230......",
        ".....00322300.....",
        "....0032bb2300....",
        "....032bbbb230....",
        "....032bbbb230....",
        "....0032bb2300....",
        ".....00322300.....",
        "......032230......",
        ".....032..230.....",
        ".....032..230.....",
        ".....000..000.....",
        ".....011..011.....",
        ".....011..011.....",
        ".....000..000.....",
    ]


def _topdown_body(primary: MaterialRamp) -> list[str]:
    return [
        "......000000......",
        ".....00333300.....",
        "....0032222300....",
        "....032eeee230....",
        "....0322222230....",
        "....0032222300....",
        "...000322223000...",
        "..0033322223300...",
        "..0322222222230...",
        "..0322233322230...",
        "..0322222222230...",
        "..0032222222300...",
        "...00322222300....",
        "....000000000.....",
    ]


SIDE_TEMPLATES = {
    "knight": _side_knight,
    "mage": _side_mage,
    "archer": _side_archer,
    "rogue": _side_rogue,
    "goblin": _side_goblin,
    "skeleton": _side_skeleton,
}


def _draw_weapon(
    canvas: np.ndarray,
    item: str,
    *,
    pose: Pose,
    ox: int = 20,
    oy: int = 8,
) -> MaterialRamp:
    if item == "sword":
        ramp = STEEL
        rows = [
            "..0.",
            ".030",
            ".030",
            ".030",
            ".030",
            ".030",
            "0000",
            ".1L1",
            ".010",
            ".010",
        ]
        extras = {"e": SKIN.base, "L": LEATHER.base, "b": BONE.base}
        stamp_ramp_grid(canvas, rows, ox=ox + (1 if pose == "attack" else 0), oy=oy, ramp=ramp, extras=extras)
        # Specular gleam on blade.
        canvas[oy + 2, ox + 1, :3] = ramp.highlight
        return ramp
    if item == "staff":
        ramp = make_ramp("#7A4CB8")
        wood = LEATHER
        rows = [
            ".000.",
            "03230",
            "03g30",
            "03230",
            ".000.",
            "..1..",
            "..1..",
            "..2..",
            "..2..",
            "..2..",
            "..1..",
            "..0..",
        ]
        extras = {"g": GOLD.highlight, "e": SKIN.base, "L": LEATHER.base, "b": BONE.base}
        stamp_ramp_grid(canvas, rows, ox=ox - 1, oy=oy - 2, ramp=wood, extras=extras)
        # Gem uses purple ramp overlaid on top of staff head.
        stamp_ramp_grid(
            canvas,
            [".000.", "03230", "03g30", "03230", ".000."],
            ox=ox - 1,
            oy=oy - 2,
            ramp=ramp,
            extras={"g": (255, 240, 200)},
        )
        return ramp
    if item == "bow":
        ramp = LEATHER
        rows = [
            "..00",
            ".030",
            "0320",
            "0320",
            "0320",
            "0320",
            ".030",
            "..00",
        ]
        stamp_ramp_grid(canvas, rows, ox=ox, oy=oy, ramp=ramp)
        # String
        for y in range(oy + 1, oy + 7):
            canvas[y, ox + 3, :3] = STEEL.shadow
            canvas[y, ox + 3, 3] = 255
        return ramp
    if item == "dagger":
        ramp = STEEL
        rows = [
            ".0.",
            "030",
            "030",
            "000",
            ".L.",
            ".0.",
        ]
        stamp_ramp_grid(canvas, rows, ox=ox, oy=oy + 2, ramp=ramp, extras={"L": LEATHER.base})
        return ramp
    if item == "shield":
        ramp = make_ramp("#3C6EC4")
        rows = [
            ".0000.",
            "033330",
            "032230",
            "032230",
            "031130",
            ".0000.",
        ]
        stamp_ramp_grid(canvas, rows, ox=7, oy=14, ramp=ramp)
        canvas[15, 9, :3] = STEEL.highlight
        canvas[15, 9, 3] = 255
        return ramp
    return primary_fallback(item)


def primary_fallback(item: str) -> MaterialRamp:
    return STEEL


def _paint_side_character(
    class_name: str,
    primary: MaterialRamp,
    skin: MaterialRamp,
    item: str,
    pose: Pose,
    facing: Facing,
) -> np.ndarray:
    canvas = blank_rgba()
    rows = SIDE_TEMPLATES[class_name](primary)
    # Pose: walk shifts a boot column; hurt darkens a cheek pixel after stamp.
    oy = 3 if pose != "hurt" else 4
    extras = {
        "e": skin.base,
        "L": LEATHER.base,
        "b": BONE.base,
        "g": GOLD.highlight,
    }
    # Eyes: dark sockets using outline of skin ramp.
    extras["e"] = skin.base
    stamp_ramp_grid(canvas, rows, ox=7, oy=oy, ramp=primary, extras=extras)
    # Eye pupils
    for ex, ey in ((12, oy + 3), (15, oy + 3)):
        if 0 <= ey < 32 and 0 <= ex < 32 and canvas[ey, ex, 3] == 255:
            canvas[ey, ex, :3] = skin.outline
    # Belt buckle specular
    canvas[oy + 12, 15, :3] = GOLD.highlight
    canvas[oy + 12, 15, 3] = 255

    if item != "none":
        _draw_weapon(canvas, item, pose=pose, ox=22 if pose != "attack" else 23, oy=oy + 5)

    if facing == "left":
        canvas = canvas[:, ::-1, :].copy()
    return canvas


def _paint_topdown_character(
    primary: MaterialRamp,
    skin: MaterialRamp,
    item: str,
) -> np.ndarray:
    canvas = blank_rgba()
    rows = _topdown_body(primary)
    extras = {"e": skin.base, "L": LEATHER.base, "b": BONE.base}
    stamp_ramp_grid(canvas, rows, ox=7, oy=8, ramp=primary, extras=extras)
    if item != "none":
        _draw_weapon(canvas, item, pose="idle", ox=22, oy=12)
    return canvas


def _character_recipe(
    recipe_id: str,
    *,
    class_name: str,
    default_color: str,
    default_item: str,
    asset_type: str,
    biome: str,
    seed: int = 0,
    color: str | None = None,
    item: str | None = None,
    facing: Facing = "right",
    pose: Pose = "idle",
    view: View = "side",
) -> RecipeOutput:
    color_name = color or default_color
    item_name = item or default_item
    primary_hex = COLOR_NAME_TO_HEX.get(color_name, COLOR_NAME_TO_HEX[default_color])
    if color_name.startswith("#"):
        primary_hex = color_name

    if class_name == "skeleton":
        primary = BONE
        skin = BONE
        primary_hex = rgb_to_hex(BONE.base)
    elif class_name == "goblin":
        primary = make_ramp(primary_hex)
        skin = make_ramp("#6CB86C")
    else:
        primary = make_ramp(primary_hex)
        skin = SKIN

    if view == "topdown":
        canvas = _paint_topdown_character(primary, skin, item_name)
    else:
        canvas = _paint_side_character(class_name, primary, skin, item_name, pose, facing)

    # Seeded micro-perturbation: nudge a highlight pixel (keeps silhouette).
    rng = np.random.default_rng(seed)
    ys, xs = np.where(canvas[:, :, 3] == 255)
    if ys.size > 8:
        for _ in range(2):
            i = int(rng.integers(0, ys.size))
            y, x = int(ys[i]), int(xs[i])
            if canvas[y, x, :3].tolist() == list(primary.base):
                canvas[y, x, :3] = primary.highlight if rng.random() < 0.5 else primary.shadow

    palette = merge_palettes(
        primary.as_palette(),
        skin.as_palette(),
        LEATHER.as_palette(),
        STEEL.as_palette(),
        GOLD.as_palette(),
        BONE.as_palette(),
    )
    rgba = finalize(canvas, palette_hex=palette)
    rgba = ensure_min_opaque_colors(rgba, palette, minimum=4)

    parts = [
        BlockoutPart(query=f"{class_name} body", color=primary_hex.upper(), slot="body", scale=0.9),
        BlockoutPart(
            query=item_name if item_name != "none" else "empty hand",
            color="#C0C0C0",
            slot="hand_right",
            scale=0.45,
        ),
    ]
    tags = {
        "type": asset_type,
        "view": view,
        "biome": biome,
        "facing": facing,
        "pose": pose,
        "class": class_name,
        "color": color_name if not color_name.startswith("#") else "custom",
        "item": item_name,
    }
    return RecipeOutput(
        rgba_32=rgba,
        tags=tags,
        blockout_parts=parts,
        recipe_id=recipe_id,
        seed=seed,
    )


def make_knight(**kw) -> RecipeOutput:
    return _character_recipe(
        "character.knight",
        class_name="knight",
        default_color="silver",
        default_item="sword",
        asset_type="character",
        biome=kw.pop("biome", "dungeon"),
        **kw,
    )


def make_mage(**kw) -> RecipeOutput:
    return _character_recipe(
        "character.mage",
        class_name="mage",
        default_color="purple",
        default_item="staff",
        asset_type="character",
        biome=kw.pop("biome", "dungeon"),
        **kw,
    )


def make_archer(**kw) -> RecipeOutput:
    return _character_recipe(
        "character.archer",
        class_name="archer",
        default_color="green",
        default_item="bow",
        asset_type="character",
        biome=kw.pop("biome", "forest"),
        **kw,
    )


def make_rogue(**kw) -> RecipeOutput:
    return _character_recipe(
        "character.rogue",
        class_name="rogue",
        default_color="black",
        default_item="dagger",
        asset_type="character",
        biome=kw.pop("biome", "village"),
        **kw,
    )


def make_goblin(**kw) -> RecipeOutput:
    return _character_recipe(
        "monster.goblin",
        class_name="goblin",
        default_color="green",
        default_item="dagger",
        asset_type="monster",
        biome=kw.pop("biome", "dungeon"),
        **kw,
    )


def make_skeleton(**kw) -> RecipeOutput:
    return _character_recipe(
        "monster.skeleton",
        class_name="skeleton",
        default_color="white",
        default_item="sword",
        asset_type="monster",
        biome=kw.pop("biome", "dungeon"),
        **kw,
    )


RECIPES = {
    "character.knight": make_knight,
    "character.mage": make_mage,
    "character.archer": make_archer,
    "character.rogue": make_rogue,
    "monster.goblin": make_goblin,
    "monster.skeleton": make_skeleton,
}
