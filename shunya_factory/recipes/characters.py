"""Six character / monster recipes: knight, mage, archer, rogue, goblin, skeleton."""

from __future__ import annotations

from typing import Literal

from PIL import ImageDraw

from shunya_factory._draw import (
    COLOR_NAME_TO_HEX,
    blank_canvas,
    finalize,
    flip_horizontal,
    hex_to_rgb,
    light_color,
    outline_color,
    shade,
    with_alpha,
)
from shunya_factory.schema import RecipeOutput
from shunya_rag.schemas import BlockoutPart

View = Literal["side", "topdown"]
Facing = Literal["left", "right", "front", "back"]
Pose = Literal["idle", "walk", "attack", "cast", "hurt"]


def _palette(primary: str, accent: str, skin: str = "#E0B090") -> list[str]:
    p = hex_to_rgb(primary)
    a = hex_to_rgb(accent)
    s = hex_to_rgb(skin)
    dark = outline_color(p)
    mid = shade(p, 0.75)
    light = light_color(p)
    return [
        f"#{dark[0]:02X}{dark[1]:02X}{dark[2]:02X}",
        primary.upper(),
        f"#{mid[0]:02X}{mid[1]:02X}{mid[2]:02X}",
        f"#{light[0]:02X}{light[1]:02X}{light[2]:02X}",
        accent.upper(),
        skin.upper(),
        f"#{outline_color(a)[0]:02X}{outline_color(a)[1]:02X}{outline_color(a)[2]:02X}",
        f"#{outline_color(s)[0]:02X}{outline_color(s)[1]:02X}{outline_color(s)[2]:02X}",
        "#1A1A1A",
        "#F0F0F0",
        "#6A4A2A",
        "#C0C0C0",
    ]


def _item_color(item: str) -> tuple[int, int, int]:
    mapping = {
        "sword": (180, 180, 190),
        "staff": (120, 80, 200),
        "bow": (140, 90, 40),
        "dagger": (160, 160, 170),
        "shield": (60, 100, 160),
        "none": (0, 0, 0),
    }
    return mapping.get(item, (160, 160, 160))


def _draw_side_body(
    draw: ImageDraw.ImageDraw,
    primary: tuple[int, int, int],
    skin: tuple[int, int, int],
    pose: Pose,
    item: str,
) -> None:
    ink = with_alpha(outline_color(primary))
    fill = with_alpha(primary)
    hi = with_alpha(light_color(primary))
    sk = with_alpha(skin)
    sk_ink = with_alpha(outline_color(skin))

    # Boots / legs
    y_leg = 22 if pose != "walk" else 21
    draw.rectangle([11, y_leg, 14, 27], fill=ink)
    draw.rectangle([17, 22, 20, 27], fill=ink)
    draw.rectangle([12, y_leg + 1, 13, 26], fill=with_alpha(shade(primary, 0.55)))
    draw.rectangle([18, 23, 19, 26], fill=with_alpha(shade(primary, 0.55)))

    # Torso
    draw.rectangle([10, 14, 21, 22], fill=ink)
    draw.rectangle([11, 15, 20, 21], fill=fill)
    draw.rectangle([11, 15, 14, 17], fill=hi)  # top-left highlight

    # Head
    draw.rectangle([12, 6, 19, 13], fill=sk_ink)
    draw.rectangle([13, 7, 18, 12], fill=sk)
    draw.point((14, 9), fill=ink)
    draw.point((17, 9), fill=ink)

    # Arms + item
    arm_y = 16 if pose not in {"attack", "cast"} else 14
    draw.rectangle([8, arm_y, 10, arm_y + 5], fill=sk_ink)
    draw.rectangle([9, arm_y + 1, 9, arm_y + 4], fill=sk)
    draw.rectangle([21, arm_y, 23, arm_y + 5], fill=sk_ink)
    draw.rectangle([22, arm_y + 1, 22, arm_y + 4], fill=sk)

    if item != "none":
        ic = with_alpha(_item_color(item))
        ic_ink = with_alpha(outline_color(_item_color(item)))
        if item in {"sword", "dagger"}:
            x = 23 if pose != "attack" else 24
            draw.rectangle([x, 10, x + 1, 20], fill=ic_ink)
            draw.rectangle([x, 11, x, 19], fill=ic)
            draw.rectangle([x - 1, 18, x + 2, 19], fill=with_alpha((90, 60, 30)))
        elif item == "staff":
            draw.rectangle([23, 8, 24, 22], fill=ic_ink)
            draw.rectangle([23, 9, 23, 21], fill=ic)
            draw.ellipse([21, 5, 26, 10], fill=ic_ink)
            draw.ellipse([22, 6, 25, 9], fill=ic)
        elif item == "bow":
            draw.arc([22, 10, 28, 22], start=270, end=90, fill=ic_ink)
            draw.line([25, 11, 25, 21], fill=ic)
        elif item == "shield":
            draw.rectangle([6, 14, 10, 21], fill=ic_ink)
            draw.rectangle([7, 15, 9, 20], fill=ic)


def _draw_topdown_body(
    draw: ImageDraw.ImageDraw,
    primary: tuple[int, int, int],
    skin: tuple[int, int, int],
    item: str,
) -> None:
    ink = with_alpha(outline_color(primary))
    fill = with_alpha(primary)
    hi = with_alpha(light_color(primary))
    sk = with_alpha(skin)

    # Shadow/body oval-ish blocks
    draw.rectangle([8, 9, 23, 23], fill=ink)
    draw.rectangle([9, 10, 22, 22], fill=fill)
    draw.rectangle([9, 10, 14, 14], fill=hi)
    # Head marker toward facing-forward (top)
    draw.rectangle([12, 5, 19, 11], fill=with_alpha(outline_color(skin)))
    draw.rectangle([13, 6, 18, 10], fill=sk)
    if item != "none":
        ic = with_alpha(_item_color(item))
        draw.rectangle([20, 12, 27, 19], fill=with_alpha(outline_color(_item_color(item))))
        draw.rectangle([21, 13, 26, 18], fill=ic)
        draw.rectangle([21, 13, 23, 15], fill=with_alpha(light_color(_item_color(item))))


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
    primary = hex_to_rgb(primary_hex)
    skin = hex_to_rgb("#E0B090" if class_name != "skeleton" else "#D8D0C0")
    if class_name == "goblin":
        skin = hex_to_rgb("#6CB86C")
    if class_name == "skeleton":
        primary = hex_to_rgb("#C8C2B4")
        primary_hex = "#C8C2B4"

    img = blank_canvas()
    draw = ImageDraw.Draw(img)
    if view == "topdown":
        _draw_topdown_body(draw, primary, skin, item_name)
    else:
        _draw_side_body(draw, primary, skin, pose, item_name)
        # Class accents
        if class_name == "knight":
            draw.rectangle([12, 14, 19, 16], fill=with_alpha(hex_to_rgb("#C0C0C0")))
        elif class_name == "mage":
            draw.polygon([(12, 5), (19, 5), (16, 2)], fill=with_alpha(primary))
        elif class_name == "archer":
            draw.rectangle([12, 5, 19, 7], fill=with_alpha(hex_to_rgb("#6A4A2A")))
        elif class_name == "rogue":
            draw.rectangle([12, 6, 19, 9], fill=with_alpha(hex_to_rgb("#2A2A2A")))
        elif class_name == "goblin":
            draw.point((12, 8), fill=with_alpha((40, 100, 40)))
            draw.point((19, 8), fill=with_alpha((40, 100, 40)))
        elif class_name == "skeleton":
            draw.rectangle([13, 16, 18, 20], fill=with_alpha((240, 240, 240)))

    if facing == "left" and view == "side":
        img = flip_horizontal(img)

    palette = _palette(primary_hex if not class_name == "skeleton" else "#C8C2B4", "#C0C0C0")
    rgba = finalize(img, palette_hex=palette)

    # Pose / seed jitter: nudge a couple of pixels for walk/hurt (still in-bounds).
    if pose == "hurt" and seed % 2 == 0:
        rgba = rgba.copy()
        # Darken a small bruise pixel if opaque.
        if rgba[12, 16, 3] == 255:
            rgba[12, 16, :3] = (80, 30, 30)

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
