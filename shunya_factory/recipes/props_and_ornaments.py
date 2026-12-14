"""Six prop / ornament / fx recipes."""

from __future__ import annotations

from PIL import ImageDraw

from shunya_factory._draw import (
    COLOR_NAME_TO_HEX,
    blank_canvas,
    finalize,
    hex_to_rgb,
    light_color,
    outline_color,
    shade,
    with_alpha,
)
from shunya_factory.schema import RecipeOutput
from shunya_rag.schemas import BlockoutPart


def _prop_palette(*hexes: str) -> list[str]:
    out: list[str] = []
    for h in hexes:
        rgb = hex_to_rgb(h)
        out.append(h.upper())
        d = outline_color(rgb)
        l = light_color(rgb)
        out.append(f"#{d[0]:02X}{d[1]:02X}{d[2]:02X}")
        out.append(f"#{l[0]:02X}{l[1]:02X}{l[2]:02X}")
    out.extend(["#1A1A1A", "#F0F0F0", "#6A4A2A", "#808080"])
    seen: set[str] = set()
    uniq: list[str] = []
    for item in out:
        if item not in seen:
            seen.add(item)
            uniq.append(item)
    return uniq[:16]


def make_pine_tree(
    seed: int = 0,
    color: str = "green",
    view: str = "side",
    biome: str = "forest",
    **_: object,
) -> RecipeOutput:
    leaf = hex_to_rgb(COLOR_NAME_TO_HEX.get(color, COLOR_NAME_TO_HEX["green"]))
    trunk = hex_to_rgb("#6A4A2A")
    img = blank_canvas()
    d = ImageDraw.Draw(img)
    if view == "topdown":
        d.rectangle([7, 7, 24, 24], fill=with_alpha(outline_color(leaf)))
        d.rectangle([8, 8, 23, 23], fill=with_alpha(leaf))
        d.rectangle([8, 8, 12, 12], fill=with_alpha(light_color(leaf)))
        d.rectangle([13, 13, 18, 18], fill=with_alpha(outline_color(trunk)))
        d.rectangle([14, 14, 17, 17], fill=with_alpha(trunk))
        d.point((10, 10), fill=with_alpha(hex_to_rgb("#F0F0F0")))
    else:
        d.rectangle([13, 20, 18, 28], fill=with_alpha(outline_color(trunk)))
        d.rectangle([14, 21, 17, 27], fill=with_alpha(trunk))
        d.rectangle([14, 21, 15, 24], fill=with_alpha(light_color(trunk)))
        for top, bot, x0, x1 in [(4, 14, 9, 22), (9, 19, 7, 24), (14, 24, 8, 23)]:
            d.polygon([(16, top), (x1, bot), (x0, bot)], fill=with_alpha(outline_color(leaf)))
            d.polygon([(16, top + 1), (x1 - 1, bot - 1), (x0 + 1, bot - 1)], fill=with_alpha(leaf))
        d.rectangle([12, 8, 15, 11], fill=with_alpha(light_color(leaf)))
        d.point((13, 9), fill=with_alpha(hex_to_rgb("#F0F0F0")))

    palette = _prop_palette(COLOR_NAME_TO_HEX.get(color, "#3CA05A"), "#6A4A2A", "#F0F0F0")
    rgba = finalize(img, palette_hex=palette)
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
    flame = hex_to_rgb(COLOR_NAME_TO_HEX.get(color, COLOR_NAME_TO_HEX["orange"]))
    wood = hex_to_rgb("#6A4A2A")
    metal = hex_to_rgb("#808080")
    img = blank_canvas()
    d = ImageDraw.Draw(img)
    if view == "topdown":
        d.rectangle([9, 9, 22, 22], fill=with_alpha(outline_color(metal)))
        d.rectangle([10, 10, 21, 21], fill=with_alpha(metal))
        d.rectangle([12, 12, 19, 19], fill=with_alpha(outline_color(flame)))
        d.rectangle([13, 13, 18, 18], fill=with_alpha(flame))
        d.rectangle([14, 14, 16, 16], fill=with_alpha(light_color(flame)))
        d.point((14, 14), fill=with_alpha(hex_to_rgb("#D4A017")))
    else:
        d.rectangle([13, 15, 18, 28], fill=with_alpha(outline_color(wood)))
        d.rectangle([14, 16, 17, 27], fill=with_alpha(wood))
        d.rectangle([14, 16, 15, 20], fill=with_alpha(light_color(wood)))
        d.rectangle([10, 13, 21, 18], fill=with_alpha(outline_color(metal)))
        d.rectangle([11, 14, 20, 17], fill=with_alpha(metal))
        d.polygon([(15, 3), (22, 14), (9, 14)], fill=with_alpha(outline_color(flame)))
        d.polygon([(15, 5), (20, 13), (11, 13)], fill=with_alpha(flame))
        d.rectangle([13, 7, 16, 10], fill=with_alpha(hex_to_rgb("#D4A017")))
        d.point((14, 8), fill=with_alpha(hex_to_rgb("#F0F0F0")))

    palette = _prop_palette(COLOR_NAME_TO_HEX.get(color, "#D47828"), "#6A4A2A", "#808080", "#D4A017")
    rgba = finalize(img, palette_hex=palette)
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
    wood = hex_to_rgb(COLOR_NAME_TO_HEX.get(color, COLOR_NAME_TO_HEX["brown"]))
    band = hex_to_rgb("#808080")
    img = blank_canvas()
    d = ImageDraw.Draw(img)
    if view == "topdown":
        d.ellipse([8, 8, 23, 23], fill=with_alpha(outline_color(wood)))
        d.ellipse([9, 9, 22, 22], fill=with_alpha(wood))
        d.ellipse([12, 12, 19, 19], fill=with_alpha(outline_color(band)))
        d.ellipse([13, 13, 18, 18], fill=with_alpha(shade(wood, 0.8)))
        d.point((11, 11), fill=with_alpha(light_color(wood)))
    else:
        d.rectangle([9, 10, 22, 25], fill=with_alpha(outline_color(wood)))
        d.rectangle([10, 11, 21, 24], fill=with_alpha(wood))
        d.rectangle([10, 11, 13, 14], fill=with_alpha(light_color(wood)))
        for y in (13, 18, 22):
            d.rectangle([9, y, 22, y + 1], fill=with_alpha(outline_color(band)))
            d.rectangle([10, y, 21, y], fill=with_alpha(band))

    palette = _prop_palette(COLOR_NAME_TO_HEX.get(color, "#8B5A2B"), "#808080")
    rgba = finalize(img, palette_hex=palette)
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
    stone = hex_to_rgb(COLOR_NAME_TO_HEX.get(color, COLOR_NAME_TO_HEX["silver"]))
    img = blank_canvas()
    d = ImageDraw.Draw(img)
    moss = hex_to_rgb("#3CA05A")
    if view == "topdown":
        d.rectangle([8, 9, 23, 22], fill=with_alpha(outline_color(stone)))
        d.rectangle([9, 10, 22, 21], fill=with_alpha(stone))
        d.rectangle([9, 10, 13, 13], fill=with_alpha(light_color(stone)))
        d.rectangle([14, 14, 17, 15], fill=with_alpha(hex_to_rgb("#2A2A2A")))
        d.point((11, 11), fill=with_alpha(moss))
    else:
        d.rectangle([9, 7, 22, 24], fill=with_alpha(outline_color(stone)))
        d.rectangle([10, 8, 21, 23], fill=with_alpha(stone))
        d.rectangle([10, 8, 14, 12], fill=with_alpha(light_color(stone)))
        d.rectangle([10, 5, 21, 9], fill=with_alpha(stone))
        d.rectangle([12, 13, 19, 14], fill=with_alpha(hex_to_rgb("#2A2A2A")))
        d.rectangle([13, 17, 18, 18], fill=with_alpha(hex_to_rgb("#2A2A2A")))
        d.rectangle([8, 23, 23, 28], fill=with_alpha(outline_color(hex_to_rgb("#6A4A2A"))))
        d.rectangle([9, 24, 22, 27], fill=with_alpha(hex_to_rgb("#6A4A2A")))
        d.point((12, 10), fill=with_alpha(moss))

    palette = _prop_palette(
        COLOR_NAME_TO_HEX.get(color, "#B0B8C0"),
        "#6A4A2A",
        "#2A2A2A",
        "#3CA05A",
    )
    rgba = finalize(img, palette_hex=palette)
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
    gold = hex_to_rgb(COLOR_NAME_TO_HEX.get(color, COLOR_NAME_TO_HEX["gold"]))
    img = blank_canvas()
    d = ImageDraw.Draw(img)
    ink = with_alpha(outline_color(gold))
    fill = with_alpha(gold)
    hi = with_alpha(light_color(gold))
    # Outer frame
    d.rectangle([4, 4, 27, 27], fill=ink)
    d.rectangle([5, 5, 26, 26], fill=fill)
    # Hollow center
    d.rectangle([8, 8, 23, 23], fill=(0, 0, 0, 0))
    # Corner ornaments
    for x, y in [(5, 5), (24, 5), (5, 24), (24, 24)]:
        d.rectangle([x, y, x + 2, y + 2], fill=hi)
    d.rectangle([5, 5, 7, 6], fill=hi)

    palette = _prop_palette(
        COLOR_NAME_TO_HEX.get(color, "#D4A017"),
        "#6A4A2A",
        "#F0F0F0",
        "#8B5A2B",
    )
    rgba = finalize(img, palette_hex=palette)
    # Re-clear center after shading/snap, then re-assert color cardinality.
    rgba[9:23, 9:23, :] = 0
    from shunya_factory._draw import ensure_min_opaque_colors
    from shunya_factory.snap import snap_sprite

    rgba = snap_sprite(rgba, palette_hex=palette, remove_specks=True)
    rgba = ensure_min_opaque_colors(rgba, palette, minimum=4)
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
    core = hex_to_rgb(COLOR_NAME_TO_HEX.get(color, COLOR_NAME_TO_HEX["orange"]))
    hot = hex_to_rgb("#D4A017")
    white = hex_to_rgb("#F0F0F0")
    img = blank_canvas()
    d = ImageDraw.Draw(img)
    d.ellipse([8, 8, 23, 23], fill=with_alpha(outline_color(core)))
    d.ellipse([9, 9, 22, 22], fill=with_alpha(core))
    d.ellipse([12, 11, 19, 18], fill=with_alpha(hot))
    d.ellipse([14, 13, 17, 16], fill=with_alpha(white))
    # Sparks
    for x, y in [(7, 10), (24, 14), (11, 7), (20, 24), (6, 18)]:
        if 1 <= x < 31 and 1 <= y < 31:
            d.point((x, y), fill=with_alpha(hot if (x + y + seed) % 2 == 0 else core))
    if view == "topdown":
        d.point((10, 10), fill=with_alpha(white))

    palette = _prop_palette(COLOR_NAME_TO_HEX.get(color, "#D47828"), "#D4A017", "#F0F0F0", "#C43C3C")
    rgba = finalize(img, palette_hex=palette)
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
