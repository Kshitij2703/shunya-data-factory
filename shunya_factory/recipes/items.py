"""Six item / weapon recipes."""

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


def _item_palette(*colors: str) -> list[str]:
    out: list[str] = []
    for c in colors:
        rgb = hex_to_rgb(c)
        out.append(c.upper())
        d = outline_color(rgb)
        l = light_color(rgb)
        out.append(f"#{d[0]:02X}{d[1]:02X}{d[2]:02X}")
        out.append(f"#{l[0]:02X}{l[1]:02X}{l[2]:02X}")
    # Ensure at least 4 unique after snap by adding neutrals.
    out.extend(["#1A1A1A", "#F0F0F0", "#6A4A2A", "#808080"])
    # Dedupe preserve order.
    seen: set[str] = set()
    uniq: list[str] = []
    for h in out:
        if h not in seen:
            seen.add(h)
            uniq.append(h)
    return uniq[:16]


def make_broadsword(
    seed: int = 0,
    color: str = "silver",
    view: str = "side",
    biome: str = "dungeon",
    **_: object,
) -> RecipeOutput:
    primary = hex_to_rgb(COLOR_NAME_TO_HEX.get(color, COLOR_NAME_TO_HEX["silver"]))
    img = blank_canvas()
    d = ImageDraw.Draw(img)
    ink = with_alpha(outline_color(primary))
    fill = with_alpha(primary)
    hi = with_alpha(light_color(primary))
    wood = with_alpha(hex_to_rgb("#6A4A2A"))
    wood_ink = with_alpha(outline_color(hex_to_rgb("#6A4A2A")))

    if view == "topdown":
        d.rectangle([6, 12, 25, 19], fill=ink)
        d.rectangle([7, 13, 24, 18], fill=fill)
        d.rectangle([7, 13, 12, 15], fill=hi)
        d.rectangle([13, 10, 18, 21], fill=wood_ink)
        d.rectangle([14, 11, 17, 20], fill=wood)
        d.rectangle([22, 14, 25, 17], fill=with_alpha(hex_to_rgb("#F0F0F0")))
    else:
        # Blade
        d.rectangle([12, 3, 19, 20], fill=ink)
        d.rectangle([13, 4, 18, 19], fill=fill)
        d.rectangle([13, 4, 15, 10], fill=hi)
        # Guard + grip
        d.rectangle([9, 18, 22, 22], fill=wood_ink)
        d.rectangle([10, 19, 21, 21], fill=wood)
        d.rectangle([13, 22, 18, 28], fill=wood_ink)
        d.rectangle([14, 23, 17, 27], fill=wood)
        d.point((15, 6), fill=with_alpha(hex_to_rgb("#F0F0F0")))

    palette = _item_palette(
        COLOR_NAME_TO_HEX.get(color, "#B0B8C0"),
        "#6A4A2A",
        "#C0C0C0",
    )
    rgba = finalize(img, palette_hex=palette)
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
        blockout_parts=[
            BlockoutPart(query="broadsword", color="#C0C0C0", slot="hand_right", scale=0.7)
        ],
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
    gem = hex_to_rgb(COLOR_NAME_TO_HEX.get(color, COLOR_NAME_TO_HEX["purple"]))
    wood = hex_to_rgb("#6A4A2A")
    img = blank_canvas()
    d = ImageDraw.Draw(img)
    if view == "topdown":
        d.rectangle([6, 13, 20, 18], fill=with_alpha(outline_color(wood)))
        d.rectangle([7, 14, 19, 17], fill=with_alpha(wood))
        d.rectangle([7, 14, 10, 15], fill=with_alpha(light_color(wood)))
        d.rectangle([18, 10, 27, 21], fill=with_alpha(outline_color(gem)))
        d.rectangle([19, 11, 26, 20], fill=with_alpha(gem))
        d.rectangle([20, 12, 23, 15], fill=with_alpha(light_color(gem)))
        d.point((21, 13), fill=with_alpha(hex_to_rgb("#F0F0F0")))
    else:
        d.rectangle([13, 8, 18, 28], fill=with_alpha(outline_color(wood)))
        d.rectangle([14, 9, 17, 27], fill=with_alpha(wood))
        d.rectangle([14, 9, 15, 16], fill=with_alpha(light_color(wood)))
        d.rectangle([10, 3, 21, 13], fill=with_alpha(outline_color(gem)))
        d.rectangle([11, 4, 20, 12], fill=with_alpha(gem))
        d.rectangle([12, 5, 15, 8], fill=with_alpha(light_color(gem)))
        d.point((13, 6), fill=with_alpha(hex_to_rgb("#F0F0F0")))

    palette = _item_palette(COLOR_NAME_TO_HEX.get(color, "#7A4CB8"), "#6A4A2A")
    rgba = finalize(img, palette_hex=palette)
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
            BlockoutPart(query="magic staff", color=COLOR_NAME_TO_HEX.get(color, "#7A4CB8").upper(), slot="hand_right", scale=0.75)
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
    liquid = hex_to_rgb(COLOR_NAME_TO_HEX.get(color, COLOR_NAME_TO_HEX["red"]))
    glass = hex_to_rgb("#B0D0D8")
    img = blank_canvas()
    d = ImageDraw.Draw(img)
    cork = with_alpha(hex_to_rgb("#6A4A2A"))
    if view == "topdown":
        d.rectangle([8, 8, 23, 23], fill=with_alpha(outline_color(glass)))
        d.rectangle([9, 9, 22, 22], fill=with_alpha(glass))
        d.rectangle([11, 11, 20, 20], fill=with_alpha(liquid))
        d.rectangle([12, 12, 15, 15], fill=with_alpha(light_color(liquid)))
        d.point((10, 10), fill=with_alpha(hex_to_rgb("#F0F0F0")))
    else:
        d.rectangle([12, 5, 19, 9], fill=with_alpha(outline_color(hex_to_rgb("#6A4A2A"))))
        d.rectangle([13, 6, 18, 8], fill=cork)
        d.rectangle([9, 9, 22, 26], fill=with_alpha(outline_color(glass)))
        d.rectangle([10, 10, 21, 25], fill=with_alpha(glass))
        d.rectangle([10, 14, 21, 25], fill=with_alpha(liquid))
        d.rectangle([10, 10, 14, 13], fill=with_alpha(light_color(glass)))
        d.point((12, 12), fill=with_alpha(hex_to_rgb("#F0F0F0")))

    palette = _item_palette(COLOR_NAME_TO_HEX.get(color, "#C43C3C"), "#B0D0D8", "#6A4A2A")
    rgba = finalize(img, palette_hex=palette)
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
            BlockoutPart(query="potion bottle", color=COLOR_NAME_TO_HEX.get(color, "#C43C3C").upper(), slot="hand_left", scale=0.5)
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
    wood = hex_to_rgb(COLOR_NAME_TO_HEX.get(color, COLOR_NAME_TO_HEX["brown"]))
    gold = hex_to_rgb(COLOR_NAME_TO_HEX["gold"])
    img = blank_canvas()
    d = ImageDraw.Draw(img)
    if view == "topdown":
        d.rectangle([8, 10, 23, 21], fill=with_alpha(outline_color(wood)))
        d.rectangle([9, 11, 22, 20], fill=with_alpha(wood))
        d.rectangle([9, 11, 12, 13], fill=with_alpha(light_color(wood)))
        d.rectangle([14, 14, 17, 17], fill=with_alpha(outline_color(gold)))
        d.rectangle([15, 15, 16, 16], fill=with_alpha(gold))
    else:
        d.rectangle([7, 14, 24, 25], fill=with_alpha(outline_color(wood)))
        d.rectangle([8, 15, 23, 24], fill=with_alpha(wood))
        d.rectangle([8, 15, 12, 17], fill=with_alpha(light_color(wood)))
        lid_y1 = 13 if pose != "open" else 8
        d.rectangle([7, lid_y1, 24, 15], fill=with_alpha(outline_color(wood)))
        d.rectangle([8, lid_y1 + 1, 23, 14], fill=with_alpha(shade(wood, 0.85)))
        d.rectangle([14, 17, 17, 20], fill=with_alpha(outline_color(gold)))
        d.rectangle([15, 18, 16, 19], fill=with_alpha(gold))
        if pose == "open":
            d.rectangle([9, 15, 22, 18], fill=with_alpha(gold))

    palette = _item_palette(COLOR_NAME_TO_HEX.get(color, "#8B5A2B"), "#D4A017")
    rgba = finalize(img, palette_hex=palette)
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
        blockout_parts=[
            BlockoutPart(query="treasure chest", color="#8B5A2B", slot="ground", scale=0.8)
        ],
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
    metal = hex_to_rgb(COLOR_NAME_TO_HEX.get(color, COLOR_NAME_TO_HEX["gold"]))
    img = blank_canvas()
    d = ImageDraw.Draw(img)
    ink = with_alpha(outline_color(metal))
    fill = with_alpha(metal)
    hi = with_alpha(light_color(metal))
    wood = with_alpha(hex_to_rgb("#6A4A2A"))
    white = with_alpha(hex_to_rgb("#F0F0F0"))
    if view == "topdown":
        d.rectangle([6, 10, 17, 21], fill=ink)
        d.rectangle([7, 11, 16, 20], fill=fill)
        d.rectangle([9, 13, 14, 18], fill=(0, 0, 0, 0))
        d.rectangle([14, 13, 26, 18], fill=ink)
        d.rectangle([15, 14, 25, 17], fill=fill)
        d.rectangle([15, 14, 18, 15], fill=hi)
        d.rectangle([22, 18, 25, 22], fill=wood)
        d.point((8, 12), fill=white)
    else:
        d.rectangle([6, 6, 18, 18], fill=ink)
        d.rectangle([7, 7, 17, 17], fill=fill)
        d.rectangle([9, 9, 15, 15], fill=(0, 0, 0, 0))
        d.rectangle([15, 10, 26, 15], fill=ink)
        d.rectangle([16, 11, 25, 14], fill=fill)
        d.rectangle([16, 11, 19, 12], fill=hi)
        d.rectangle([21, 15, 25, 22], fill=ink)
        d.rectangle([22, 15, 24, 21], fill=fill)
        d.rectangle([22, 18, 24, 19], fill=wood)
        d.point((8, 8), fill=white)

    palette = _item_palette(
        COLOR_NAME_TO_HEX.get(color, "#D4A017"),
        "#6A4A2A",
        "#F0F0F0",
        "#808080",
    )
    rgba = finalize(img, palette_hex=palette)
    # Ensure bow hole is transparent (premultiplied).
    if view == "side":
        rgba[9:15, 9:15, :] = 0
    else:
        rgba[13:18, 9:14, :] = 0
    from shunya_factory._draw import ensure_min_opaque_colors
    from shunya_factory.snap import snap_sprite

    rgba = snap_sprite(rgba, palette_hex=palette, remove_specks=True)
    rgba = ensure_min_opaque_colors(rgba, palette, minimum=4)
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
    paper = hex_to_rgb(COLOR_NAME_TO_HEX.get(color, COLOR_NAME_TO_HEX["white"]))
    ink_c = hex_to_rgb("#2A2A2A")
    ribbon = hex_to_rgb(COLOR_NAME_TO_HEX["red"])
    img = blank_canvas()
    d = ImageDraw.Draw(img)
    if view == "topdown":
        d.rectangle([7, 9, 24, 22], fill=with_alpha(outline_color(paper)))
        d.rectangle([8, 10, 23, 21], fill=with_alpha(paper))
        d.rectangle([8, 10, 12, 13], fill=with_alpha(light_color(paper)))
        d.rectangle([10, 13, 21, 14], fill=with_alpha(ink_c))
        d.rectangle([10, 16, 18, 17], fill=with_alpha(ink_c))
        d.rectangle([14, 18, 17, 20], fill=with_alpha(ribbon))
    else:
        d.rectangle([8, 6, 23, 26], fill=with_alpha(outline_color(paper)))
        d.rectangle([9, 7, 22, 25], fill=with_alpha(paper))
        d.rectangle([9, 7, 13, 12], fill=with_alpha(light_color(paper)))
        d.rectangle([11, 12, 20, 13], fill=with_alpha(ink_c))
        d.rectangle([11, 16, 18, 17], fill=with_alpha(ink_c))
        d.rectangle([11, 20, 16, 21], fill=with_alpha(ink_c))
        d.rectangle([13, 4, 18, 8], fill=with_alpha(outline_color(ribbon)))
        d.rectangle([14, 5, 17, 7], fill=with_alpha(ribbon))

    palette = _item_palette(
        COLOR_NAME_TO_HEX.get(color, "#E8E8E8"),
        "#2A2A2A",
        "#C43C3C",
    )
    rgba = finalize(img, palette_hex=palette)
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
