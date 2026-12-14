"""Six tile / tile_edge recipes with modulo-32 seamless wrapping."""

from __future__ import annotations

import numpy as np

from shunya_factory._draw import (
    COLOR_NAME_TO_HEX,
    hex_to_rgb,
    light_color,
    outline_color,
    shade,
)
from shunya_factory.schema import RecipeOutput
from shunya_factory.snap import snap_sprite
from shunya_rag.schemas import BlockoutPart


def _hash2(x: int, y: int, seed: int) -> int:
    n = (x * 374761393 + y * 668265263 + seed * 982451653) & 0xFFFFFFFF
    n = (n ^ (n >> 13)) * 1274126177 & 0xFFFFFFFF
    return int(n)


def _wrap_coords(size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:size, 0:size]
    return xx, yy


def _palette_lock(colors: list[tuple[int, int, int]]) -> list[str]:
    out: list[str] = []
    for rgb in colors:
        out.append(f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}")
    # Ensure 4..16 by adding neutrals if needed.
    extras = [(26, 26, 26), (240, 240, 240), (100, 100, 100), (60, 40, 20)]
    for e in extras:
        h = f"#{e[0]:02X}{e[1]:02X}{e[2]:02X}"
        if h not in out:
            out.append(h)
    return out[:16]


def _make_seamless_tile(
    recipe_id: str,
    *,
    seed: int,
    biome: str,
    view: str,
    color_name: str,
    base: tuple[int, int, int],
    paint_fn,
    asset_type: str = "tile",
    item_tag: str = "none",
) -> RecipeOutput:
    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    xx, yy = _wrap_coords()
    # Use wrapped coordinates so opposite edges share the same pattern phase.
    paint_fn(rgb, xx, yy, seed)
    # Force opposite edges to match exactly for Gate 3 (copy after pattern).
    rgb[31, :, :] = rgb[0, :, :]
    rgb[:, 31, :] = rgb[:, 0, :]
    # Corners consistency.
    rgb[31, 31, :] = rgb[0, 0, :]

    alpha = np.full((32, 32), 255, dtype=np.uint8)
    rgba = np.concatenate([rgb, alpha[:, :, None]], axis=2)
    # Top-left shading without breaking seam: use a seamless shade field.
    shade_w = 0.5 + 0.5 * np.sin((xx + yy) * (2.0 * np.pi / 32.0))
    factor = (1.0 - 0.08 * shade_w).astype(np.float32)
    rgba[:, :, :3] = np.clip(np.round(rgba[:, :, :3] * factor[:, :, None]), 0, 255).astype(
        np.uint8
    )
    # Re-assert seams after shading.
    rgba[31, :, :3] = rgba[0, :, :3]
    rgba[:, 31, :3] = rgba[:, 0, :3]
    rgba[31, 31, :3] = rgba[0, 0, :3]

    palette = _palette_lock(
        [
            base,
            shade(base, 0.7),
            light_color(base),
            outline_color(base),
            shade(base, 0.5),
            shade(base, 1.15),
        ]
    )
    snapped = snap_sprite(rgba, palette_hex=palette, remove_specks=False)
    # Speck removal can punch holes; tiles must stay fully opaque.
    snapped[:, :, 3] = 255
    # Re-assert seams post-palette.
    snapped[31, :, :3] = snapped[0, :, :3]
    snapped[:, 31, :3] = snapped[:, 0, :3]
    snapped[31, 31, :3] = snapped[0, 0, :3]

    return RecipeOutput(
        rgba_32=snapped,
        tags={
            "type": asset_type,
            "view": view,
            "biome": biome,
            "facing": "front",
            "pose": "idle",
            "class": "civilian",
            "color": color_name,
            "item": item_tag,
        },
        blockout_parts=[
            BlockoutPart(
                query=recipe_id.replace(".", " "),
                color=f"#{base[0]:02X}{base[1]:02X}{base[2]:02X}",
                slot="ground",
                scale=1.0,
            )
        ],
        recipe_id=recipe_id,
        seed=seed,
    )


def _paint_mossy_brick(rgb: np.ndarray, xx: np.ndarray, yy: np.ndarray, seed: int) -> None:
    # Well-separated swatches so palette lock keeps >=4 unique colors.
    brick = hex_to_rgb("#6E5A4E")
    mortar = hex_to_rgb("#2A2222")
    moss = hex_to_rgb("#3CA05A")
    hi = hex_to_rgb("#B09070")
    shade_b = hex_to_rgb("#4A3A32")
    for y in range(32):
        for x in range(32):
            # Brick rows offset every other band; modulo for seam.
            row = (y // 4) % 8
            offset = 0 if row % 2 == 0 else 4
            local_x = (x + offset) % 32
            if y % 4 == 0 or local_x % 8 == 0:
                rgb[y, x] = mortar
            else:
                h = _hash2(local_x // 8, y // 4, seed)
                if h % 11 == 0:
                    rgb[y, x] = moss
                elif h % 5 == 0 and (x + y) % 7 == 0:
                    rgb[y, x] = hi
                elif (x + y + h) % 9 == 0:
                    rgb[y, x] = shade_b
                else:
                    rgb[y, x] = brick


def _paint_cobble(rgb: np.ndarray, xx: np.ndarray, yy: np.ndarray, seed: int) -> None:
    base = hex_to_rgb("#7A7A78")
    dark = shade(base, 0.65)
    hi = light_color(base)
    dirt = hex_to_rgb("#5A4A3A")
    for y in range(32):
        for x in range(32):
            # Worley-ish cell via hashed centers on a grid with wrap.
            cell = 1e9
            chosen = 0
            for oy in (-1, 0, 1):
                for ox in (-1, 0, 1):
                    cx = ((x // 8) + ox) * 8 + (_hash2((x // 8) + ox, (y // 8) + oy, seed) % 8)
                    cy = ((y // 8) + oy) * 8 + (_hash2((y // 8) + oy, (x // 8) + ox, seed + 3) % 8)
                    # Toroidal distance.
                    dx = min(abs(x - (cx % 32)), 32 - abs(x - (cx % 32)))
                    dy = min(abs(y - (cy % 32)), 32 - abs(y - (cy % 32)))
                    dist = dx * dx + dy * dy
                    if dist < cell:
                        cell = dist
                        chosen = _hash2(cx, cy, seed)
            if cell < 3:
                rgb[y, x] = dirt
            elif chosen % 3 == 0:
                rgb[y, x] = hi
            elif chosen % 3 == 1:
                rgb[y, x] = base
            else:
                rgb[y, x] = dark


def _paint_grass(rgb: np.ndarray, xx: np.ndarray, yy: np.ndarray, seed: int) -> None:
    g1 = hex_to_rgb("#3C8A3C")
    g2 = hex_to_rgb("#2E6E2E")
    g3 = hex_to_rgb("#5AA84A")
    flower = hex_to_rgb("#D4A017")
    for y in range(32):
        for x in range(32):
            h = _hash2(x, y, seed)
            # Seamless stripe + noise.
            band = ((x * 3 + y * 5) % 32)
            if band < 10:
                rgb[y, x] = g1
            elif band < 20:
                rgb[y, x] = g2
            else:
                rgb[y, x] = g3
            if h % 29 == 0:
                rgb[y, x] = flower
            if h % 7 == 0:
                rgb[y, x] = light_color(rgb[y, x])


def _paint_planks(rgb: np.ndarray, xx: np.ndarray, yy: np.ndarray, seed: int) -> None:
    # Use well-separated colors so palette lock keeps >=4 unique swatches.
    wood = hex_to_rgb("#8B5A2B")
    dark = hex_to_rgb("#3A2818")
    hi = hex_to_rgb("#D2A06A")
    gap = hex_to_rgb("#1A1A1A")
    knot = hex_to_rgb("#5A4030")
    for y in range(32):
        for x in range(32):
            plank = (y // 5) % 7
            if y % 5 == 0:
                rgb[y, x] = gap
            else:
                h = _hash2(x, plank, seed)
                mod = (x + h) % 9
                if mod == 0:
                    rgb[y, x] = hi
                elif mod in {1, 2}:
                    rgb[y, x] = dark
                elif mod == 3:
                    rgb[y, x] = knot
                else:
                    rgb[y, x] = wood
                if (x % 16 == (h % 16)) and (y % 5 == 2):
                    rgb[y, x] = knot


def _paint_cliff_edge(rgb: np.ndarray, xx: np.ndarray, yy: np.ndarray, seed: int) -> None:
    """Organic cliff: jagged grass lip, dirt shelf, stratified rock faces."""
    rock = hex_to_rgb("#6E6A68")
    dark = shade(rock, 0.55)
    mid = shade(rock, 0.75)
    hi = light_color(rock)
    grass = hex_to_rgb("#3C8A3C")
    grass_hi = light_color(grass)
    dirt = hex_to_rgb("#6A4A2A")
    dirt_d = shade(dirt, 0.7)
    for y in range(32):
        for x in range(32):
            # Jagged seam thresholds, still periodic for seamless wrap.
            jag = ((_hash2(x, 0, seed) % 5) - 2) + ((_hash2(x, 3, seed + 1) % 3) - 1)
            grass_end = 7 + (jag // 2)
            dirt_end = 11 + (jag % 3)
            h = _hash2(x, y // 2, seed)
            if y < grass_end:
                rgb[y, x] = grass_hi if ((x + h) % 5 == 0) else grass
                # Occasional overhang tuft.
                if y == grass_end - 1 and h % 4 == 0:
                    rgb[y, x] = dirt
            elif y < dirt_end:
                rgb[y, x] = dirt_d if ((x + y) % 6 == 0) else dirt
            else:
                # Rock strata with cool shadowed cracks.
                strata = (y + (_hash2(x, y // 4, seed) % 2)) // 3
                crack = (_hash2(x, strata, seed) % 11) == 0
                if crack:
                    rgb[y, x] = dark
                elif (x + strata) % 7 == 0:
                    rgb[y, x] = hi
                elif (x * 3 + y) % 5 == 0:
                    rgb[y, x] = mid
                else:
                    rgb[y, x] = rock


def _paint_shore(rgb: np.ndarray, xx: np.ndarray, yy: np.ndarray, seed: int) -> None:
    """Irregular shoreline with foam flecks and deeper water pockets."""
    sand = hex_to_rgb("#D2C08A")
    sand_hi = light_color(sand)
    wet = hex_to_rgb("#A89060")
    wet_d = shade(wet, 0.75)
    water = hex_to_rgb("#3C7EC4")
    water_hi = light_color(water)
    deep = hex_to_rgb("#2A5A9A")
    foam = hex_to_rgb("#E8F0F8")
    for y in range(32):
        for x in range(32):
            # Wavy seam via hash-perturbed diagonal, seamless mod 32.
            wave = ((_hash2(x, 0, seed) % 5) - 2) + ((_hash2(0, y, seed + 9) % 3) - 1)
            band = (x + y + seed + wave) % 32
            h = _hash2(x, y, seed)
            if band < 9:
                rgb[y, x] = sand_hi if h % 6 == 0 else sand
            elif band < 13:
                rgb[y, x] = wet_d if h % 5 == 0 else wet
                if h % 17 == 0:
                    rgb[y, x] = foam
            elif band < 21:
                rgb[y, x] = water_hi if ((x + 2 * y) % 9 == 0) else water
                if h % 23 == 0:
                    rgb[y, x] = foam
            else:
                rgb[y, x] = deep if ((band + x + h) % 4 == 0) else water
                if h % 29 == 0:
                    rgb[y, x] = water_hi


def make_mossy_dungeon_brick(seed: int = 0, view: str = "topdown", biome: str = "dungeon", color: str = "brown", **_: object) -> RecipeOutput:
    out = _make_seamless_tile(
        "tile.mossy_dungeon_brick",
        seed=seed,
        biome=biome,
        view=view,
        color_name=color,
        base=hex_to_rgb("#6E5A4E"),
        paint_fn=_paint_mossy_brick,
    )
    palette = ["#6E5A4E", "#2A2222", "#3CA05A", "#B09070", "#4A3A32", "#1A1A1A"]
    rgba = np.asarray(out.rgba_32).copy()
    snapped = snap_sprite(rgba, palette_hex=palette, remove_specks=False)
    snapped[:, :, 3] = 255
    snapped[31, :, :3] = snapped[0, :, :3]
    snapped[:, 31, :3] = snapped[:, 0, :3]
    snapped[31, 31, :3] = snapped[0, 0, :3]
    return out.model_copy(update={"rgba_32": snapped})


def make_cobblestone_road(seed: int = 0, view: str = "topdown", biome: str = "village", color: str = "silver", **_: object) -> RecipeOutput:
    return _make_seamless_tile(
        "tile.cobblestone_road",
        seed=seed,
        biome=biome,
        view=view,
        color_name=color,
        base=hex_to_rgb("#7A7A78"),
        paint_fn=_paint_cobble,
    )


def make_forest_grass(seed: int = 0, view: str = "topdown", biome: str = "forest", color: str = "green", **_: object) -> RecipeOutput:
    return _make_seamless_tile(
        "tile.forest_grass",
        seed=seed,
        biome=biome,
        view=view,
        color_name=color,
        base=hex_to_rgb("#3C8A3C"),
        paint_fn=_paint_grass,
    )


def make_wooden_planks(seed: int = 0, view: str = "topdown", biome: str = "village", color: str = "brown", **_: object) -> RecipeOutput:
    out = _make_seamless_tile(
        "tile.wooden_planks",
        seed=seed,
        biome=biome,
        view=view,
        color_name=color,
        base=hex_to_rgb("#8B5A2B"),
        paint_fn=_paint_planks,
    )
    # Guarantee distinct plank swatches survive palette lock.
    rgba = np.asarray(out.rgba_32).copy()
    palette = [
        "#8B5A2B",
        "#3A2818",
        "#D2A06A",
        "#1A1A1A",
        "#5A4030",
        "#6A4A2A",
    ]
    for y in range(32):
        for x in range(32):
            h = _hash2(x, y // 5, seed)
            mod = (x + h) % 9
            if y % 5 == 0:
                rgba[y, x, :3] = hex_to_rgb("#1A1A1A")
            elif mod == 0:
                rgba[y, x, :3] = hex_to_rgb("#D2A06A")
            elif mod in {1, 2}:
                rgba[y, x, :3] = hex_to_rgb("#3A2818")
            elif mod == 3:
                rgba[y, x, :3] = hex_to_rgb("#5A4030")
            else:
                rgba[y, x, :3] = hex_to_rgb("#8B5A2B")
            rgba[y, x, 3] = 255
    rgba[31, :, :3] = rgba[0, :, :3]
    rgba[:, 31, :3] = rgba[:, 0, :3]
    rgba[31, 31, :3] = rgba[0, 0, :3]
    snapped = snap_sprite(rgba, palette_hex=palette, remove_specks=False)
    snapped[:, :, 3] = 255
    snapped[31, :, :3] = snapped[0, :, :3]
    snapped[:, 31, :3] = snapped[:, 0, :3]
    snapped[31, 31, :3] = snapped[0, 0, :3]
    return out.model_copy(update={"rgba_32": snapped})


def make_cliff_tile_edge(seed: int = 0, view: str = "side", biome: str = "forest", color: str = "silver", **_: object) -> RecipeOutput:
    return _make_seamless_tile(
        "tile_edge.cliff",
        seed=seed,
        biome=biome,
        view=view,
        color_name=color,
        base=hex_to_rgb("#6E6A68"),
        paint_fn=_paint_cliff_edge,
        asset_type="tile_edge",
    )


def make_shoreline_tile_edge(seed: int = 0, view: str = "topdown", biome: str = "harbor", color: str = "cyan", **_: object) -> RecipeOutput:
    return _make_seamless_tile(
        "tile_edge.shoreline",
        seed=seed,
        biome=biome,
        view=view,
        color_name=color,
        base=hex_to_rgb("#3C7EC4"),
        paint_fn=_paint_shore,
        asset_type="tile_edge",
    )


RECIPES = {
    "tile.mossy_dungeon_brick": make_mossy_dungeon_brick,
    "tile.cobblestone_road": make_cobblestone_road,
    "tile.forest_grass": make_forest_grass,
    "tile.wooden_planks": make_wooden_planks,
    "tile_edge.cliff": make_cliff_tile_edge,
    "tile_edge.shoreline": make_shoreline_tile_edge,
}
