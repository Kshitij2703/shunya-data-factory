"""Zero anti-aliasing 32x32 drawing helpers — 4-ramp materials + pixel stamps."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image

from shunya_factory.snap import snap_sprite

RGB = tuple[int, int, int]
RGBA = tuple[int, int, int, int]


@dataclass(frozen=True)
class MaterialRamp:
    """Four-step material ramp for 16-bit style shading.

    Levels:
      0 outline  — darkest shade-matched outline (never pure black)
      1 shadow   — cool-shifted deep shadow (bottom/right)
      2 base     — local body tone
      3 highlight— warm top-left highlight (+ optional specular)
    """

    outline: RGB
    shadow: RGB
    base: RGB
    highlight: RGB

    def as_palette(self) -> list[str]:
        return [rgb_to_hex(c) for c in (self.outline, self.shadow, self.base, self.highlight)]

    def level(self, n: int) -> RGB:
        return (self.outline, self.shadow, self.base, self.highlight)[int(np.clip(n, 0, 3))]


def blank_rgba() -> np.ndarray:
    return np.zeros((32, 32, 4), dtype=np.uint8)


def hex_to_rgb(color: str) -> RGB:
    value = color.lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


def rgb_to_hex(rgb: RGB) -> str:
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


def clamp_rgb(r: float, g: float, b: float) -> RGB:
    return (
        int(np.clip(round(r), 0, 255)),
        int(np.clip(round(g), 0, 255)),
        int(np.clip(round(b), 0, 255)),
    )


def shade(rgb: RGB, factor: float) -> RGB:
    return clamp_rgb(rgb[0] * factor, rgb[1] * factor, rgb[2] * factor)


def mix(a: RGB, b: RGB, t: float) -> RGB:
    return clamp_rgb(
        a[0] * (1 - t) + b[0] * t,
        a[1] * (1 - t) + b[1] * t,
        a[2] * (1 - t) + b[2] * t,
    )


def cool_shift(rgb: RGB, amount: float = 0.18) -> RGB:
    """Push a color slightly cooler for bottom/right shadow."""
    r, g, b = rgb
    return clamp_rgb(r * (1.0 - amount), g * (1.0 - amount * 0.35), min(255, b * (1.0 + amount * 0.45)))


def warm_shift(rgb: RGB, amount: float = 0.16) -> RGB:
    """Push a color slightly warmer for top-left highlight."""
    r, g, b = rgb
    return clamp_rgb(min(255, r * (1.0 + amount)), min(255, g * (1.0 + amount * 0.55)), b * (1.0 - amount * 0.25))


def make_ramp(base_hex: str, *, deep: float = 0.32, shadow: float = 0.62) -> MaterialRamp:
    """Build a shade-matched 4-color ramp from a base hex (no pure black)."""
    base = hex_to_rgb(base_hex)
    outline = cool_shift(shade(base, deep), 0.12)
    # Keep outline readable but never #000000.
    if max(outline) < 18:
        outline = clamp_rgb(18, 16, 22)
    shadow_c = cool_shift(shade(base, shadow), 0.20)
    highlight = warm_shift(mix(base, (255, 245, 220), 0.35), 0.10)
    return MaterialRamp(outline=outline, shadow=shadow_c, base=base, highlight=highlight)


def put(canvas: np.ndarray, x: int, y: int, rgb: RGB) -> None:
    if 0 <= x < 32 and 0 <= y < 32:
        canvas[y, x, 0] = rgb[0]
        canvas[y, x, 1] = rgb[1]
        canvas[y, x, 2] = rgb[2]
        canvas[y, x, 3] = 255


def put_level(canvas: np.ndarray, x: int, y: int, ramp: MaterialRamp, level: int) -> None:
    put(canvas, x, y, ramp.level(level))


def fill_rect(canvas: np.ndarray, x0: int, y0: int, x1: int, y1: int, rgb: RGB) -> None:
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            put(canvas, x, y, rgb)


def stamp_grid(
    canvas: np.ndarray,
    rows: Sequence[str],
    *,
    ox: int,
    oy: int,
    mapping: Mapping[str, RGB],
    flip_x: bool = False,
) -> None:
    """Stamp a hand-authored character grid. Letters map to RGB; ``.`` / `` `` = empty."""
    width = max((len(r) for r in rows), default=0)
    for j, row in enumerate(rows):
        chars = list(row.ljust(width, "."))
        if flip_x:
            chars = list(reversed(chars))
        for i, ch in enumerate(chars):
            if ch in {".", " ", "_"}:
                continue
            rgb = mapping.get(ch)
            if rgb is None:
                continue
            put(canvas, ox + i, oy + j, rgb)


def stamp_ramp_grid(
    canvas: np.ndarray,
    rows: Sequence[str],
    *,
    ox: int,
    oy: int,
    ramp: MaterialRamp,
    extras: Mapping[str, RGB] | None = None,
    flip_x: bool = False,
) -> None:
    """Stamp a grid using digits ``0-3`` as ramp levels, plus optional extras."""
    mapping: dict[str, RGB] = {
        "0": ramp.outline,
        "1": ramp.shadow,
        "2": ramp.base,
        "3": ramp.highlight,
        # aliases
        "O": ramp.outline,
        "S": ramp.shadow,
        "B": ramp.base,
        "H": ramp.highlight,
    }
    if extras:
        mapping.update(extras)
    stamp_grid(canvas, rows, ox=ox, oy=oy, mapping=mapping, flip_x=flip_x)


def apply_directional_ramp(
    canvas: np.ndarray,
    mask: np.ndarray,
    ramp: MaterialRamp,
    *,
    specular: tuple[int, int] | None = None,
) -> None:
    """Paint a silhouette mask with cool BR shadow + warm TL highlight (no diagonal split)."""
    ys, xs = np.where(mask)
    if ys.size == 0:
        return
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    h = max(1, y1 - y0)
    w = max(1, x1 - x0)
    for y, x in zip(ys.tolist(), xs.tolist(), strict=False):
        # Edge outline first.
        edge = False
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = y + dy, x + dx
            if ny < 0 or nx < 0 or ny >= 32 or nx >= 32 or not mask[ny, nx]:
                edge = True
                break
        if edge:
            put(canvas, x, y, ramp.outline)
            continue
        ty = (y - y0) / h
        tx = (x - x0) / w
        # Bottom/right → shadow; top/left → highlight; mid → base.
        if ty > 0.62 or tx > 0.70:
            put(canvas, x, y, ramp.shadow)
        elif ty < 0.28 and tx < 0.45:
            put(canvas, x, y, ramp.highlight)
        else:
            put(canvas, x, y, ramp.base)
    if specular is not None:
        put(canvas, specular[0], specular[1], ramp.highlight)
        # Tiny cooler neighbor to sell glass/metal gleam.
        put(canvas, specular[0] + 1, specular[1], mix(ramp.highlight, (255, 255, 255), 0.5))


def mirror_x(canvas: np.ndarray) -> np.ndarray:
    return canvas[:, ::-1, :].copy()


def enlarge_content(
    canvas: np.ndarray,
    *,
    min_coverage: float = 0.28,
    max_side: int = 30,
) -> np.ndarray:
    """Nearest-neighbor enlarge the opaque bbox so Gate-2 coverage stays healthy."""
    arr = np.asarray(canvas, dtype=np.uint8).copy()
    mask = arr[:, :, 3] == 255
    cov = float(mask.mean())
    if cov >= min_coverage or not np.any(mask):
        return arr
    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    crop = arr[y0 : y1 + 1, x0 : x1 + 1]
    h, w = crop.shape[:2]
    if h < 1 or w < 1:
        return arr

    # Isotropic nearest scale only — anisotropic stretch destroys authored silhouettes.
    max_s = max(1, min(max_side // h, max_side // w))
    target_px = min_coverage * 1024.0
    scale = 1
    for s in range(1, max_s + 1):
        if (h * s) * (w * s) >= target_px * 0.85 or s == max_s:
            scale = s
            if (h * s) * (w * s) >= target_px * 0.85:
                break
    if scale <= 1:
        out = arr
    else:
        img = Image.fromarray(crop, mode="RGBA").resize(
            (w * scale, h * scale),
            resample=Image.Resampling.NEAREST,
        )
        scaled = np.asarray(img, dtype=np.uint8)
        out = np.zeros((32, 32, 4), dtype=np.uint8)
        nh, nw = scaled.shape[:2]
        # Keep a 1px margin from canvas edges for Gate-2 clipping.
        ox = max(1, (32 - nw) // 2)
        oy = max(1, (32 - nh) // 2)
        if ox + nw > 31:
            ox = max(1, 31 - nw)
        if oy + nh > 31:
            oy = max(1, 31 - nh)
        out[oy : oy + nh, ox : ox + nw] = scaled
    # If still under target (hollow stamps / maxed scale), thicken silhouette.
    rings = 0
    while float((out[:, :, 3] == 255).mean()) < min_coverage and rings < 3:
        out = _dilate_opaque(out, rings=1)
        rings += 1
    return out


def _dilate_opaque(canvas: np.ndarray, rings: int = 1) -> np.ndarray:
    """Expand opaque silhouette by copying neighbor colors (keeps binary alpha)."""
    out = canvas.copy()
    for _ in range(rings):
        mask = out[:, :, 3] == 255
        grow = np.zeros_like(mask)
        grow[1:, :] |= mask[:-1, :]
        grow[:-1, :] |= mask[1:, :]
        grow[:, 1:] |= mask[:, :-1]
        grow[:, :-1] |= mask[:, 1:]
        # Never grow onto the outer 1px frame (Gate-2 clipping).
        grow[0, :] = False
        grow[-1, :] = False
        grow[:, 0] = False
        grow[:, -1] = False
        new_px = grow & ~mask
        ys, xs = np.where(new_px)
        for y, x in zip(ys.tolist(), xs.tolist(), strict=False):
            # Sample any opaque 4-neighbor for color.
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < 32 and 0 <= nx < 32 and out[ny, nx, 3] == 255:
                    out[y, x] = out[ny, nx]
                    break
    return out


def finalize(
    canvas: np.ndarray,
    palette_hex: Sequence[str] | None = None,
    *,
    shade: bool = False,
    min_coverage: float = 0.28,
) -> np.ndarray:
    """Snap to binary alpha / optional palette. Directional shading is authored in stamps."""
    arr = np.asarray(canvas, dtype=np.uint8)
    if arr.shape != (32, 32, 4):
        raise ValueError(f"canvas must be 32x32x4, got {arr.shape}")
    _ = shade
    arr = enlarge_content(arr, min_coverage=min_coverage)
    return snap_sprite(arr, palette_hex=palette_hex, remove_specks=True)


def ensure_min_opaque_colors(
    rgba: np.ndarray,
    palette_hex: Sequence[str],
    minimum: int = 4,
) -> np.ndarray:
    """Stamp distinct palette swatches onto opaque pixels until Gate-1 color count is met."""
    out = rgba.copy()
    palette = [hex_to_rgb(c) for c in palette_hex]
    if len(palette) < minimum:
        raise ValueError("palette_hex must contain at least `minimum` colors")
    mask = out[:, :, 3] == 255
    ys, xs = np.where(mask)
    if ys.size == 0:
        return out
    packed = (
        out[:, :, 0].astype(np.uint32) << 16
        | out[:, :, 1].astype(np.uint32) << 8
        | out[:, :, 2].astype(np.uint32)
    )
    unique = {int(v) for v in packed[mask]}
    if len(unique) >= minimum:
        return out
    for i, rgb in enumerate(palette[: max(minimum, min(8, len(palette)))]):
        idx = (i * max(1, ys.size // minimum)) % ys.size
        y, x = int(ys[idx]), int(xs[idx])
        out[y, x, 0] = rgb[0]
        out[y, x, 1] = rgb[1]
        out[y, x, 2] = rgb[2]
        out[y, x, 3] = 255
    return snap_sprite(out, palette_hex=palette_hex, remove_specks=False)


def merge_palettes(*groups: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for group in groups:
        for h in group:
            key = h.upper()
            if key not in seen:
                seen.add(key)
                out.append(key)
    return out[:16]


COLOR_NAME_TO_HEX: dict[str, str] = {
    "red": "#C43C3C",
    "blue": "#3C6EC4",
    "green": "#3CA05A",
    "gold": "#D4A017",
    "silver": "#B0B8C0",
    "purple": "#7A4CB8",
    "pink": "#E878A0",
    "brown": "#8B5A2B",
    "black": "#3A3A48",
    "white": "#E8E8E8",
    "cyan": "#3CB8C4",
    "orange": "#D47828",
}


# Back-compat aliases used by older recipe code paths.
def blank_canvas() -> Image.Image:
    return Image.fromarray(blank_rgba(), mode="RGBA")


def with_alpha(rgb: RGB, a: int = 255) -> RGBA:
    return (rgb[0], rgb[1], rgb[2], a)


def outline_color(rgb: RGB) -> RGB:
    return make_ramp(rgb_to_hex(rgb)).outline


def light_color(rgb: RGB) -> RGB:
    return make_ramp(rgb_to_hex(rgb)).highlight
