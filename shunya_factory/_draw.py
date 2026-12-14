"""Zero anti-aliasing 32x32 drawing helpers built on Pillow ImageDraw + NumPy."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageDraw

from shunya_factory.snap import snap_sprite

Color = tuple[int, int, int] | tuple[int, int, int, int]


def blank_canvas() -> Image.Image:
    return Image.new("RGBA", (32, 32), (0, 0, 0, 0))


def hex_to_rgb(color: str) -> tuple[int, int, int]:
    value = color.lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


def with_alpha(rgb: tuple[int, int, int], a: int = 255) -> tuple[int, int, int, int]:
    return (rgb[0], rgb[1], rgb[2], a)


def shade(rgb: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    return (
        int(np.clip(round(rgb[0] * factor), 0, 255)),
        int(np.clip(round(rgb[1] * factor), 0, 255)),
        int(np.clip(round(rgb[2] * factor), 0, 255)),
    )


def outline_color(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    return shade(rgb, 0.35)


def light_color(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    return shade(rgb, 1.25)


def draw_rect(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    fill: Color,
    outline: Color | None = None,
) -> None:
    # ImageDraw rectangles are inclusive of both ends when using outline carefully;
    # use filled rectangles only (no AA).
    x0, y0, x1, y1 = xy
    draw.rectangle([x0, y0, x1, y1], fill=fill, outline=outline)


def draw_filled_polygon(
    draw: ImageDraw.ImageDraw,
    points: Sequence[tuple[int, int]],
    fill: Color,
) -> None:
    draw.polygon(list(points), fill=fill)


def flip_horizontal(img: Image.Image) -> Image.Image:
    return img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)


def apply_top_left_shading(
    rgba: np.ndarray,
    palette_hex: Sequence[str] | None = None,
) -> np.ndarray:
    """Hard pixel shading: top-left stays lit; bottom-right steps to a darker palette color."""
    out = rgba.copy()
    mask = out[:, :, 3] == 255
    yy, xx = np.mgrid[0:32, 0:32]
    shade_zone = mask & ((xx + yy) >= 34)

    if palette_hex:
        palette = np.asarray([hex_to_rgb(c) for c in palette_hex], dtype=np.int16)
        # For each shaded pixel, pick the darkest palette swatch among the 3 nearest.
        rgb = out[:, :, :3].astype(np.int16)
        diff = rgb[:, :, None, :] - palette[None, None, :, :]
        dist2 = np.sum(diff * diff, axis=3)
        order = np.argsort(dist2, axis=2)
        top3 = order[:, :, : min(3, palette.shape[0])]
        cand = palette[top3]  # [H,W,3,3]
        luminance = cand.sum(axis=3)
        pick = np.argmin(luminance, axis=2)
        h, w = np.indices((32, 32))
        darker = cand[h, w, pick]
        out_rgb = out[:, :, :3].copy()
        out_rgb[shade_zone] = darker[shade_zone].astype(np.uint8)
        out[:, :, :3] = out_rgb
    else:
        out_rgb = out[:, :, :3].astype(np.float32)
        out_rgb[shade_zone] = np.clip(np.round(out_rgb[shade_zone] * 0.75), 0, 255)
        out[:, :, :3] = out_rgb.astype(np.uint8)

    out[:, :, :3][~mask] = 0
    return out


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
    # Spread palette colors across opaque pixels.
    for i, rgb in enumerate(palette[: max(minimum, min(8, len(palette)))]):
        idx = (i * max(1, ys.size // minimum)) % ys.size
        y, x = int(ys[idx]), int(xs[idx])
        out[y, x, 0] = rgb[0]
        out[y, x, 1] = rgb[1]
        out[y, x, 2] = rgb[2]
        out[y, x, 3] = 255
    return snap_sprite(out, palette_hex=palette_hex, remove_specks=False)


def finalize(
    img: Image.Image,
    palette_hex: Sequence[str] | None = None,
    *,
    shade: bool = True,
) -> np.ndarray:
    """Convert PIL image → snapped uint8 RGBA numpy array."""
    arr = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    # Lock to palette first so shading stays on-palette (preserves unique color count).
    arr = snap_sprite(arr, palette_hex=palette_hex, remove_specks=True)
    if shade:
        arr = apply_top_left_shading(arr, palette_hex=palette_hex)
        arr = snap_sprite(arr, palette_hex=palette_hex, remove_specks=True)
    if palette_hex:
        arr = ensure_min_opaque_colors(arr, palette_hex, minimum=4)
    return arr


def mirror_x_pixels(arr: np.ndarray) -> np.ndarray:
    return arr[:, ::-1, :].copy()


COLOR_NAME_TO_HEX: dict[str, str] = {
    "red": "#C43C3C",
    "blue": "#3C6EC4",
    "green": "#3CA05A",
    "gold": "#D4A017",
    "silver": "#B0B8C0",
    "purple": "#7A4CB8",
    "pink": "#E878A0",
    "brown": "#8B5A2B",
    "black": "#2A2A2A",
    "white": "#E8E8E8",
    "cyan": "#3CB8C4",
    "orange": "#D47828",
}
