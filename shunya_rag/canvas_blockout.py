"""32x32 blockout composition and rough-blob guide generation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image

from shunya_rag.index import SPRITE_SIZE, EncodeFn, IconRAGIndex
from shunya_rag.schemas import BlockoutPart, BlockoutSlot

# Normalized (cx, cy) centers on a 32x32 canvas, in [0, 1].
SLOT_ANCHORS: dict[BlockoutSlot, tuple[float, float]] = {
    "center": (0.50, 0.50),
    "head": (0.50, 0.22),
    "body": (0.50, 0.55),
    "hand_left": (0.22, 0.55),
    "hand_right": (0.78, 0.55),
    "back": (0.50, 0.42),
    "ground": (0.50, 0.82),
    "top_left": (0.22, 0.22),
    "top_right": (0.78, 0.22),
}


def _hex_to_rgb01(color: str) -> tuple[float, float, float]:
    value = color.lstrip("#")
    r = int(value[0:2], 16) / 255.0
    g = int(value[2:4], 16) / 255.0
    b = int(value[4:6], 16) / 255.0
    return r, g, b


def _as_float_rgba(rgba: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgba)
    if arr.shape != (SPRITE_SIZE, SPRITE_SIZE, 4):
        raise ValueError(f"rgba must be [{SPRITE_SIZE}, {SPRITE_SIZE}, 4], got {arr.shape}")
    if np.issubdtype(arr.dtype, np.integer):
        return (arr.astype(np.float32) / 255.0).clip(0.0, 1.0)
    return arr.astype(np.float32).clip(0.0, 1.0)


def degrade_to_rough_blob(rgba: np.ndarray, grid_size: int = 7) -> np.ndarray:
    """BOX-downsample → NEAREST-upsample → RGB quantize → hard alpha.

    Matches the 8-channel ``[noisy_x_t, guide_rgba]`` U-DiT training distribution:
    RGB quantized to thirds, alpha binary after ``> 0.25`` threshold.
    """
    if grid_size < 1:
        raise ValueError("grid_size must be >= 1")
    src = _as_float_rgba(rgba)

    # Premultiplied-friendly BOX downsample via PIL (float → uint8 → float).
    src_u8 = (np.round(src * 255.0).clip(0, 255)).astype(np.uint8)
    small = Image.fromarray(src_u8, mode="RGBA").resize(
        (grid_size, grid_size),
        resample=Image.Resampling.BOX,
    )
    up = small.resize(
        (SPRITE_SIZE, SPRITE_SIZE),
        resample=Image.Resampling.NEAREST,
    )
    out = np.asarray(up, dtype=np.float32) / 255.0

    rgb = np.round(out[:, :, :3] * 3.0) / 3.0
    alpha = (out[:, :, 3] > 0.25).astype(np.float32)
    # Keep premultiplied convention: RGB gated by binary alpha.
    rgb = rgb * alpha[:, :, None]
    guide = np.concatenate([rgb, alpha[:, :, None]], axis=2).astype(np.float32)
    return guide


def _place_mask(
    canvas: np.ndarray,
    mask: np.ndarray,
    color: str,
    slot: BlockoutSlot,
    scale: float,
    offset_xy: tuple[int, int],
) -> None:
    """Alpha-composite a tinted, scaled mask onto ``canvas`` in-place (float RGBA)."""
    binary = (np.asarray(mask) > 0).astype(np.uint8) * 255
    if binary.shape != (SPRITE_SIZE, SPRITE_SIZE):
        raise ValueError(f"mask must be {SPRITE_SIZE}x{SPRITE_SIZE}")

    side = max(1, int(round(SPRITE_SIZE * float(scale))))
    scaled = Image.fromarray(binary, mode="L").resize(
        (side, side),
        resample=Image.Resampling.NEAREST,
    )
    scaled_arr = np.asarray(scaled, dtype=np.uint8)

    cx_n, cy_n = SLOT_ANCHORS[slot]
    cx = int(round(cx_n * (SPRITE_SIZE - 1))) + int(offset_xy[0])
    cy = int(round(cy_n * (SPRITE_SIZE - 1))) + int(offset_xy[1])
    x0 = cx - side // 2
    y0 = cy - side // 2

    r, g, b = _hex_to_rgb01(color)
    for y in range(side):
        yy = y0 + y
        if yy < 0 or yy >= SPRITE_SIZE:
            continue
        for x in range(side):
            xx = x0 + x
            if xx < 0 or xx >= SPRITE_SIZE:
                continue
            if scaled_arr[y, x] == 0:
                continue
            # Source-over with opaque sprite pixels (premultiplied uint path → float).
            src_a = 1.0
            dst_a = float(canvas[yy, xx, 3])
            out_a = src_a + dst_a * (1.0 - src_a)
            if out_a <= 0:
                continue
            canvas[yy, xx, 0] = (r * src_a + canvas[yy, xx, 0] * (1.0 - src_a))
            canvas[yy, xx, 1] = (g * src_a + canvas[yy, xx, 1] * (1.0 - src_a))
            canvas[yy, xx, 2] = (b * src_a + canvas[yy, xx, 2] * (1.0 - src_a))
            canvas[yy, xx, 3] = out_a


def compose_blockout(
    parts: Sequence[BlockoutPart],
    rag_index: IconRAGIndex,
    encode_fn: EncodeFn,
    grid_size: int = 7,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Compose clean + guide RGBA blockouts and return matched icon names."""
    if not parts:
        raise ValueError("parts must be non-empty")

    clean = np.zeros((SPRITE_SIZE, SPRITE_SIZE, 4), dtype=np.float32)
    matched_names: list[str] = []

    for part in parts:
        hits = rag_index.search(part.query, encode_fn=encode_fn, top_k=1)
        name, _score, mask = hits[0]
        matched_names.append(name)
        _place_mask(
            clean,
            mask,
            color=part.color,
            slot=part.slot,
            scale=part.scale,
            offset_xy=part.offset_xy,
        )

    # Snap to premultiplied uint8-like binary alpha for the clean tensor.
    alpha = (clean[:, :, 3] > 0.5).astype(np.float32)
    clean_rgb = clean[:, :, :3] * alpha[:, :, None]
    clean_rgba = np.concatenate([clean_rgb, alpha[:, :, None]], axis=2).astype(np.float32)

    guide_rgba = degrade_to_rough_blob(clean_rgba, grid_size=grid_size)
    return clean_rgba, guide_rgba, matched_names
