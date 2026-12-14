"""Hard pixel constraints: binary alpha, premultiply, palette lock, speck removal."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _parse_hex(color: str) -> tuple[int, int, int]:
    value = color.lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


def _nearest_palette(rgb: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """Map each opaque pixel RGB to the nearest palette entry (L2)."""
    # rgb: [H, W, 3], palette: [K, 3]
    # Use int32 — int16 overflows on (diff)^2 for channel deltas near 255.
    diff = rgb.astype(np.int32)[:, :, None, :] - palette.astype(np.int32)[None, None, :, :]
    dist2 = np.sum(diff * diff, axis=3)
    idx = np.argmin(dist2, axis=2)
    return palette[idx]


def _remove_4connected_specks(alpha: np.ndarray) -> np.ndarray:
    """Clear isolated opaque pixels with no 4-connected opaque neighbors."""
    a = (alpha > 0).astype(np.uint8)
    up = np.zeros_like(a)
    down = np.zeros_like(a)
    left = np.zeros_like(a)
    right = np.zeros_like(a)
    up[1:, :] = a[:-1, :]
    down[:-1, :] = a[1:, :]
    left[:, 1:] = a[:, :-1]
    right[:, :-1] = a[:, 1:]
    neighbors = up + down + left + right
    keep = ~((a == 1) & (neighbors == 0))
    out = np.zeros_like(alpha)
    out[keep & (a == 1)] = 255
    return out


def snap_sprite(
    rgba: np.ndarray,
    palette_hex: Sequence[str] | None = None,
    remove_specks: bool = True,
) -> np.ndarray:
    """Enforce binary alpha, premultiplied RGB, optional palette, speck cleanup."""
    arr = np.asarray(rgba, dtype=np.uint8).copy()
    if arr.shape != (32, 32, 4):
        raise ValueError(f"rgba must be (32, 32, 4), got {arr.shape}")

    alpha = np.where(arr[:, :, 3] > 0, np.uint8(255), np.uint8(0)).astype(np.uint8)
    if remove_specks:
        alpha = _remove_4connected_specks(alpha)

    rgb = arr[:, :, :3].astype(np.uint8)
    if palette_hex:
        palette = np.asarray([_parse_hex(c) for c in palette_hex], dtype=np.uint8)
        if palette.ndim != 2 or palette.shape[1] != 3:
            raise ValueError("palette_hex must parse to RGB triples")
        if len(palette) > 16:
            raise ValueError("palette_hex supports at most 16 colors")
        locked = _nearest_palette(rgb, palette)
        rgb = locked

    # Premultiply: transparent pixels must be zero RGB.
    mask = alpha == 255
    rgb = np.where(mask[:, :, None], rgb, np.uint8(0))

    out = np.concatenate([rgb, alpha[:, :, None]], axis=2).astype(np.uint8)
    return out
