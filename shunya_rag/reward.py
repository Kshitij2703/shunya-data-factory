"""Layout reward scoring for blockout canvases."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypedDict

import numpy as np

from shunya_rag.canvas_blockout import SLOT_ANCHORS, _hex_to_rgb01, _place_mask
from shunya_rag.index import SPRITE_SIZE
from shunya_rag.schemas import BlockoutPart


class BlockoutScore(TypedDict):
    coverage_score: float
    border_clip_penalty: float
    connectivity_score: float
    part_balance_score: float
    total_reward: float


def _foreground(rgba: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgba)
    if arr.ndim != 3 or arr.shape[2] < 4:
        raise ValueError("rgba must have an alpha channel")
    alpha = arr[:, :, 3]
    if np.issubdtype(arr.dtype, np.integer):
        return alpha > 0
    return alpha > 0.25


def _coverage_score(fg: np.ndarray) -> float:
    """Score how close foreground coverage is to the 20%–75% target band."""
    coverage = float(fg.mean())
    low, high = 0.20, 0.75
    if low <= coverage <= high:
        # Peak at mid-band.
        mid = 0.5 * (low + high)
        span = 0.5 * (high - low)
        return float(1.0 - abs(coverage - mid) / span)
    if coverage < low:
        return float(max(0.0, coverage / low))
    # Above high: decay toward 0 as coverage → 1.
    return float(max(0.0, 1.0 - (coverage - high) / (1.0 - high)))


def _border_clip_penalty(fg: np.ndarray) -> float:
    """Penalty in [0, 1] for foreground pixels touching the canvas border."""
    h, w = fg.shape
    border = np.zeros_like(fg, dtype=bool)
    border[0, :] = True
    border[-1, :] = True
    border[:, 0] = True
    border[:, -1] = True
    border_fg = int(np.count_nonzero(fg & border))
    total_fg = int(np.count_nonzero(fg))
    if total_fg == 0:
        return 1.0
    return float(np.clip(border_fg / total_fg, 0.0, 1.0))


def _label_components(fg: np.ndarray) -> tuple[np.ndarray, int]:
    """Pure NumPy 8-connected component labeling. Returns labels and count."""
    h, w = fg.shape
    labels = np.zeros((h, w), dtype=np.int32)
    current = 0
    # Neighbor offsets for 8-connectivity.
    deltas = (
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    )
    for y in range(h):
        for x in range(w):
            if not fg[y, x] or labels[y, x] != 0:
                continue
            current += 1
            stack = [(y, x)]
            labels[y, x] = current
            while stack:
                cy, cx = stack.pop()
                for dy, dx in deltas:
                    ny, nx = cy + dy, cx + dx
                    if ny < 0 or nx < 0 or ny >= h or nx >= w:
                        continue
                    if fg[ny, nx] and labels[ny, nx] == 0:
                        labels[ny, nx] = current
                        stack.append((ny, nx))
    return labels, current


def _connectivity_score(fg: np.ndarray) -> float:
    """Prefer a small number of connected blobs (ideally 1–2 for simple layouts)."""
    if not np.any(fg):
        return 0.0
    _labels, count = _label_components(fg)
    if count <= 0:
        return 0.0
    if count == 1:
        return 1.0
    if count == 2:
        return 0.85
    if count == 3:
        return 0.55
    return float(max(0.0, 1.0 - 0.25 * (count - 1)))


def _render_part_mask(part: BlockoutPart, base_mask: np.ndarray | None = None) -> np.ndarray:
    """Rasterize a part's footprint for overlap checks."""
    canvas = np.zeros((SPRITE_SIZE, SPRITE_SIZE, 4), dtype=np.float32)
    if base_mask is None:
        # Soft disk prior when no RAG mask is available.
        yy, xx = np.mgrid[0:SPRITE_SIZE, 0:SPRITE_SIZE]
        cy = int(round(SLOT_ANCHORS[part.slot][1] * (SPRITE_SIZE - 1))) + part.offset_xy[1]
        cx = int(round(SLOT_ANCHORS[part.slot][0] * (SPRITE_SIZE - 1))) + part.offset_xy[0]
        radius = max(1.0, 0.5 * SPRITE_SIZE * float(part.scale))
        disk = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (radius**2)
        mask = (disk.astype(np.uint8) * 255)
    else:
        mask = base_mask
    _place_mask(
        canvas,
        mask,
        color=part.color,
        slot=part.slot,
        scale=part.scale,
        offset_xy=part.offset_xy,
    )
    return canvas[:, :, 3] > 0.5


def _part_balance_score(parts: Sequence[BlockoutPart], clean_rgba: np.ndarray) -> float:
    """Secondary items should overlap the primary body by roughly 10%–35%."""
    if len(parts) <= 1:
        return 1.0

    # Primary = first body/center part, else first part.
    primary_idx = 0
    for i, part in enumerate(parts):
        if part.slot in {"body", "center"}:
            primary_idx = i
            break

    # Approximate footprints from color-matched pixels when possible, else slot disks.
    fg = _foreground(clean_rgba)
    rgb = np.asarray(clean_rgba)[:, :, :3]
    if np.issubdtype(np.asarray(clean_rgba).dtype, np.integer):
        rgb = rgb.astype(np.float32) / 255.0

    footprints: list[np.ndarray] = []
    for part in parts:
        target = np.asarray(_hex_to_rgb01(part.color), dtype=np.float32)
        dist = np.linalg.norm(rgb - target[None, None, :], axis=2)
        color_mask = fg & (dist < 0.35)
        if int(np.count_nonzero(color_mask)) < 4:
            color_mask = _render_part_mask(part)
        footprints.append(color_mask)

    primary = footprints[primary_idx]
    primary_area = int(np.count_nonzero(primary))
    if primary_area == 0:
        return 0.0

    scores: list[float] = []
    for i, secondary in enumerate(footprints):
        if i == primary_idx:
            continue
        overlap = int(np.count_nonzero(primary & secondary))
        ratio = overlap / float(primary_area)
        low, high = 0.10, 0.35
        if low <= ratio <= high:
            mid = 0.5 * (low + high)
            span = 0.5 * (high - low)
            scores.append(float(1.0 - abs(ratio - mid) / span))
        elif ratio < low:
            scores.append(float(max(0.0, ratio / low)))
        else:
            # Too much overlap / swallow.
            scores.append(float(max(0.0, 1.0 - (ratio - high) / (1.0 - high))))

    if not scores:
        return 1.0
    return float(np.mean(scores))


def score_blockout(clean_rgba: np.ndarray, parts: Sequence[BlockoutPart]) -> BlockoutScore:
    """Compute coverage / border / connectivity / balance rewards for a layout."""
    if clean_rgba.shape[:2] != (SPRITE_SIZE, SPRITE_SIZE):
        raise ValueError(f"clean_rgba must be {SPRITE_SIZE}x{SPRITE_SIZE}")

    fg = _foreground(clean_rgba)
    coverage = _coverage_score(fg)
    border_pen = _border_clip_penalty(fg)
    connectivity = _connectivity_score(fg)
    balance = _part_balance_score(parts, clean_rgba)

    # Weighted total; border penalty subtracts from the blend.
    total = (
        0.35 * coverage
        + 0.25 * connectivity
        + 0.25 * balance
        + 0.15 * (1.0 - border_pen)
    )
    total = float(np.clip(total, 0.0, 1.0))

    return BlockoutScore(
        coverage_score=float(coverage),
        border_clip_penalty=float(border_pen),
        connectivity_score=float(connectivity),
        part_balance_score=float(balance),
        total_reward=total,
    )
