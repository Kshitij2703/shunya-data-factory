"""Quality gates and contact-sheet export for recipe outputs."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from shunya_factory.schema import RecipeOutput


class GateError(ValueError):
    """Raised when a recipe output fails a quality gate."""


def _opaque_mask(rgba: np.ndarray) -> np.ndarray:
    return rgba[:, :, 3] == 255


def _unique_opaque_colors(rgba: np.ndarray) -> int:
    mask = _opaque_mask(rgba)
    if not np.any(mask):
        return 0
    colors = rgba[:, :, :3][mask]
    # Pack RGB into uint32 for uniqueness.
    packed = (
        colors[:, 0].astype(np.uint32) << 16
        | colors[:, 1].astype(np.uint32) << 8
        | colors[:, 2].astype(np.uint32)
    )
    return int(np.unique(packed).size)


def _clips_any_edge(mask: np.ndarray) -> bool:
    return bool(
        np.any(mask[0, :])
        or np.any(mask[-1, :])
        or np.any(mask[:, 0])
        or np.any(mask[:, -1])
    )


def _tile_edge_l1(rgba: np.ndarray) -> tuple[float, float]:
    """Mean L1 RGB distance between opposite edges (row0/31, col0/31)."""
    top = rgba[0, :, :3].astype(np.int16)
    bottom = rgba[31, :, :3].astype(np.int16)
    left = rgba[:, 0, :3].astype(np.int16)
    right = rgba[:, 31, :3].astype(np.int16)
    row_l1 = float(np.mean(np.abs(top - bottom)))
    col_l1 = float(np.mean(np.abs(left - right)))
    return row_l1, col_l1


def validate_recipe_output(out: RecipeOutput, *, seamless_l1_max: float = 8.0) -> RecipeOutput:
    """Run Gates 1–3. Raises ``GateError`` on failure; returns ``out`` on success."""
    rgba = np.asarray(out.rgba_32)
    tags = out.tags or {}
    asset_type = tags.get("type", "")

    # Gate 1: shape / binary alpha / palette cardinality.
    if rgba.shape != (32, 32, 4):
        raise GateError(f"Gate1 shape: expected (32,32,4), got {rgba.shape}")
    if rgba.dtype != np.uint8:
        raise GateError(f"Gate1 dtype: expected uint8, got {rgba.dtype}")
    alpha_vals = set(np.unique(rgba[:, :, 3]).tolist())
    if not alpha_vals.issubset({0, 255}):
        raise GateError(f"Gate1 binary alpha violated: {sorted(alpha_vals)}")
    # Premultiplied check: transparent pixels must be RGB 0.
    transparent = rgba[:, :, 3] == 0
    if np.any(rgba[:, :, :3][transparent] != 0):
        raise GateError("Gate1 premultiply: transparent pixels have non-zero RGB")

    n_colors = _unique_opaque_colors(rgba)
    if not (4 <= n_colors <= 16):
        raise GateError(f"Gate1 colors: expected 4..16 opaque colors, got {n_colors}")

    mask = _opaque_mask(rgba)
    coverage = float(mask.mean())
    is_tile_like = asset_type in {"tile", "tile_edge"}

    # Gate 2: coverage / clipping by type.
    if is_tile_like:
        if coverage != 1.0:
            raise GateError(
                f"Gate2 tile coverage: expected 100% opaque for type={asset_type!r}, got {coverage:.4f}"
            )
    else:
        if not (0.15 <= coverage <= 0.85):
            raise GateError(
                f"Gate2 coverage: expected 0.15..0.85 for type={asset_type!r}, got {coverage:.4f}"
            )
        if _clips_any_edge(mask):
            raise GateError("Gate2 clipping: foreground sprite touches a canvas edge")

    # Gate 3: seamless edges for tiles / tile edges.
    if is_tile_like:
        row_l1, col_l1 = _tile_edge_l1(rgba)
        if row_l1 > seamless_l1_max or col_l1 > seamless_l1_max:
            raise GateError(
                f"Gate3 seamless: row_l1={row_l1:.3f} col_l1={col_l1:.3f} "
                f"exceeds max {seamless_l1_max}"
            )

    return out


def export_contact_sheet(
    outputs: Sequence[RecipeOutput],
    out_png: str | Path,
    scale: int = 4,
    cols: int = 8,
    rows: int = 8,
) -> Path:
    """Export an 8x8 nearest-neighbor contact sheet of recipe outputs."""
    if scale < 1:
        raise ValueError("scale must be >= 1")
    cells = cols * rows
    sheet_w = cols * 32 * scale
    sheet_h = rows * 32 * scale
    sheet = Image.new("RGBA", (sheet_w, sheet_h), (0, 0, 0, 0))

    for i in range(min(len(outputs), cells)):
        rgba = np.asarray(outputs[i].rgba_32, dtype=np.uint8)
        tile = Image.fromarray(rgba, mode="RGBA").resize(
            (32 * scale, 32 * scale),
            resample=Image.Resampling.NEAREST,
        )
        r, c = divmod(i, cols)
        # Fill row-major: left→right, top→bottom.
        sheet.paste(tile, (c * 32 * scale, r * 32 * scale), tile)

    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path
