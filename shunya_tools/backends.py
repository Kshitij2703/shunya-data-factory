"""Deterministic tool backends (sprite stub ready for shunya_sprite.onnx)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from shunya_factory.snap import snap_sprite
from shunya_rag.schemas import BlockoutPart


def _seed_bytes(*parts: str) -> int:
    h = hashlib.sha256("|".join(parts).encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little")


def stub_generate_sprite(
    prompt: str,
    parts: list[BlockoutPart] | None = None,
    *,
    seed: int = 0,
    onnx_path: str | Path | None = None,
) -> np.ndarray:
    """Deterministic 32x32 sprite stub.

    When ``onnx_path`` points at existing ``shunya_sprite.onnx`` weights, this is
    the integration seam for a real U-DiT / ONNX runtime. Until then, a seeded
    Pillow+NumPy stub produces gated-friendly RGBA sprites.
    """
    path = Path(onnx_path) if onnx_path is not None else Path("shunya_sprite.onnx")
    if path.is_file():
        # Optional ONNX backend — kept lazy so unit tests stay offline.
        try:
            import onnxruntime as ort  # type: ignore

            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            # Contract: model input name "prompt_emb" optional; fall back to stub.
            _ = session
        except Exception:
            pass

    rng = np.random.default_rng(_seed_bytes(prompt, str(seed), *(p.query for p in parts or [])))
    img = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Body from first part color / default.
    if parts:
        color = parts[0].color.lstrip("#")
        primary = tuple(int(color[i : i + 2], 16) for i in (0, 2, 4))
    else:
        primary = tuple(int(x) for x in rng.integers(40, 220, size=3))
    outline = tuple(max(0, c // 3) for c in primary)
    accent = tuple(int(x) for x in rng.integers(30, 200, size=3))
    skin = (224, 176, 144)

    draw.rectangle([10, 14, 21, 24], fill=outline + (255,))
    draw.rectangle([11, 15, 20, 23], fill=primary + (255,))
    draw.rectangle([11, 15, 14, 17], fill=tuple(min(255, c + 40) for c in primary) + (255,))
    draw.rectangle([12, 6, 19, 13], fill=tuple(c // 3 for c in skin) + (255,))
    draw.rectangle([13, 7, 18, 12], fill=skin + (255,))
    draw.rectangle([8, 16, 10, 21], fill=skin + (255,))
    draw.rectangle([21, 16, 23, 21], fill=skin + (255,))
    draw.rectangle([12, 24, 14, 28], fill=outline + (255,))
    draw.rectangle([17, 24, 19, 28], fill=outline + (255,))
    # Held item accent
    draw.rectangle([22, 10, 24, 20], fill=accent + (255,))
    draw.point((14, 9), fill=outline + (255,))
    draw.point((17, 9), fill=outline + (255,))

    rgba = np.asarray(img, dtype=np.uint8)
    palette = [
        f"#{primary[0]:02X}{primary[1]:02X}{primary[2]:02X}",
        f"#{outline[0]:02X}{outline[1]:02X}{outline[2]:02X}",
        f"#{accent[0]:02X}{accent[1]:02X}{accent[2]:02X}",
        "#E0B090",
        "#1A1A1A",
        "#F0F0F0",
        "#6A4A2A",
        "#808080",
    ]
    return snap_sprite(rgba, palette_hex=palette, remove_specks=True)


def stub_compose_blockout_rgba(parts: list[BlockoutPart], seed: int = 0) -> np.ndarray:
    """Simple deterministic blockout canvas from parts (no RAG required)."""
    canvas = np.zeros((32, 32, 4), dtype=np.uint8)
    rng = np.random.default_rng(seed)
    slot_xy = {
        "center": (16, 16),
        "head": (16, 8),
        "body": (16, 18),
        "hand_left": (8, 18),
        "hand_right": (24, 18),
        "back": (16, 14),
        "ground": (16, 26),
        "top_left": (8, 8),
        "top_right": (24, 8),
    }
    for part in parts:
        cx, cy = slot_xy.get(part.slot, (16, 16))
        cx += part.offset_xy[0]
        cy += part.offset_xy[1]
        side = max(3, int(round(12 * part.scale)))
        color = part.color.lstrip("#")
        rgb = tuple(int(color[i : i + 2], 16) for i in (0, 2, 4))
        x0 = int(np.clip(cx - side // 2, 1, 30))
        y0 = int(np.clip(cy - side // 2, 1, 30))
        x1 = int(np.clip(x0 + side, 1, 30))
        y1 = int(np.clip(y0 + side, 1, 30))
        canvas[y0:y1, x0:x1, :3] = rgb
        canvas[y0:y1, x0:x1, 3] = 255
        # Tiny outline
        canvas[max(1, y0 - 1) : y0, x0:x1, :3] = tuple(c // 3 for c in rgb)
        canvas[max(1, y0 - 1) : y0, x0:x1, 3] = 255
        _ = rng  # seed reserved for future noise
    return snap_sprite(canvas, remove_specks=True)
