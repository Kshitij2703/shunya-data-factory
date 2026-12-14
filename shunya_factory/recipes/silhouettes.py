"""30 parameterized open-world binary alpha masks compiled into IconRAGIndex."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from PIL import Image, ImageDraw

from shunya_rag.index import IconRAGIndex, mock_text_encoder

EncodeFn = Callable[[Sequence[str]], np.ndarray]


def _blank() -> Image.Image:
    return Image.new("L", (32, 32), 0)


def _mask_from_draw(draw_fn: Callable[[ImageDraw.ImageDraw], None]) -> np.ndarray:
    img = _blank()
    draw = ImageDraw.Draw(img)
    draw_fn(draw)
    arr = np.asarray(img, dtype=np.uint8)
    return np.where(arr > 0, np.uint8(255), np.uint8(0)).astype(np.uint8)


def _rect(d: ImageDraw.ImageDraw, box: tuple[int, int, int, int]) -> None:
    d.rectangle(list(box), fill=255)


def _ellipse(d: ImageDraw.ImageDraw, box: tuple[int, int, int, int]) -> None:
    d.ellipse(list(box), fill=255)


def _poly(d: ImageDraw.ImageDraw, pts: list[tuple[int, int]]) -> None:
    d.polygon(pts, fill=255)


SILHOUETTE_BUILDERS: dict[str, Callable[[], np.ndarray]] = {
    "girl in dress": lambda: _mask_from_draw(
        lambda d: (
            _ellipse(d, (12, 4, 19, 11)),
            _poly(d, [(15, 11), (22, 26), (8, 26)]),
            _rect(d, (10, 14, 13, 20)),
            _rect(d, (18, 14, 21, 20)),
        )
    ),
    "teddy bear": lambda: _mask_from_draw(
        lambda d: (
            _ellipse(d, (8, 8, 23, 24)),
            _ellipse(d, (7, 6, 13, 12)),
            _ellipse(d, (18, 6, 24, 12)),
            _ellipse(d, (12, 14, 19, 20)),
        )
    ),
    "cat": lambda: _mask_from_draw(
        lambda d: (
            _ellipse(d, (10, 12, 22, 24)),
            _ellipse(d, (12, 6, 20, 14)),
            _poly(d, [(12, 8), (14, 2), (16, 8)]),
            _poly(d, [(16, 8), (18, 2), (20, 8)]),
            _rect(d, (22, 16, 27, 18)),
        )
    ),
    "dog": lambda: _mask_from_draw(
        lambda d: (
            _ellipse(d, (9, 12, 23, 24)),
            _ellipse(d, (18, 8, 26, 16)),
            _rect(d, (8, 14, 11, 20)),
            _rect(d, (22, 20, 24, 26)),
            _rect(d, (12, 22, 14, 27)),
            _rect(d, (17, 22, 19, 27)),
        )
    ),
    "lantern": lambda: _mask_from_draw(
        lambda d: (
            _rect(d, (13, 6, 18, 9)),
            _rect(d, (11, 9, 20, 22)),
            _rect(d, (13, 22, 18, 26)),
            _rect(d, (14, 4, 17, 6)),
        )
    ),
    "crown": lambda: _mask_from_draw(
        lambda d: (
            _rect(d, (8, 14, 23, 22)),
            _poly(d, [(8, 14), (11, 6), (14, 14)]),
            _poly(d, [(14, 14), (16, 4), (18, 14)]),
            _poly(d, [(18, 14), (21, 6), (23, 14)]),
        )
    ),
    "book": lambda: _mask_from_draw(
        lambda d: (
            _rect(d, (9, 8, 22, 24)),
            _rect(d, (15, 8, 16, 24)),
            _rect(d, (10, 10, 14, 11)),
            _rect(d, (17, 10, 21, 11)),
        )
    ),
    "hat": lambda: _mask_from_draw(
        lambda d: (
            _ellipse(d, (6, 16, 25, 24)),
            _rect(d, (11, 8, 20, 18)),
            _poly(d, [(11, 10), (15, 4), (20, 10)]),
        )
    ),
    "house": lambda: _mask_from_draw(
        lambda d: (
            _rect(d, (8, 14, 23, 26)),
            _poly(d, [(7, 14), (15, 5), (24, 14)]),
            _rect(d, (14, 18, 18, 26)),
            _rect(d, (10, 16, 13, 19)),
        )
    ),
    "boat": lambda: _mask_from_draw(
        lambda d: (
            _poly(d, [(6, 18), (26, 18), (22, 24), (10, 24)]),
            _rect(d, (15, 8, 16, 18)),
            _poly(d, [(16, 8), (24, 16), (16, 16)]),
        )
    ),
    "tree": lambda: _mask_from_draw(
        lambda d: (
            _rect(d, (14, 20, 17, 27)),
            _ellipse(d, (8, 6, 23, 22)),
        )
    ),
    "carriage": lambda: _mask_from_draw(
        lambda d: (
            _rect(d, (7, 12, 24, 20)),
            _rect(d, (10, 8, 20, 12)),
            _ellipse(d, (8, 18, 14, 24)),
            _ellipse(d, (18, 18, 24, 24)),
        )
    ),
    "knight body": lambda: _mask_from_draw(
        lambda d: (
            _rect(d, (12, 6, 19, 12)),
            _rect(d, (10, 12, 21, 22)),
            _rect(d, (11, 22, 14, 27)),
            _rect(d, (17, 22, 20, 27)),
            _rect(d, (8, 14, 10, 20)),
            _rect(d, (21, 14, 23, 20)),
        )
    ),
    "mage body": lambda: _mask_from_draw(
        lambda d: (
            _poly(d, [(12, 6), (19, 6), (16, 2)]),
            _rect(d, (12, 6, 19, 12)),
            _poly(d, [(10, 12), (21, 12), (23, 26), (8, 26)]),
        )
    ),
    "archer body": lambda: _mask_from_draw(
        lambda d: (
            _rect(d, (12, 5, 19, 12)),
            _rect(d, (11, 12, 20, 22)),
            _rect(d, (12, 22, 14, 27)),
            _rect(d, (17, 22, 19, 27)),
            _rect(d, (21, 12, 24, 22)),
        )
    ),
    "rogue body": lambda: _mask_from_draw(
        lambda d: (
            _rect(d, (12, 6, 19, 12)),
            _rect(d, (11, 12, 20, 21)),
            _rect(d, (12, 21, 14, 27)),
            _rect(d, (17, 21, 19, 27)),
            _rect(d, (20, 14, 23, 18)),
        )
    ),
    "goblin body": lambda: _mask_from_draw(
        lambda d: (
            _ellipse(d, (11, 6, 20, 14)),
            _rect(d, (10, 13, 21, 22)),
            _rect(d, (11, 22, 14, 26)),
            _rect(d, (17, 22, 20, 26)),
            _poly(d, [(11, 8), (9, 4), (13, 8)]),
            _poly(d, [(18, 8), (22, 4), (20, 8)]),
        )
    ),
    "skeleton body": lambda: _mask_from_draw(
        lambda d: (
            _ellipse(d, (12, 5, 19, 12)),
            _rect(d, (14, 12, 17, 22)),
            _rect(d, (11, 14, 13, 20)),
            _rect(d, (18, 14, 20, 20)),
            _rect(d, (12, 22, 14, 27)),
            _rect(d, (17, 22, 19, 27)),
        )
    ),
    "broadsword": lambda: _mask_from_draw(
        lambda d: (
            _rect(d, (14, 4, 17, 20)),
            _rect(d, (11, 19, 20, 21)),
            _rect(d, (14, 21, 17, 27)),
        )
    ),
    "magic staff": lambda: _mask_from_draw(
        lambda d: (
            _rect(d, (14, 8, 17, 27)),
            _ellipse(d, (11, 3, 20, 12)),
        )
    ),
    "potion bottle": lambda: _mask_from_draw(
        lambda d: (
            _rect(d, (13, 6, 18, 9)),
            _rect(d, (11, 9, 20, 24)),
        )
    ),
    "treasure chest": lambda: _mask_from_draw(
        lambda d: (
            _rect(d, (7, 12, 24, 25)),
            _rect(d, (7, 8, 24, 13)),
        )
    ),
    "key": lambda: _mask_from_draw(
        lambda d: (
            _ellipse(d, (8, 8, 17, 17)),
            _rect(d, (15, 11, 25, 14)),
            _rect(d, (22, 14, 24, 18)),
        )
    ),
    "scroll": lambda: _mask_from_draw(
        lambda d: (_rect(d, (10, 8, 21, 24)),)
    ),
    "pine tree": lambda: _mask_from_draw(
        lambda d: (
            _rect(d, (14, 22, 17, 27)),
            _poly(d, [(16, 4), (24, 22), (8, 22)]),
        )
    ),
    "dungeon torch": lambda: _mask_from_draw(
        lambda d: (
            _rect(d, (14, 16, 17, 27)),
            _poly(d, [(15, 5), (19, 14), (12, 14)]),
        )
    ),
    "barrel": lambda: _mask_from_draw(
        lambda d: (_rect(d, (9, 10, 22, 25)),)
    ),
    "gravestone": lambda: _mask_from_draw(
        lambda d: (
            _rect(d, (10, 8, 21, 25)),
            _ellipse(d, (10, 5, 21, 14)),
        )
    ),
    "ornate gold frame": lambda: _mask_from_draw(
        lambda d: (
            _rect(d, (4, 4, 27, 27)),
        )
    ),
    "fireball": lambda: _mask_from_draw(
        lambda d: (_ellipse(d, (8, 8, 23, 23)),)
    ),
}


def list_silhouette_names() -> list[str]:
    return list(SILHOUETTE_BUILDERS.keys())


def build_silhouette_items() -> list[tuple[str, np.ndarray]]:
    items: list[tuple[str, np.ndarray]] = []
    for name, builder in SILHOUETTE_BUILDERS.items():
        mask = builder()
        if mask.shape != (32, 32):
            raise ValueError(f"silhouette {name!r} must be 32x32")
        if not set(np.unique(mask)).issubset({0, 255}):
            raise ValueError(f"silhouette {name!r} must be binary alpha")
        # Keep interior hollow frames usable as masks: ornate frame should have a hole.
        if name == "ornate gold frame":
            mask = mask.copy()
            mask[9:23, 9:23] = 0
        if name == "key":
            mask = mask.copy()
            mask[10:15, 10:15] = 0
        items.append((name, mask))
    return items


def build_silhouette_index(encode_fn: EncodeFn | None = None) -> IconRAGIndex:
    """Compile all silhouette masks into an ``IconRAGIndex``."""
    fn = encode_fn or mock_text_encoder
    items = build_silhouette_items()
    return IconRAGIndex().build_from_items(items, encode_fn=fn)
