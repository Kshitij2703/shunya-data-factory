"""Deterministic unit tests for shunya_rag."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from shunya_rag.canvas_blockout import SLOT_ANCHORS, compose_blockout, degrade_to_rough_blob
from shunya_rag.index import (
    IconRAGIndex,
    dequantize_embeddings,
    mock_text_encoder,
    quantize_unit_embeddings,
)
from shunya_rag.memory import ProjectMemory
from shunya_rag.reward import score_blockout
from shunya_rag.schemas import AssetRef, BlockoutPart, EntityRecord, ExperienceRecord


def _solid_sprite(path: Path, color: tuple[int, int, int, int], box: tuple[int, int, int, int]) -> None:
    """Write a 32x32 premultiplied RGBA PNG with a rectangular opaque blob."""
    arr = np.zeros((32, 32, 4), dtype=np.uint8)
    x0, y0, x1, y1 = box
    r, g, b, a = color
    # Premultiplied: RGB already gated by binary alpha.
    arr[y0:y1, x0:x1, 0] = r if a == 255 else 0
    arr[y0:y1, x0:x1, 1] = g if a == 255 else 0
    arr[y0:y1, x0:x1, 2] = b if a == 255 else 0
    arr[y0:y1, x0:x1, 3] = a
    Image.fromarray(arr, mode="RGBA").save(path)


@pytest.fixture()
def icon_folder(tmp_path: Path) -> Path:
    folder = tmp_path / "icons"
    folder.mkdir()
    # Tall dress silhouette for the girl / nightdress query.
    _solid_sprite(
        folder / "girl_in_pink_nightdress.png",
        color=(255, 105, 180, 255),
        box=(10, 4, 22, 28),
    )
    # Compact teddy blob.
    _solid_sprite(
        folder / "brown_teddy_bear.png",
        color=(139, 90, 43, 255),
        box=(8, 8, 24, 24),
    )
    # Extra distractors so search ranking matters.
    _solid_sprite(
        folder / "blue_sword.png",
        color=(40, 80, 200, 255),
        box=(14, 2, 18, 30),
    )
    _solid_sprite(
        folder / "green_tree.png",
        color=(34, 139, 34, 255),
        box=(6, 6, 26, 30),
    )
    return folder


@pytest.fixture()
def rag_index(icon_folder: Path) -> IconRAGIndex:
    return IconRAGIndex().build_from_folder(icon_folder, encode_fn=mock_text_encoder)


def test_quantize_npz_roundtrip_preserves_unit_direction() -> None:
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(16, 32)).astype(np.float32)
    embs_q, scales = quantize_unit_embeddings(raw)
    assert embs_q.dtype == np.int8
    assert scales.dtype == np.float32
    assert embs_q.shape == (16, 32)
    assert scales.shape == (16,)

    reconstructed = dequantize_embeddings(embs_q, scales)
    # Directions should stay close after symmetric per-vector quantization.
    raw_unit = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
    recon_unit = reconstructed / np.maximum(
        np.linalg.norm(reconstructed, axis=1, keepdims=True),
        1e-12,
    )
    cos = np.sum(raw_unit * recon_unit, axis=1)
    assert float(cos.min()) > 0.99

    # Save / load round-trip through the index.
    masks = np.zeros((16, 32, 32), dtype=np.uint8)
    masks[:, 8:24, 8:24] = 255
    items = [(f"icon {i}", masks[i]) for i in range(16)]
    index = IconRAGIndex().build_from_items(items, encode_fn=mock_text_encoder)
    assert index.embs_q.dtype == np.int8
    assert index.scales.dtype == np.float32


def test_icon_index_save_load_and_search(rag_index: IconRAGIndex, tmp_path: Path) -> None:
    out = tmp_path / "icons.npz"
    rag_index.save(out)
    loaded = IconRAGIndex.load(out)
    assert loaded.names == rag_index.names
    assert loaded.masks.shape == (4, 32, 32)
    assert loaded.embs_q.dtype == np.int8
    assert loaded.scales.dtype == np.float32

    hits = loaded.search("girl in pink nightdress", encode_fn=mock_text_encoder, top_k=2)
    assert hits[0][0] == "girl in pink nightdress"
    assert hits[0][2].dtype == np.uint8
    assert set(np.unique(hits[0][2])).issubset({0, 255})

    teddy_hits = loaded.search("brown teddy bear", encode_fn=mock_text_encoder, top_k=1)
    assert teddy_hits[0][0] == "brown teddy bear"


def test_slot_compositing_girl_and_teddy(rag_index: IconRAGIndex) -> None:
    parts = [
        BlockoutPart(
            query="girl in pink nightdress",
            color="#FF69B4",
            slot="body",
            scale=0.9,
        ),
        BlockoutPart(
            query="brown teddy bear",
            color="#8B5A2B",
            slot="hand_right",
            scale=0.55,
            offset_xy=(-2, 1),
        ),
    ]
    clean, guide, matched = compose_blockout(
        parts,
        rag_index,
        encode_fn=mock_text_encoder,
        grid_size=7,
    )
    assert matched == ["girl in pink nightdress", "brown teddy bear"]
    assert clean.shape == (32, 32, 4)
    assert guide.shape == (32, 32, 4)
    assert clean.dtype == np.float32
    assert guide.dtype == np.float32

    fg = clean[:, :, 3] > 0.5
    assert 0.05 < float(fg.mean()) < 0.9

    # Body slot should land near the vertical center; hand_right toward the right.
    ys, xs = np.where(fg)
    assert xs.mean() > 12  # not glued to the left edge
    assert 8 < ys.mean() < 26

    # Both palette colors should appear in the clean canvas.
    rgb = clean[:, :, :3]
    pink = np.array([1.0, 105 / 255.0, 180 / 255.0], dtype=np.float32)
    brown = np.array([139 / 255.0, 90 / 255.0, 43 / 255.0], dtype=np.float32)
    pink_hits = np.count_nonzero(fg & (np.linalg.norm(rgb - pink, axis=2) < 0.08))
    brown_hits = np.count_nonzero(fg & (np.linalg.norm(rgb - brown, axis=2) < 0.08))
    assert pink_hits > 0
    assert brown_hits > 0


def test_degrade_to_rough_blob_shape_dtype_alpha() -> None:
    rgba = np.zeros((32, 32, 4), dtype=np.float32)
    rgba[6:26, 6:26, :3] = (0.8, 0.2, 0.4)
    rgba[6:26, 6:26, 3] = 1.0
    # Soft fringe that must disappear after hard threshold.
    rgba[4:6, 10:20, :3] = 0.1
    rgba[4:6, 10:20, 3] = 0.2

    guide = degrade_to_rough_blob(rgba, grid_size=7)
    assert guide.shape == (32, 32, 4)
    assert guide.dtype == np.float32

    alpha = guide[:, :, 3]
    unique_alpha = set(np.unique(alpha).tolist())
    assert unique_alpha.issubset({0.0, 1.0})

    rgb = guide[:, :, :3]
    # Quantized to thirds on opaque pixels; transparent RGB stays zero (premultiplied).
    opaque = alpha > 0.5
    assert opaque.any()
    thirds = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=np.float32)
    for channel in range(3):
        vals = rgb[:, :, channel][opaque]
        # Each opaque channel must land on a float32 third after quantization.
        dists = np.min(np.abs(vals[:, None] - thirds[None, :]), axis=1)
        assert float(dists.max()) < 1e-5
    assert np.allclose(rgb[~opaque], 0.0)


def test_all_slot_anchors_defined() -> None:
    expected = {
        "center",
        "head",
        "body",
        "hand_left",
        "hand_right",
        "back",
        "ground",
        "top_left",
        "top_right",
    }
    assert set(SLOT_ANCHORS) == expected
    for cx, cy in SLOT_ANCHORS.values():
        assert 0.0 <= cx <= 1.0
        assert 0.0 <= cy <= 1.0


def test_layout_reward_scoring(rag_index: IconRAGIndex) -> None:
    good_parts = [
        BlockoutPart(query="girl in pink nightdress", color="#FF69B4", slot="body", scale=0.85),
        BlockoutPart(
            query="brown teddy bear",
            color="#8B5A2B",
            slot="hand_right",
            scale=0.5,
            offset_xy=(-1, 0),
        ),
    ]
    clean, _guide, _names = compose_blockout(
        good_parts,
        rag_index,
        encode_fn=mock_text_encoder,
    )
    scores = score_blockout(clean, good_parts)
    assert 0.0 <= scores["coverage_score"] <= 1.0
    assert 0.0 <= scores["border_clip_penalty"] <= 1.0
    assert 0.0 <= scores["connectivity_score"] <= 1.0
    assert 0.0 <= scores["part_balance_score"] <= 1.0
    assert 0.0 <= scores["total_reward"] <= 1.0
    assert scores["total_reward"] > 0.3

    # Empty / tiny canvas should score poorly on coverage.
    empty = np.zeros((32, 32, 4), dtype=np.float32)
    empty_scores = score_blockout(empty, good_parts[:1])
    assert empty_scores["coverage_score"] == 0.0
    assert empty_scores["total_reward"] < scores["total_reward"]


def test_project_memory_entity_swap_and_experience_replay(tmp_path: Path) -> None:
    memory = ProjectMemory(tmp_path / "project")

    asset = AssetRef(
        asset_id="ent-girl-1",
        kind="blockout",
        editor="image_canvas",
        uri="memory://ent-girl-1",
        tags={"role": "hero"},
    )
    entity = EntityRecord(
        entity_id="ent-girl-1",
        name="Night girl",
        palette=["#FF69B4", "#8B5A2B"],
        parts=[
            BlockoutPart(query="girl in pink nightdress", color="#FF69B4", slot="body"),
            BlockoutPart(query="brown teddy bear", color="#8B5A2B", slot="hand_right"),
        ],
        asset_ref=asset,
    )
    memory.save_entity(entity)
    loaded = memory.get_entity("ent-girl-1")
    assert loaded is not None
    assert loaded.name == "Night girl"

    swapped = memory.swap_entity_part(
        "ent-girl-1",
        "hand_right",
        BlockoutPart(query="blue sword", color="#2850C8", slot="hand_right", scale=0.6),
    )
    assert swapped.parts[1].query == "blue sword"

    # Persist + reload from disk.
    reloaded = ProjectMemory(tmp_path / "project")
    again = reloaded.get_entity("ent-girl-1")
    assert again is not None
    assert again.parts[1].query == "blue sword"
    assert again.parts[1].color == "#2850C8"

    # Experience replay: only high-reward, prompt-similar layouts return.
    good = ExperienceRecord(
        prompt="girl in pink nightdress holding brown teddy bear",
        parts=entity.parts,
        reward=0.91,
        tags={"scene": "bedroom"},
    )
    other = ExperienceRecord(
        prompt="green tree beside blue sword",
        parts=[
            BlockoutPart(query="green tree", color="#228B22", slot="center"),
            BlockoutPart(query="blue sword", color="#2850C8", slot="hand_right"),
        ],
        reward=0.88,
        tags={"scene": "forest"},
    )
    weak = ExperienceRecord(
        prompt="girl in pink nightdress holding brown teddy bear",
        parts=entity.parts,
        reward=0.2,
        tags={"scene": "reject"},
    )
    memory.log_experience(good, encode_fn=mock_text_encoder)
    memory.log_experience(other, encode_fn=mock_text_encoder)
    memory.log_experience(weak, encode_fn=mock_text_encoder)

    assert memory.experiences_json_path.exists()
    assert memory.experiences_npz_path.exists()

    hits = memory.retrieve_few_shot_layouts(
        "pink nightdress girl with teddy",
        encode_fn=mock_text_encoder,
        top_k=3,
        min_reward=0.7,
    )
    assert hits
    assert hits[0].reward >= 0.7
    assert "nightdress" in hits[0].prompt or "teddy" in hits[0].prompt
    assert all(h.reward >= 0.7 for h in hits)
    assert all(h.reward != 0.2 for h in hits)


def test_blockout_part_color_validation() -> None:
    with pytest.raises(Exception):
        BlockoutPart(query="x", color="pink")
    part = BlockoutPart(query="x", color="#aabbcc")
    assert part.color == "#AABBCC"
