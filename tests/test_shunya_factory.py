"""Deterministic unit tests for shunya_factory."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from shunya_factory.gates import GateError, export_contact_sheet, validate_recipe_output
from shunya_factory.recipes import ALL_RECIPES, build_silhouette_index, list_recipe_ids
from shunya_factory.recipes.silhouettes import list_silhouette_names
from shunya_factory.run_factory import generate_batch
from shunya_factory.schema import RPG_TAG_SCHEMA, RecipeOutput
from shunya_factory.snap import snap_sprite
from shunya_rag.index import IconRAGIndex, mock_text_encoder
from shunya_rag.schemas import BlockoutPart


def test_rpg_tag_schema_vocabularies() -> None:
    assert "character" in RPG_TAG_SCHEMA["type"]
    assert "tile_edge" in RPG_TAG_SCHEMA["type"]
    assert "frame_ornament" in RPG_TAG_SCHEMA["type"]
    assert set(RPG_TAG_SCHEMA["view"]) == {"side", "topdown", "isometric", "ui_flat"}
    assert "dungeon" in RPG_TAG_SCHEMA["biome"]
    assert "forest" in RPG_TAG_SCHEMA["biome"]
    assert "village" in RPG_TAG_SCHEMA["biome"]
    assert set(RPG_TAG_SCHEMA["facing"]) >= {"left", "right", "front", "back"}
    assert "idle" in RPG_TAG_SCHEMA["pose"]
    assert "class" in RPG_TAG_SCHEMA
    assert "color" in RPG_TAG_SCHEMA
    assert "item" in RPG_TAG_SCHEMA


def test_snap_sprite_binary_alpha_premultiply_palette_specks() -> None:
    rgba = np.zeros((32, 32, 4), dtype=np.uint8)
    rgba[8:24, 8:24] = (200, 100, 50, 180)  # non-binary alpha
    rgba[2, 2] = (255, 0, 0, 255)  # isolated speck
    rgba[10, 10] = (10, 20, 30, 255)

    palette = ["#C86432", "#0A141E", "#1A1A1A", "#F0F0F0", "#808080"]
    out = snap_sprite(rgba, palette_hex=palette, remove_specks=True)
    assert out.shape == (32, 32, 4)
    assert set(np.unique(out[:, :, 3])).issubset({0, 255})
    # Transparent RGB must be zero.
    assert np.all(out[:, :, :3][out[:, :, 3] == 0] == 0)
    # Speck removed.
    assert out[2, 2, 3] == 0
    # Opaque region remains.
    assert out[12, 12, 3] == 255


def test_all_24_recipes_pass_gates() -> None:
    ids = list_recipe_ids()
    assert len(ids) == 24
    for recipe_id in ids:
        for view in ("side", "topdown"):
            kwargs = {"seed": 7, "view": view, "biome": "dungeon", "color": "blue"}
            if recipe_id.startswith(("character.", "monster.")):
                kwargs.update({"facing": "right", "pose": "idle", "item": "sword"})
            if recipe_id.startswith("ornament."):
                kwargs["view"] = "ui_flat"
            if "cliff" in recipe_id:
                kwargs["view"] = "side"
            out = ALL_RECIPES[recipe_id](**kwargs)
            assert isinstance(out, RecipeOutput)
            assert out.rgba_32.shape == (32, 32, 4)
            assert out.blockout_parts
            assert all(isinstance(p, BlockoutPart) for p in out.blockout_parts)
            validate_recipe_output(out)


def test_tile_seamless_modulo_edges() -> None:
    out = ALL_RECIPES["tile.forest_grass"](seed=3, view="topdown", biome="forest")
    rgba = out.rgba_32
    assert np.array_equal(rgba[0, :, :3], rgba[31, :, :3])
    assert np.array_equal(rgba[:, 0, :3], rgba[:, 31, :3])
    assert float((rgba[:, :, 3] == 255).mean()) == 1.0
    validate_recipe_output(out)


def test_character_palette_swap_and_facing() -> None:
    a = ALL_RECIPES["character.knight"](seed=1, color="red", facing="right", item="sword")
    b = ALL_RECIPES["character.knight"](seed=1, color="blue", facing="left", item="shield")
    validate_recipe_output(a)
    validate_recipe_output(b)
    assert a.tags["color"] == "red"
    assert b.tags["facing"] == "left"
    # Different primary palettes should change pixels.
    assert not np.array_equal(a.rgba_32, b.rgba_32)


def test_gate_rejects_edge_clipping_foreground() -> None:
    rgba = np.zeros((32, 32, 4), dtype=np.uint8)
    rgba[0:20, 5:25] = (40, 80, 120, 255)
    # Force >=4 colors.
    rgba[2, 6] = (200, 50, 50, 255)
    rgba[3, 7] = (50, 200, 50, 255)
    rgba[4, 8] = (50, 50, 200, 255)
    rgba[5, 9] = (200, 200, 50, 255)
    out = RecipeOutput(
        rgba_32=snap_sprite(rgba, remove_specks=False),
        tags={"type": "character", "view": "side", "biome": "dungeon"},
        recipe_id="test.clip",
        seed=0,
    )
    with pytest.raises(GateError, match="Gate2 clipping"):
        validate_recipe_output(out)


def test_export_contact_sheet_8x8(tmp_path: Path) -> None:
    outputs = [
        ALL_RECIPES[rid](seed=i, view="side" if i % 2 == 0 else "topdown")
        for i, rid in enumerate(list_recipe_ids())
    ]
    # Pad to 64 with repeats for a full sheet.
    while len(outputs) < 64:
        outputs.append(outputs[len(outputs) % 24])
    path = tmp_path / "sheet.png"
    export_contact_sheet(outputs[:64], path, scale=4)
    assert path.exists()
    img = Image.open(path)
    assert img.size == (8 * 32 * 4, 8 * 32 * 4)


def test_silhouettes_compile_into_icon_rag_index() -> None:
    names = list_silhouette_names()
    assert len(names) == 30
    assert "girl in dress" in names
    assert "teddy bear" in names
    assert "carriage" in names

    index = build_silhouette_index(encode_fn=mock_text_encoder)
    assert isinstance(index, IconRAGIndex)
    assert index.size == 30
    assert index.masks.shape == (30, 32, 32)
    assert index.embs_q.dtype == np.int8
    hits = index.search("girl in dress", encode_fn=mock_text_encoder, top_k=1)
    assert hits[0][0] == "girl in dress"
    assert set(np.unique(hits[0][2])).issubset({0, 255})


def test_generate_batch_smoke_small(tmp_path: Path) -> None:
    summary = generate_batch(24, seed=11, out_dir=tmp_path / "smoke")
    assert summary["count"] == 24
    assert (tmp_path / "smoke" / "manifest.jsonl").exists()
    assert (tmp_path / "smoke" / "shunya_icons.npz").exists()
    assert (tmp_path / "smoke" / "sheets" / "contact_00.png").exists()
    loaded = IconRAGIndex.load(tmp_path / "smoke" / "shunya_icons.npz")
    assert loaded.size == 30
