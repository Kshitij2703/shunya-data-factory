"""CLI: generate snapped/gated sprites, manifest, contact sheets, icon index."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from shunya_factory.gates import GateError, export_contact_sheet, validate_recipe_output
from shunya_factory.recipes import ALL_RECIPES, build_silhouette_index, list_recipe_ids
from shunya_factory.schema import RecipeOutput
from shunya_factory.snap import snap_sprite
from shunya_rag.index import mock_text_encoder

VIEWS = ("side", "topdown")
BIOMES = ("dungeon", "forest", "village")
COLORS = ("red", "blue", "green", "gold", "silver", "purple", "pink", "brown", "cyan", "orange")
FACINGS = ("left", "right")
POSES = ("idle", "walk", "attack", "cast", "hurt", "open", "closed")
ITEMS = ("sword", "staff", "bow", "dagger", "shield", "none")


def _perturb_kwargs(recipe_id: str, rng: random.Random) -> dict:
    kwargs: dict = {
        "view": rng.choice(VIEWS),
        "biome": rng.choice(BIOMES),
        "color": rng.choice(COLORS),
    }
    if recipe_id.startswith(("character.", "monster.")):
        kwargs["facing"] = rng.choice(FACINGS)
        kwargs["pose"] = rng.choice(("idle", "walk", "attack", "cast", "hurt"))
        kwargs["item"] = rng.choice(ITEMS)
    elif recipe_id == "item.treasure_chest":
        kwargs["pose"] = rng.choice(("open", "closed"))
    elif recipe_id.startswith("tile"):
        kwargs["view"] = "topdown" if "shoreline" not in recipe_id and "cliff" not in recipe_id else kwargs["view"]
        if "cliff" in recipe_id:
            kwargs["view"] = "side"
    elif recipe_id.startswith("ornament."):
        kwargs["view"] = "ui_flat"
    return kwargs


def generate_batch(
    count: int,
    seed: int,
    out_dir: Path,
    *,
    contact_scale: int = 4,
) -> dict:
    """Generate ``count`` sprites into ``out_dir``; return summary stats."""
    out_dir.mkdir(parents=True, exist_ok=True)
    png_dir = out_dir / "png"
    png_dir.mkdir(parents=True, exist_ok=True)
    sheets_dir = out_dir / "sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    recipe_ids = list_recipe_ids()
    manifest_path = out_dir / "manifest.jsonl"
    passed: list[RecipeOutput] = []
    failures = 0
    attempts = 0

    with manifest_path.open("w", encoding="utf-8") as manifest:
        while len(passed) < count and attempts < count * 20:
            attempts += 1
            recipe_id = recipe_ids[attempts % len(recipe_ids)]
            # Prefer cycling recipes, with random perturbations.
            if attempts > count:
                recipe_id = rng.choice(recipe_ids)
            local_seed = seed + attempts * 9973
            kwargs = _perturb_kwargs(recipe_id, rng)
            try:
                out = ALL_RECIPES[recipe_id](seed=local_seed, **kwargs)
                # Re-snap defensively before gates.
                palette = None
                out = RecipeOutput(
                    rgba_32=snap_sprite(out.rgba_32, palette_hex=palette, remove_specks=True),
                    guide_rgba=out.guide_rgba,
                    tags=out.tags,
                    blockout_parts=out.blockout_parts,
                    recipe_id=out.recipe_id,
                    seed=out.seed,
                )
                # Tiles must remain fully opaque after speck removal.
                if out.tags.get("type") in {"tile", "tile_edge"}:
                    rgba = np.asarray(out.rgba_32).copy()
                    rgba[:, :, 3] = 255
                    rgba[31, :, :3] = rgba[0, :, :3]
                    rgba[:, 31, :3] = rgba[:, 0, :3]
                    rgba[31, 31, :3] = rgba[0, 0, :3]
                    out = out.model_copy(update={"rgba_32": rgba})
                validate_recipe_output(out)
            except (GateError, Exception):
                failures += 1
                continue

            idx = len(passed)
            filename = f"{idx:04d}_{out.recipe_id.replace('.', '_')}_s{out.seed}.png"
            png_path = png_dir / filename
            Image.fromarray(out.rgba_32, mode="RGBA").save(png_path)
            record = {
                "index": idx,
                "file": str(png_path.relative_to(out_dir)),
                "recipe_id": out.recipe_id,
                "seed": out.seed,
                "tags": out.tags,
            }
            manifest.write(json.dumps(record) + "\n")
            passed.append(out)

    if len(passed) < count:
        raise RuntimeError(
            f"only generated {len(passed)}/{count} passing sprites "
            f"after {attempts} attempts ({failures} failures)"
        )

    # Contact sheets in 8x8 chunks.
    sheet_paths: list[str] = []
    for sheet_i, start in enumerate(range(0, len(passed), 64)):
        chunk = passed[start : start + 64]
        sheet_path = sheets_dir / f"contact_{sheet_i:02d}.png"
        export_contact_sheet(chunk, sheet_path, scale=contact_scale)
        sheet_paths.append(str(sheet_path.relative_to(out_dir)))

    # Build silhouette icon index for RAG.
    index = build_silhouette_index(encode_fn=mock_text_encoder)
    icons_path = out_dir / "shunya_icons.npz"
    index.save(icons_path)

    summary = {
        "count": len(passed),
        "seed": seed,
        "attempts": attempts,
        "failures": failures,
        "recipes": sorted(set(o.recipe_id for o in passed)),
        "sheets": sheet_paths,
        "icons": str(icons_path.relative_to(out_dir)),
        "manifest": str(manifest_path.relative_to(out_dir)),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def copy_preview_sheet(smoke_dir: Path, preview_path: Path) -> Path:
    """Copy the first 8x8 contact sheet into docs/previews for PR review."""
    src = smoke_dir / "sheets" / "contact_00.png"
    if not src.exists():
        raise FileNotFoundError(f"missing contact sheet: {src}")
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, preview_path)
    return preview_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Shunya offline sprite factory")
    parser.add_argument("--count", type=int, default=64, help="number of passing sprites")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed")
    parser.add_argument(
        "--out_dir",
        type=str,
        default="data/factory_out",
        help="output directory (ignored by git under data/)",
    )
    parser.add_argument(
        "--preview",
        type=str,
        default="",
        help="optional path to copy the first contact sheet (e.g. docs/previews/smoke_contact_sheet.png)",
    )
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    summary = generate_batch(args.count, args.seed, out_dir)
    print(json.dumps(summary, indent=2))
    if args.preview:
        preview = copy_preview_sheet(out_dir, Path(args.preview))
        print(f"preview_copied={preview}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
