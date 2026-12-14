# Shunya Data Factory

Offline-first synthetic data, RAG, and tool-RL helpers for Shunya’s pixel / blockout pipeline.

## Setup

```bash
python3 -m pip install -e ".[dev]"
```

## Tests

```bash
python3 -m pytest
```

## Package

- `shunya_rag.schemas` — `AssetRef`, `BlockoutPart`, `EntityRecord`, `ExperienceRecord`
- `shunya_rag.index` — quantized `IconRAGIndex` + BGE / mock encoders
- `shunya_rag.canvas_blockout` — slot composition and rough-blob guides
- `shunya_rag.reward` — layout reward scoring
- `shunya_rag.memory` — entity + experience project memory
- `shunya_factory` — 24 parameterized 32×32 recipes, snap/gates, silhouettes, CLI

## Factory smoke run

```bash
python3 -m shunya_factory.run_factory --count 200 --seed 0 --out_dir data/smoke_200 \
  --preview docs/previews/smoke_contact_sheet.png
```

## Tool-RL trajectories

```bash
python3 -m shunya_tools.trajectory_gen --count 500 --seed 0 --out data/rl_trajectories.jsonl
```

## Phase 0 full local / Kaggle / Azure sprite dataset (2,100)

```bash
# 24 recipes × ~87–88 seeds ≈ 2,100 gated sprites + sheets + icon index
python3 -m shunya_factory.run_factory --count 2100 --seed 0 --out_dir data/phase0_2100 \
  --preview docs/previews/phase0_contact_sheet.png

# Optional: refresh tool-RL trajectories alongside the sprite dump
python3 -m shunya_tools.trajectory_gen --count 500 --seed 0 --out data/rl_trajectories.jsonl
```
