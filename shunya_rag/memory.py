"""Persistent project memory for entities and layout experiences."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from shunya_rag.index import EncodeFn, dequantize_embeddings, quantize_unit_embeddings
from shunya_rag.schemas import BlockoutPart, BlockoutSlot, EntityRecord, ExperienceRecord


class ProjectMemory:
    """Filesystem-backed entity + experience store for few-shot layout replay."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.entities_path = self.root / "entities.json"
        self.experiences_json_path = self.root / "experiences.json"
        self.experiences_npz_path = self.root / "experiences.npz"
        self._entities: dict[str, EntityRecord] = {}
        self._experiences: list[ExperienceRecord] = []
        self._embs_q: np.ndarray = np.zeros((0, 0), dtype=np.int8)
        self._scales: np.ndarray = np.zeros((0,), dtype=np.float32)
        self._load()

    def _load(self) -> None:
        if self.entities_path.exists():
            raw = json.loads(self.entities_path.read_text(encoding="utf-8"))
            self._entities = {
                key: EntityRecord.model_validate(val) for key, val in raw.items()
            }
        if self.experiences_json_path.exists():
            raw_exp = json.loads(self.experiences_json_path.read_text(encoding="utf-8"))
            self._experiences = [ExperienceRecord.model_validate(item) for item in raw_exp]
        if self.experiences_npz_path.exists() and self._experiences:
            data = np.load(self.experiences_npz_path)
            self._embs_q = np.asarray(data["embs_q"], dtype=np.int8)
            self._scales = np.asarray(data["scales"], dtype=np.float32)
        elif self._experiences:
            # JSON present without embeddings — rebuild on next log/retrieve.
            self._embs_q = np.zeros((0, 0), dtype=np.int8)
            self._scales = np.zeros((0,), dtype=np.float32)

    def _persist_entities(self) -> None:
        payload = {eid: rec.model_dump(mode="json") for eid, rec in self._entities.items()}
        self.entities_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _persist_experiences(self) -> None:
        payload = [rec.model_dump(mode="json") for rec in self._experiences]
        self.experiences_json_path.write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )
        if self._embs_q.size > 0 and len(self._experiences) == self._embs_q.shape[0]:
            np.savez_compressed(
                self.experiences_npz_path,
                embs_q=self._embs_q,
                scales=self._scales,
            )
        elif self.experiences_npz_path.exists() and not self._experiences:
            self.experiences_npz_path.unlink()

    def save_entity(self, entity: EntityRecord) -> None:
        """Insert or replace an entity record."""
        self._entities[entity.entity_id] = entity
        self._persist_entities()

    def get_entity(self, entity_id: str) -> EntityRecord | None:
        """Return an entity by id, or ``None`` if missing."""
        return self._entities.get(entity_id)

    def swap_entity_part(
        self,
        entity_id: str,
        slot: BlockoutSlot,
        new_part: BlockoutPart,
    ) -> EntityRecord:
        """Replace the part occupying ``slot`` (or append if absent)."""
        entity = self._entities.get(entity_id)
        if entity is None:
            raise KeyError(f"unknown entity_id: {entity_id}")
        if new_part.slot != slot:
            new_part = new_part.model_copy(update={"slot": slot})

        parts = list(entity.parts)
        replaced = False
        for i, part in enumerate(parts):
            if part.slot == slot:
                parts[i] = new_part
                replaced = True
                break
        if not replaced:
            parts.append(new_part)

        updated = entity.model_copy(update={"parts": parts})
        self._entities[entity_id] = updated
        self._persist_entities()
        return updated

    def log_experience(self, experience: ExperienceRecord, encode_fn: EncodeFn) -> None:
        """Append an experience and update quantized prompt embeddings."""
        emb = np.asarray(encode_fn([experience.prompt]), dtype=np.float32)
        if emb.shape[0] != 1:
            raise ValueError("encode_fn must return one embedding for the prompt")
        q, s = quantize_unit_embeddings(emb)

        self._experiences.append(experience)
        if self._embs_q.size == 0:
            self._embs_q = q
            self._scales = s
        else:
            if q.shape[1] != self._embs_q.shape[1]:
                raise ValueError("embedding dimension mismatch for experiences")
            self._embs_q = np.concatenate([self._embs_q, q], axis=0)
            self._scales = np.concatenate([self._scales, s], axis=0)
        self._persist_experiences()

    def retrieve_few_shot_layouts(
        self,
        prompt: str,
        encode_fn: EncodeFn,
        top_k: int = 3,
        min_reward: float = 0.7,
    ) -> list[ExperienceRecord]:
        """Return top-k past layouts by prompt similarity with ``reward >= min_reward``."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if not self._experiences:
            return []

        # Ensure embeddings exist / match experience count.
        if self._embs_q.shape[0] != len(self._experiences):
            prompts = [exp.prompt for exp in self._experiences]
            embs = np.asarray(encode_fn(prompts), dtype=np.float32)
            self._embs_q, self._scales = quantize_unit_embeddings(embs)
            self._persist_experiences()

        eligible = [
            i for i, exp in enumerate(self._experiences) if exp.reward >= min_reward
        ]
        if not eligible:
            return []

        q = np.asarray(encode_fn([prompt]), dtype=np.float32)[0]
        q_norm = float(np.linalg.norm(q))
        if q_norm <= 0:
            return []
        q_unit = q / q_norm

        corpus = dequantize_embeddings(self._embs_q[eligible], self._scales[eligible])
        norms = np.linalg.norm(corpus, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        scores = (corpus / norms) @ q_unit

        k = min(top_k, len(eligible))
        order = np.argsort(-scores)[:k]
        return [self._experiences[eligible[int(i)]] for i in order]

    def list_entities(self) -> Sequence[EntityRecord]:
        return list(self._entities.values())

    def list_experiences(self) -> Sequence[ExperienceRecord]:
        return list(self._experiences)
