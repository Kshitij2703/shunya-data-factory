"""Icon RAG index with symmetric per-vector int8 quantized embeddings."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

EncodeFn = Callable[[Sequence[str]], np.ndarray]

SPRITE_SIZE = 32
_INT8_MAX = 127


def quantize_unit_embeddings(embs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """L2-normalize then symmetrically quantize each vector to int8.

    Returns
    -------
    embs_q:
        ``[N, D]`` int8 codes in ``[-127, 127]``.
    scales:
        ``[N]`` float32 dequant scales so ``emb ≈ embs_q * scales[:, None]``.
    """
    arr = np.asarray(embs, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"embeddings must be 2-D [N, D], got shape {arr.shape}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    unit = arr / norms
    abs_max = np.max(np.abs(unit), axis=1)
    scales = (abs_max / float(_INT8_MAX)).astype(np.float32)
    scales = np.maximum(scales, 1e-12)
    codes = np.clip(np.round(unit / scales[:, None]), -_INT8_MAX, _INT8_MAX).astype(np.int8)
    return codes, scales


def dequantize_embeddings(embs_q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Reconstruct float embeddings from int8 codes and per-vector scales."""
    q = np.asarray(embs_q, dtype=np.float32)
    s = np.asarray(scales, dtype=np.float32).reshape(-1)
    if q.ndim != 2:
        raise ValueError(f"embs_q must be 2-D [N, D], got shape {q.shape}")
    if s.shape[0] != q.shape[0]:
        raise ValueError("scales length must match number of embedding rows")
    return q * s[:, None]


def mock_text_encoder(texts: Sequence[str]) -> np.ndarray:
    """Deterministic offline encoder for unit tests (no network / model weights)."""
    dim = 64
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, text in enumerate(texts):
        # Stable hash-bag over lowercase tokens + character n-grams.
        lowered = text.lower().strip()
        tokens = [t for t in lowered.replace("-", " ").replace("_", " ").split() if t]
        features: list[str] = list(tokens)
        compact = "".join(ch for ch in lowered if ch.isalnum())
        for n in (2, 3):
            if len(compact) >= n:
                features.extend(compact[j : j + n] for j in range(len(compact) - n + 1))
        if not features:
            features = ["empty"]
        for feat in features:
            # FNV-1a style mix into a few dimensions.
            h = 2166136261
            for ch in feat:
                h ^= ord(ch)
                h = (h * 16777619) & 0xFFFFFFFF
            idx = h % dim
            sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
            out[i, idx] += sign
            out[i, (idx * 7 + 13) % dim] += 0.5 * sign
        norm = float(np.linalg.norm(out[i]))
        if norm > 0:
            out[i] /= norm
        else:
            out[i, 0] = 1.0
    return out


def get_bge_encoder(
    cache_dir: str = ".cache/fastembed",
    local_files_only: bool = False,
) -> EncodeFn:
    """Return a BGE-small encoder via fastembed, or fall back to the mock encoder."""
    try:
        from fastembed import TextEmbedding

        model = TextEmbedding(
            model_name="BAAI/bge-small-en-v1.5",
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )

        def encode(texts: Sequence[str]) -> np.ndarray:
            vectors = list(model.embed(list(texts)))
            return np.asarray(vectors, dtype=np.float32)

        return encode
    except Exception:
        # Offline / missing weights: keep unit tests and local iteration unblocked.
        return mock_text_encoder


def _label_from_path(path: Path) -> str:
    stem = path.stem.replace("_", " ").replace("-", " ").strip()
    return " ".join(stem.split())


def _load_alpha_mask(path: Path) -> np.ndarray:
    """Load a PNG as 32x32 binary alpha mask (0 or 255)."""
    with Image.open(path) as img:
        rgba = img.convert("RGBA").resize(
            (SPRITE_SIZE, SPRITE_SIZE),
            resample=Image.Resampling.NEAREST,
        )
    arr = np.asarray(rgba, dtype=np.uint8)
    alpha = arr[:, :, 3]
    return np.where(alpha > 0, np.uint8(255), np.uint8(0)).astype(np.uint8)


class IconRAGIndex:
    """In-memory icon index with quantized text embeddings and alpha masks."""

    def __init__(self) -> None:
        self.names: list[str] = []
        self.masks: np.ndarray = np.zeros((0, SPRITE_SIZE, SPRITE_SIZE), dtype=np.uint8)
        self.embs_q: np.ndarray = np.zeros((0, 0), dtype=np.int8)
        self.scales: np.ndarray = np.zeros((0,), dtype=np.float32)

    @property
    def size(self) -> int:
        return len(self.names)

    def build_from_items(
        self,
        items: Sequence[tuple[str, np.ndarray]],
        encode_fn: EncodeFn,
    ) -> IconRAGIndex:
        """Build index from ``(name, mask)`` pairs. Masks must be ``[32, 32] uint8``."""
        if not items:
            raise ValueError("items must be non-empty")
        names: list[str] = []
        masks: list[np.ndarray] = []
        for name, mask in items:
            arr = np.asarray(mask)
            if arr.shape != (SPRITE_SIZE, SPRITE_SIZE):
                raise ValueError(f"mask for {name!r} must be 32x32, got {arr.shape}")
            if arr.dtype != np.uint8:
                arr = arr.astype(np.uint8)
            names.append(str(name))
            masks.append(np.where(arr > 0, np.uint8(255), np.uint8(0)).astype(np.uint8))

        embs = np.asarray(encode_fn(names), dtype=np.float32)
        if embs.shape[0] != len(names):
            raise ValueError("encode_fn must return one embedding per name")
        embs_q, scales = quantize_unit_embeddings(embs)

        self.names = names
        self.masks = np.stack(masks, axis=0).astype(np.uint8)
        self.embs_q = embs_q
        self.scales = scales
        return self

    def build_from_folder(self, folder: str | Path, encode_fn: EncodeFn) -> IconRAGIndex:
        """Index all ``.png`` files under ``folder`` (non-recursive)."""
        root = Path(folder)
        if not root.is_dir():
            raise FileNotFoundError(f"folder not found: {root}")
        paths = sorted(p for p in root.iterdir() if p.suffix.lower() == ".png")
        if not paths:
            raise ValueError(f"no .png files in {root}")
        items = [(_label_from_path(p), _load_alpha_mask(p)) for p in paths]
        return self.build_from_items(items, encode_fn)

    def save(self, path: str | Path) -> None:
        """Persist index arrays via ``np.savez_compressed``."""
        if self.size == 0:
            raise ValueError("cannot save an empty index")
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            names=np.asarray(self.names, dtype=object),
            masks=self.masks,
            embs_q=self.embs_q,
            scales=self.scales,
        )

    @classmethod
    def load(cls, path: str | Path) -> IconRAGIndex:
        """Load a previously saved index."""
        data = np.load(Path(path), allow_pickle=True)
        index = cls()
        index.names = [str(n) for n in data["names"].tolist()]
        index.masks = np.asarray(data["masks"], dtype=np.uint8)
        index.embs_q = np.asarray(data["embs_q"], dtype=np.int8)
        index.scales = np.asarray(data["scales"], dtype=np.float32)
        return index

    def search(
        self,
        query: str,
        encode_fn: EncodeFn,
        top_k: int = 3,
    ) -> list[tuple[str, float, np.ndarray]]:
        """Return top-k ``(name, score, mask)`` hits by cosine similarity."""
        if self.size == 0:
            raise ValueError("index is empty")
        if top_k < 1:
            raise ValueError("top_k must be >= 1")

        q = np.asarray(encode_fn([query]), dtype=np.float32)
        if q.shape[0] != 1:
            raise ValueError("encode_fn must return a single query embedding")
        q_vec = q[0]
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm <= 0:
            raise ValueError("query embedding has zero norm")
        q_unit = q_vec / q_norm

        corpus = dequantize_embeddings(self.embs_q, self.scales)
        corpus_norms = np.linalg.norm(corpus, axis=1, keepdims=True)
        corpus_norms = np.maximum(corpus_norms, 1e-12)
        corpus_unit = corpus / corpus_norms
        scores = corpus_unit @ q_unit

        k = min(top_k, self.size)
        # Argpartition then sort the shortlist for stable top-k.
        if k < self.size:
            candidate_idx = np.argpartition(-scores, kth=k - 1)[:k]
        else:
            candidate_idx = np.arange(self.size)
        candidate_idx = candidate_idx[np.argsort(-scores[candidate_idx])]

        results: list[tuple[str, float, np.ndarray]] = []
        for idx in candidate_idx:
            i = int(idx)
            results.append((self.names[i], float(scores[i]), self.masks[i].copy()))
        return results

    def as_dict(self) -> dict[str, Any]:
        """Debug helper."""
        return {
            "names": list(self.names),
            "masks_shape": tuple(self.masks.shape),
            "embs_q_shape": tuple(self.embs_q.shape),
            "scales_shape": tuple(self.scales.shape),
        }
