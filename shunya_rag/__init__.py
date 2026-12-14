"""Offline-first synthetic data, RAG, and tool-RL helpers for Shunya."""

from shunya_rag.canvas_blockout import SLOT_ANCHORS, compose_blockout, degrade_to_rough_blob
from shunya_rag.index import IconRAGIndex, get_bge_encoder, mock_text_encoder
from shunya_rag.memory import ProjectMemory
from shunya_rag.reward import score_blockout
from shunya_rag.schemas import AssetRef, BlockoutPart, EntityRecord, ExperienceRecord

__all__ = [
    "AssetRef",
    "BlockoutPart",
    "EntityRecord",
    "ExperienceRecord",
    "IconRAGIndex",
    "ProjectMemory",
    "SLOT_ANCHORS",
    "compose_blockout",
    "degrade_to_rough_blob",
    "get_bge_encoder",
    "mock_text_encoder",
    "score_blockout",
]
