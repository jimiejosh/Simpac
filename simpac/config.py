"""Configuration and toggleable cognitive modes for Simpac v0.2."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional, Tuple
from urllib.parse import urlsplit, urlunsplit


class ReplyMode(str, Enum):
    """How Simpac formats responses in ASK / Reply mode."""

    DATA = "data"
    ENGLISH_EXTRACTIVE = "english_extractive"
    ENGLISH_LLM = "english_llm"


class TrustLevel(str, Enum):
    """Channel-enforced trust tiers for Simpac records."""

    VERIFIED = "verified"
    UNVERIFIED = "unverified"
    QUARANTINED = "quarantined"
    RETRACTED = "retracted"


class RecordStatus(str, Enum):
    """Lifecycle status of a Simpac record."""

    ACTIVE = "active"
    QUARANTINED = "quarantined"
    RETRACTED = "retracted"
    SUPERSEDED = "superseded"


class EmbeddingMismatchError(RuntimeError):
    """Raised when opening an existing database with a conflicting embedding model."""


def _redact_url(url: Optional[str]) -> Optional[str]:
    """Strip credentials and query parameters before exposing URLs in config snapshots."""
    if not url:
        return None
    try:
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        netloc = f"{host}:{parsed.port}" if parsed.port else host
        return urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))
    except Exception:
        return "<redacted>"


@dataclass
class SimpacConfig:
    """Runtime configuration and toggleable modes for a Simpac database.

    Core runs with zero third-party dependencies (FTS5 + pure-stdlib lexical/trigram
    vectors). Install `simpac[semantic]` to enable local ONNX neural embeddings lazily.
    """

    # Core semantic, graph & recall modes
    semantics: bool = True
    fuzzy_recall: bool = False        # Opt-in bounded typo recall (keeps default recall sub-ms)
    memory_decay: bool = False        # Opt-in Ebbinghaus decay + access reinforcement
    auto_graph: bool = True

    # Embedding model settings (lazy-loaded only when `simpac[semantic]` is installed)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    use_onnx_embeddings: bool = True
    strict_embedding_lock: bool = True
    cache_dir: Optional[str] = None
    allow_custom_models: bool = False

    # Auto-relationship graph settings
    graph_similarity_threshold: float = 0.58
    graph_max_links_per_record: int = 6
    graph_expansion_hops: int = 1

    # Contradiction detection settings (zero-LLM write-time check)
    detect_contradictions: bool = True
    contradiction_overlap_threshold: float = 0.35
    contradiction_kinds: Tuple[str, ...] = ("fact", "rule", "constraint", "preference")
    contradict_same_source_ref: bool = False

    # Memory decay settings (active only when memory_decay=True)
    decay_half_life_hours: float = 168.0
    decay_access_boost: float = 0.35
    decay_prune_threshold: float = 0.05

    # Reply / Ask mode settings
    reply_mode: ReplyMode = ReplyMode.ENGLISH_EXTRACTIVE
    llm_fn: Optional[Callable[[str, str], str]] = None
    ollama_url: Optional[str] = None
    ollama_model: str = "llama3.2"
    allow_remote_llm: bool = False
    max_llm_response_bytes: int = 1_048_576

    def __post_init__(self) -> None:
        if not math.isfinite(self.decay_half_life_hours) or self.decay_half_life_hours <= 0:
            raise ValueError("decay_half_life_hours must be a positive finite number.")
        if not math.isfinite(self.decay_prune_threshold) or not (0.0 < self.decay_prune_threshold < 1.0):
            raise ValueError("decay_prune_threshold must be strictly between 0 and 1.")
        if not math.isfinite(self.graph_similarity_threshold) or not (0.0 <= self.graph_similarity_threshold <= 1.0):
            raise ValueError("graph_similarity_threshold must be between 0 and 1.")
        if not math.isfinite(self.contradiction_overlap_threshold) or not (0.0 <= self.contradiction_overlap_threshold <= 1.0):
            raise ValueError("contradiction_overlap_threshold must be between 0 and 1.")
        if self.max_llm_response_bytes <= 0:
            raise ValueError("max_llm_response_bytes must be positive.")

    def to_dict(self) -> dict:
        return {
            "semantics": self.semantics,
            "fuzzy_recall": self.fuzzy_recall,
            "memory_decay": self.memory_decay,
            "auto_graph": self.auto_graph,
            "embedding_model": self.embedding_model,
            "use_onnx_embeddings": self.use_onnx_embeddings,
            "strict_embedding_lock": self.strict_embedding_lock,
            "graph_similarity_threshold": self.graph_similarity_threshold,
            "graph_max_links_per_record": self.graph_max_links_per_record,
            "graph_expansion_hops": self.graph_expansion_hops,
            "detect_contradictions": self.detect_contradictions,
            "contradiction_kinds": list(self.contradiction_kinds),
            "contradict_same_source_ref": self.contradict_same_source_ref,
            "decay_half_life_hours": self.decay_half_life_hours,
            "decay_access_boost": self.decay_access_boost,
            "decay_prune_threshold": self.decay_prune_threshold,
            "reply_mode": self.reply_mode.value,
            "ollama_url": _redact_url(self.ollama_url),
            "ollama_model": self.ollama_model,
            "allow_remote_llm": self.allow_remote_llm,
        }
