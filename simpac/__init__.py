"""Simpac v0.2: Zero-dependency single-file AI database & anti-poisoning causal memory ledger."""

from .config import (
    EmbeddingMismatchError,
    RecordStatus,
    ReplyMode,
    SimpacConfig,
    TrustLevel,
)
from .engine import (
    AskResponse,
    RecallItem,
    RecallResult,
    RetractReport,
    SearchHit,
    Simpac,
    SimpacSession,
    StaleItem,
    TaintReport,
    WriteResult,
)

__version__ = "0.2.1"

__all__ = [
    "Simpac",
    "SimpacConfig",
    "SimpacSession",
    "ReplyMode",
    "TrustLevel",
    "RecordStatus",
    "EmbeddingMismatchError",
    "SearchHit",
    "AskResponse",
    "WriteResult",
    "TaintReport",
    "RetractReport",
    "RecallItem",
    "RecallResult",
    "StaleItem",
    "__version__",
]
