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
    RefreshReport,
    RetractReport,
    SearchHit,
    Simpac,
    SimpacSession,
    StaleItem,
    SyncReport,
    TaintReport,
    WriteResult,
)

__version__ = "0.2.3"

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
    "SyncReport",
    "RefreshReport",
    "__version__",
]
