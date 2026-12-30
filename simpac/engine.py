"""Core Simpac v0.2 engine: SQL + JSON + Content-Synced FTS5 + Anti-Poisoning Causal Ledger + Optional ONNX."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from .config import (
    EmbeddingMismatchError,
    RecordStatus,
    ReplyMode,
    SimpacConfig,
    TrustLevel,
)
from .embeddings import (
    SemanticEmbedder,
    cosine_similarities,
    dot_product,
    fuzzy_token_score,
    tokenize,
    vector_dim,
)
from .reply import EnglishReplySynthesizer
from .storage import SimpacStorage

logger = logging.getLogger("simpac")

_COLLECTION_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")
_SCOPE_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.:/-]{0,127}$")
_RECORD_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_ALLOWED_FILTER_OPS = {"$eq", "$ne", "$gt", "$gte", "$lt", "$lte", "$in", "$contains"}
_ALLOWED_KINDS = {"fact", "rule", "constraint", "failed_attempt", "document", "event", "preference"}

_NEGATION_WORDS = {
    "not", "never", "no", "none", "disable", "disabled", "off",
    "forbid", "forbidden", "avoid", "false", "deprecated", "removed", "ban", "banned",
}
_CONFLICT_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in", "on", "at",
    "for", "with", "by", "from", "and", "or", "but", "it", "this", "that", "use", "using",
    "we", "our", "all", "should", "must", "will", "can",
}
_VALUE_TOKEN_RE = re.compile(r"\b(?:v?\d+(?:\.\d+)*|true|false|enabled|disabled|on|off)\b", re.IGNORECASE)

MAX_EXTRACT_DEPTH = 16
MAX_EXTRACT_CHARS = 32_768
MAX_FUZZY_SCAN_RECORDS = 500
MAX_SEMANTIC_SQL_CALLS = 250
MAX_SYNC_FILE_BYTES = 5 * 1024 * 1024   # 5 MB per synced Markdown/text file
MAX_SYNC_FILES = 500
MAX_HASH_FILE_BYTES = 20 * 1024 * 1024  # 20 MB cap for SHA-256 staleness checks


def validate_collection_name(name: str) -> str:
    if not isinstance(name, str) or not _COLLECTION_RE.match(name):
        raise ValueError(
            "Collection name must be 1 to 64 characters starting with an alphanumeric "
            "(allowed: letters, digits, '_', '.', '-')."
        )
    return name


def validate_scope_name(scope: str) -> str:
    if not isinstance(scope, str) or not _SCOPE_RE.match(scope):
        raise ValueError(
            "Scope must be 1 to 128 characters starting with an alphanumeric "
            "(allowed: letters, digits, '_', '.', ':', '/', '-')."
        )
    return scope


def validate_record_id(record_id: str) -> str:
    if not isinstance(record_id, str) or not _RECORD_ID_RE.match(record_id):
        raise ValueError(
            "Record ID must be 1 to 64 characters (allowed: letters, digits, '_', '-')."
        )
    return record_id


def _sha256_file(path: str | Path) -> Optional[str]:
    try:
        p = Path(path)
        if p.is_symlink() or not p.is_file():
            return None
        if p.stat().st_size > MAX_HASH_FILE_BYTES:
            return None
        h = hashlib.sha256()
        with p.open("rb") as fh:
            while True:
                chunk = fh.read(65_536)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _approx_tokens(text: str) -> int:
    return max(1, (len(text or "") + 3) // 4 + 12)


# ----------------------------------------------------------------------
# Public Result Dataclasses
# ----------------------------------------------------------------------

class _DictLikeMixin:
    """Allow dataclass results to be accessed both as attributes (`x.id`) and dicts (`x['id']`, `x.get(...)`)."""

    def to_dict(self) -> Dict[str, Any]:
        raise NotImplementedError

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def keys(self):
        return self.to_dict().keys()

    def items(self):
        return self.to_dict().items()

    def __iter__(self):
        return iter(self.to_dict())


@dataclass
class SearchHit(_DictLikeMixin):
    """A single ranked result returned by Simpac hybrid search."""

    id: str
    collection: str
    content: str
    data: Dict[str, Any]
    tags: List[str]
    score: float
    semantic_score: float = 0.0
    keyword_score: float = 0.0
    fuzzy_score: float = 0.0
    decay_factor: float = 1.0
    via_graph: bool = False
    pinned: bool = False
    importance: float = 1.0
    access_count: int = 0
    scope: str = "default"
    kind: str = "fact"
    trust: str = "verified"
    status: str = "active"
    source_channel: str = "app"
    source_ref: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "collection": self.collection,
            "scope": self.scope,
            "kind": self.kind,
            "trust": self.trust,
            "status": self.status,
            "source_channel": self.source_channel,
            "source_ref": self.source_ref,
            "content": self.content,
            "data": self.data,
            "tags": self.tags,
            "score": round(self.score, 4),
            "semantic_score": round(self.semantic_score, 4),
            "keyword_score": round(self.keyword_score, 4),
            "fuzzy_score": round(self.fuzzy_score, 4),
            "decay_factor": round(self.decay_factor, 4),
            "via_graph": self.via_graph,
            "pinned": self.pinned,
            "importance": self.importance,
            "access_count": self.access_count,
        }


@dataclass
class AskResponse:
    """Response from Simpac ASK / Reply mode."""

    prompt: str
    answer: str
    hits: List[SearchHit]
    mode: str
    confidence: float
    graph_links_used: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prompt": self.prompt,
            "answer": self.answer,
            "mode": self.mode,
            "confidence": round(self.confidence, 4),
            "graph_links_used": self.graph_links_used,
            "hits": [h.to_dict() for h in self.hits],
        }


@dataclass
class WriteResult(_DictLikeMixin):
    """Structured result from `commit_verified()` or `record_agent()`."""

    id: str
    scope: str
    kind: str
    trust: str
    status: str
    source_channel: str
    derived_from: List[str] = field(default_factory=list)
    conflicts: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "scope": self.scope,
            "kind": self.kind,
            "trust": self.trust,
            "status": self.status,
            "source_channel": self.source_channel,
            "derived_from": self.derived_from,
            "conflicts": self.conflicts,
        }


@dataclass
class TaintReport:
    """Causal taint analysis report with selective preservation."""

    root_id: str
    tainted_ids: List[str]
    preserved_ids: List[str]
    paths: Dict[str, str]
    max_depth: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "root_id": self.root_id,
            "tainted_ids": self.tainted_ids,
            "preserved_ids": self.preserved_ids,
            "paths": self.paths,
            "max_depth": self.max_depth,
        }


@dataclass
class RetractReport:
    """Result of surgical taint-aware retraction."""

    root_id: str
    cascade: str
    retracted_ids: List[str]
    quarantined_ids: List[str]
    preserved_ids: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "root_id": self.root_id,
            "cascade": self.cascade,
            "retracted_ids": self.retracted_ids,
            "quarantined_ids": self.quarantined_ids,
            "preserved_ids": self.preserved_ids,
        }


@dataclass
class RecallItem(_DictLikeMixin):
    """A budget-packed memory item returned by `recall()`."""

    id: str
    scope: str
    kind: str
    trust: str
    status: str
    content: str
    score: float
    conflicts: List[str] = field(default_factory=list)
    derived_from: List[str] = field(default_factory=list)
    source_ref: Optional[str] = None
    approx_tokens: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "scope": self.scope,
            "kind": self.kind,
            "trust": self.trust,
            "status": self.status,
            "content": self.content,
            "score": round(self.score, 4),
            "conflicts": self.conflicts,
            "derived_from": self.derived_from,
            "source_ref": self.source_ref,
            "approx_tokens": self.approx_tokens,
        }


@dataclass
class RecallResult:
    """Scoped, token-budgeted recall payload for AI agents."""

    recall_id: str
    query: str
    scope: Optional[str]
    items: List[RecallItem]
    used_tokens: int
    budget_tokens: int
    truncated: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "recall_id": self.recall_id,
            "query": self.query,
            "scope": self.scope,
            "used_tokens": self.used_tokens,
            "budget_tokens": self.budget_tokens,
            "truncated": self.truncated,
            "items": [i.to_dict() for i in self.items],
        }


@dataclass
class StaleItem(_DictLikeMixin):
    """A memory anchored to a file whose SHA-256 hash changed or vanished."""

    id: str
    scope: str
    content: str
    source_ref: str
    recorded_hash: str
    current_hash: Optional[str]
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "scope": self.scope,
            "content": self.content,
            "source_ref": self.source_ref,
            "recorded_hash": self.recorded_hash,
            "current_hash": self.current_hash,
            "reason": self.reason,
        }


@dataclass
class SyncReport(_DictLikeMixin):
    """Summary of an idempotent `sync_path()` operation."""

    path: str
    scope: str
    files_scanned: int
    files_synced: int
    files_skipped: int
    chunks_written: int
    chunks_replaced: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "scope": self.scope,
            "files_scanned": self.files_scanned,
            "files_synced": self.files_synced,
            "files_skipped": self.files_skipped,
            "chunks_written": self.chunks_written,
            "chunks_replaced": self.chunks_replaced,
        }


@dataclass
class RefreshReport(_DictLikeMixin):
    """Summary of a `refresh_stale()` operation."""

    files_refreshed: int
    files_missing_retracted: int
    chunks_written: int
    records_retracted: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "files_refreshed": self.files_refreshed,
            "files_missing_retracted": self.files_missing_retracted,
            "chunks_written": self.chunks_written,
            "records_retracted": self.records_retracted,
        }


def _chunk_markdown_text(text: str, max_chars: int = 1200) -> List[Tuple[str, str]]:
    """Split Markdown or plain text into heading-aware chunks [(heading, chunk_text)]."""
    cleaned = (text or "").replace("\r\n", "\n").strip()
    if not cleaned:
        return []
    safe_max = max(200, int(max_chars))

    # Split into heading sections first
    sections: List[Tuple[str, str]] = []
    cur_heading = ""
    cur_lines: List[str] = []
    for line in cleaned.split("\n"):
        if re.match(r"^#{1,6}\s+\S", line):
            if cur_lines:
                body = "\n".join(cur_lines).strip()
                if body:
                    sections.append((cur_heading, body))
            cur_heading = line.lstrip("#").strip()
            cur_lines = [line]
        else:
            cur_lines.append(line)
    if cur_lines:
        body = "\n".join(cur_lines).strip()
        if body:
            sections.append((cur_heading, body))

    chunks: List[Tuple[str, str]] = []
    for heading, body in sections:
        if len(body) <= safe_max:
            chunks.append((heading, body))
            continue
        # Sub-split oversized section by paragraphs
        paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        buf = ""
        for p in paras:
            if len(p) > safe_max:
                if buf:
                    chunks.append((heading, buf))
                    buf = ""
                for i in range(0, len(p), safe_max):
                    piece = p[i : i + safe_max].strip()
                    if piece:
                        chunks.append((heading, piece))
                continue
            if not buf:
                buf = p
            elif len(buf) + 2 + len(p) <= safe_max:
                buf = f"{buf}\n\n{p}"
            else:
                chunks.append((heading, buf))
                buf = p
        if buf:
            chunks.append((heading, buf))
    return chunks


class SimpacSession:
    """Automatic causal read-set tracker (`with db.session('run_42') as s:`).

    Every `s.recall()` records returned IDs into `s.read_set`. Every subsequent
    `s.record_agent()` automatically stores `derived_from` lineage edges pointing
    back to every memory read in this session.
    """

    def __init__(self, db: "Simpac", session_id: Optional[str] = None) -> None:
        self.db = db
        self.session_id = session_id or f"sess_{uuid.uuid4().hex[:12]}"
        self.read_set: List[str] = []

    def __enter__(self) -> "SimpacSession":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        return None

    def recall(self, query: str, **kwargs: Any) -> RecallResult:
        res = self.db.recall(query, session_id=self.session_id, **kwargs)
        for item in res.items:
            if item.id not in self.read_set:
                self.read_set.append(item.id)
        return res

    def search(self, query: str, **kwargs: Any) -> List[SearchHit]:
        hits = self.db.search(query, **kwargs)
        for h in hits:
            if h.id not in self.read_set:
                self.read_set.append(h.id)
        return hits

    def record_agent(
        self,
        text: str,
        *,
        derived_from: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ) -> WriteResult:
        parents = list(dict.fromkeys(list(self.read_set) + list(derived_from or [])))
        return self.db.record_agent(
            text,
            derived_from=parents,
            session_id=self.session_id,
            **kwargs,
        )

    def commit_verified(self, text: str, **kwargs: Any) -> WriteResult:
        return self.db.commit_verified(text, session_id=self.session_id, **kwargs)

    def supersede(self, old_id: str, new_text: str, **kwargs: Any) -> WriteResult:
        return self.db.supersede(old_id, new_text, session_id=self.session_id, **kwargs)


# ----------------------------------------------------------------------
# Document Text Extraction & Fail-Closed Mongo Filters
# ----------------------------------------------------------------------

def _extract_searchable_text(doc: Dict[str, Any]) -> str:
    """Flatten a JSON document's human-readable fields with strict depth and length caps."""
    parts: List[str] = []
    total_chars = 0

    def _walk(val: Any, key_prefix: str = "", depth: int = 0) -> None:
        nonlocal total_chars
        if val is None or depth > MAX_EXTRACT_DEPTH or total_chars >= MAX_EXTRACT_CHARS:
            return
        if isinstance(val, str):
            chunk = val.strip()
            if chunk:
                remaining = MAX_EXTRACT_CHARS - total_chars
                chunk = chunk[:remaining]
                parts.append(chunk)
                total_chars += len(chunk) + 1
        elif isinstance(val, (int, float, bool)):
            chunk = f"{key_prefix} {val}" if key_prefix else str(val)
            parts.append(chunk)
            total_chars += len(chunk) + 1
        elif isinstance(val, list):
            for item in val[:256]:
                if total_chars >= MAX_EXTRACT_CHARS:
                    break
                _walk(item, key_prefix, depth + 1)
        elif isinstance(val, dict):
            for k, v in list(val.items())[:256]:
                if total_chars >= MAX_EXTRACT_CHARS:
                    break
                if not str(k).startswith("_"):
                    _walk(v, str(k), depth + 1)

    _walk(doc)
    return " ".join(parts)


def _safe_compare(val: Any, target: Any, op: str) -> bool:
    if val is None or target is None:
        return False
    try:
        if op == "$gt":
            return bool(val > target)
        if op == "$gte":
            return bool(val >= target)
        if op == "$lt":
            return bool(val < target)
        if op == "$lte":
            return bool(val <= target)
    except TypeError:
        return False
    return False


def _match_mongo_filter(doc: Dict[str, Any], flt: Dict[str, Any]) -> bool:
    """Evaluate a MongoDB-style filter dictionary (fail-closed on unknown operators)."""
    if not isinstance(flt, dict):
        raise ValueError("Filter must be a dictionary.")

    for key, condition in flt.items():
        if not isinstance(key, str) or not key or key.startswith("$"):
            raise ValueError(f"Invalid filter field '{key}'.")

        val: Any = doc
        for part in key.split("."):
            if isinstance(val, dict) and part in val:
                val = val[part]
            else:
                val = None
                break

        if isinstance(condition, dict):
            if not condition:
                raise ValueError(f"Empty operator object for field '{key}'.")
            for op, target in condition.items():
                if op not in _ALLOWED_FILTER_OPS:
                    raise ValueError(f"Unsupported filter operator '{op}'.")
                if op == "$eq":
                    if val != target:
                        return False
                elif op == "$ne":
                    if val == target:
                        return False
                elif op in ("$gt", "$gte", "$lt", "$lte"):
                    if not _safe_compare(val, target, op):
                        return False
                elif op == "$in":
                    if not isinstance(target, (list, tuple, set)):
                        raise ValueError("'$in' operator target must be a list.")
                    if val not in target:
                        return False
                elif op == "$contains":
                    if isinstance(val, str):
                        if str(target).lower() not in val.lower():
                            return False
                    elif isinstance(val, list):
                        if target not in val:
                            return False
                    else:
                        return False
        else:
            if val != condition:
                return False
    return True


def _analyze_contradiction(new_text: str, old_text: str, overlap_threshold: float) -> Optional[Tuple[str, float]]:
    """Zero-LLM deterministic contradiction heuristic between two statements in the same scope."""
    new_toks = {t for t in tokenize(new_text) if len(t) >= 2 and t not in _CONFLICT_STOPWORDS}
    old_toks = {t for t in tokenize(old_text) if len(t) >= 2 and t not in _CONFLICT_STOPWORDS}
    if not new_toks or not old_toks:
        return None

    # Exclude negation/value words when computing topic overlap
    new_topic = new_toks - _NEGATION_WORDS
    old_topic = old_toks - _NEGATION_WORDS
    if not new_topic or not old_topic:
        return None

    inter = new_topic & old_topic
    union = new_topic | old_topic
    jaccard = len(inter) / len(union)
    # Also compute containment relative to the shorter statement
    containment = len(inter) / min(len(new_topic), len(old_topic))
    overlap = max(jaccard, containment * 0.8)

    if overlap < overlap_threshold:
        return None

    # Identical restatement is not a contradiction
    if new_text.strip().lower() == old_text.strip().lower():
        return None

    # Signal 1: Polarity / negation flip on overlapping subject
    new_neg = bool(new_toks & _NEGATION_WORDS)
    old_neg = bool(old_toks & _NEGATION_WORDS)
    if new_neg != old_neg:
        return ("polarity_conflict", round(overlap, 3))

    # Signal 2: Divergent concrete values (ports, versions, numbers, booleans)
    new_vals = {m.group(0).lower() for m in _VALUE_TOKEN_RE.finditer(new_text)}
    old_vals = {m.group(0).lower() for m in _VALUE_TOKEN_RE.finditer(old_text)}
    if new_vals and old_vals and new_vals != old_vals:
        return ("value_conflict", round(overlap, 3))

    return None


# ----------------------------------------------------------------------
# Main Simpac Engine
# ----------------------------------------------------------------------

class Simpac:
    """Zero-dependency single-file AI database & anti-poisoning causal memory ledger."""

    def __init__(
        self,
        path: str | Path = ":memory:",
        config: Optional[SimpacConfig] = None,
    ) -> None:
        self.config = config or SimpacConfig()
        self.storage = SimpacStorage(path)
        self.embedder = SemanticEmbedder(
            model_name=self.config.embedding_model,
            use_onnx=self.config.use_onnx_embeddings,
            cache_dir=self.config.cache_dir,
            allow_custom_models=self.config.allow_custom_models,
        )
        self.synthesizer = EnglishReplySynthesizer(self.config)
        self._commands: Dict[str, Callable[..., Any]] = {}
        self._http_safe_commands: Set[str] = set()
        self._insert_hooks: Dict[str, List[Callable[[Dict[str, Any]], None]]] = {}
        self._query_vec_cache: Dict[str, Any] = {}
        self._cache_lock = threading.Lock()
        self._config_lock = threading.RLock()
        self._sql_semantic_calls = 0
        self._vector_write_enabled = True

        self._check_embedding_lock()
        self._register_sql_extensions()
        self._register_builtin_commands()

    def _check_embedding_lock(self) -> None:
        """Prevent silent cross-model vector-space poisoning across opens."""
        stored_backend = self.storage.get_meta("embedding_backend")
        current_backend = self.embedder.backend

        if stored_backend is None:
            self.storage.set_meta("embedding_backend", current_backend)
            self.storage.set_meta("embedding_dim", str(self.embedder.dim))
            return

        if stored_backend == current_backend:
            return

        # Zero-dep client opening an ONNX DB safely enters pending-vector mode (FTS5 works,
        # new rows store vector=NULL and can be backfilled later via `sync_vectors()`).
        if stored_backend.startswith("onnx:") and not current_backend.startswith("onnx:"):
            self._vector_write_enabled = False
            logger.warning(
                "Database uses '%s' vectors; opening in zero-dep mode with pending_vectors (FTS5 active).",
                stored_backend,
            )
            return

        # Upgrading an earlier stdlib_trigram DB to ONNX or switching between two ONNX models
        if self.config.strict_embedding_lock:
            raise EmbeddingMismatchError(
                f"Database is locked to embedding backend '{stored_backend}', "
                f"but opened with '{current_backend}'. Pass strict_embedding_lock=False "
                "and run `db.sync_vectors(rebuild=True)` to migrate."
            )

    def __enter__(self) -> "Simpac":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        self.storage.close()

    def pack(self, dest_path: str | Path) -> str:
        """Export a clean, self-contained single-file `.simpac` snapshot online."""
        return self.storage.pack(dest_path)

    def session(self, session_id: Optional[str] = None) -> SimpacSession:
        """Start an automatic causal read-set tracking session."""
        return SimpacSession(self, session_id=session_id)

    def sync_vectors(self, *, rebuild: bool = False) -> Dict[str, Any]:
        """Backfill missing vectors (`vector IS NULL`), or rebuild all vectors under current embedder."""
        if rebuild:
            self.storage.set_meta("embedding_backend", self.embedder.backend)
            self.storage.set_meta("embedding_dim", str(self.embedder.dim))
            self._vector_write_enabled = True
            records = self.storage.list_records(limit=5000)
        else:
            if not self._vector_write_enabled:
                raise EmbeddingMismatchError(
                    "Cannot backfill vectors while running in zero-dep pending mode on an ONNX database."
                )
            records = self.storage.list_records(missing_vector=True, limit=5000)

        updated = 0
        for rec in records:
            if rec["content"]:
                vec = self.embedder.embed(rec["content"])
                self.storage.update_record_vector(rec["id"], vec)
                updated += 1
        return {"updated": updated, "backend": self.embedder.backend}

    # ------------------------------------------------------------------
    # SQL Mode (+ Sandboxed Native SEMANTIC() SQL function)
    # ------------------------------------------------------------------

    def _register_sql_extensions(self) -> None:
        def _sql_semantic(text: Any, query: Any) -> float:
            self._sql_semantic_calls += 1
            if self._sql_semantic_calls > MAX_SEMANTIC_SQL_CALLS:
                raise RuntimeError(
                    f"SEMANTIC() exceeded per-query invocation cap ({MAX_SEMANTIC_SQL_CALLS})."
                )
            if text is None or query is None:
                return 0.0
            q_str = str(query)[:2000]
            with self._cache_lock:
                q_vec = self._query_vec_cache.get(q_str)
            if q_vec is None:
                q_vec = self.embedder.embed(q_str)
                with self._cache_lock:
                    if len(self._query_vec_cache) > 128:
                        self._query_vec_cache.clear()
                    self._query_vec_cache[q_str] = q_vec
            t_vec = self.embedder.embed(str(text)[:4096])
            return dot_product(q_vec, t_vec)

        self.storage.conn.create_function("SEMANTIC", 2, _sql_semantic)

    def sql(
        self,
        query: str,
        params: Sequence[Any] = (),
        *,
        read_only: bool = False,
        sandbox: bool = True,
        timeout_seconds: float = 2.0,
        max_rows: int = 1000,
    ) -> List[Dict[str, Any]]:
        """Execute a sandboxed SQL statement (supports `SEMANTIC(column, 'query')`)."""
        with self.storage._lock:
            self._sql_semantic_calls = 0
            return self.storage.execute_sql(
                query,
                params,
                read_only=read_only,
                sandbox=sandbox,
                timeout_seconds=timeout_seconds,
                max_rows=max_rows,
            )

    # ------------------------------------------------------------------
    # Anti-Poisoning Causal Ledger: Channel-Enforced Writes & Lineage
    # ------------------------------------------------------------------

    def commit_verified(
        self,
        text: str,
        *,
        scope: str = "default",
        kind: str = "fact",
        metadata: Optional[Dict[str, Any]] = None,
        tags: Optional[Sequence[str]] = None,
        source_channel: str = "app",
        source_ref: Optional[str] = None,
        source_hash: Optional[str] = None,
        importance: float = 1.0,
        pinned: bool = False,
        collection: str = "memories",
        session_id: Optional[str] = None,
        created_at: Optional[float] = None,
    ) -> WriteResult:
        """Commit a trusted, verified memory via the application/human/CI channel."""
        validate_scope_name(scope)
        if kind not in _ALLOWED_KINDS:
            raise ValueError(f"Unsupported kind '{kind}'. Allowed: {sorted(_ALLOWED_KINDS)}")
        if source_channel not in ("app", "human", "ci"):
            raise ValueError("commit_verified requires source_channel in ('app', 'human', 'ci').")

        resolved_hash = source_hash
        if source_ref and resolved_hash is None:
            resolved_hash = _sha256_file(source_ref)

        doc = dict(metadata) if metadata else {}
        doc["text"] = text
        rid = self.insert(
            collection=collection,
            doc=doc,
            text=text,
            tags=tags,
            scope=scope,
            kind=kind,
            trust=TrustLevel.VERIFIED.value,
            status=RecordStatus.ACTIVE.value,
            source_channel=source_channel,
            source_ref=source_ref,
            source_hash=resolved_hash,
            importance=importance,
            pinned=pinned,
            created_at=created_at,
        )

        conflicts = self._detect_and_link_contradictions(
            rid, text, scope=scope, kind=kind, source_ref=source_ref
        )
        self.storage.log_event(
            "commit_verified",
            record_id=rid,
            session_id=session_id,
            actor=source_channel,
            payload={"scope": scope, "kind": kind, "conflicts": len(conflicts)},
        )
        return WriteResult(
            id=rid,
            scope=scope,
            kind=kind,
            trust=TrustLevel.VERIFIED.value,
            status=RecordStatus.ACTIVE.value,
            source_channel=source_channel,
            derived_from=[],
            conflicts=conflicts,
        )

    def record_agent(
        self,
        text: str,
        *,
        scope: str = "default",
        kind: str = "fact",
        derived_from: Optional[Sequence[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        tags: Optional[Sequence[str]] = None,
        source_channel: str = "agent",
        source_ref: Optional[str] = None,
        source_hash: Optional[str] = None,
        importance: float = 1.0,
        collection: str = "memories",
        session_id: Optional[str] = None,
        created_at: Optional[float] = None,
    ) -> WriteResult:
        """Record an agent-generated memory.

        Channel-enforced security invariant: ALWAYS lands as `trust="unverified"` and
        `pinned=False`. An LLM/agent physically cannot forge `verified` trust here.
        """
        validate_scope_name(scope)
        if kind not in _ALLOWED_KINDS:
            raise ValueError(f"Unsupported kind '{kind}'. Allowed: {sorted(_ALLOWED_KINDS)}")
        if source_channel not in ("agent", "mcp"):
            source_channel = "agent"

        parents = [validate_record_id(p) for p in dict.fromkeys(derived_from or [])]
        resolved_hash = source_hash
        if source_ref and resolved_hash is None:
            resolved_hash = _sha256_file(source_ref)

        doc = dict(metadata) if metadata else {}
        doc["text"] = text
        rid = self.insert(
            collection=collection,
            doc=doc,
            text=text,
            tags=tags,
            scope=scope,
            kind=kind,
            trust=TrustLevel.UNVERIFIED.value,
            status=RecordStatus.ACTIVE.value,
            source_channel=source_channel,
            source_ref=source_ref,
            source_hash=resolved_hash,
            importance=importance,
            pinned=False,
            created_at=created_at,
        )

        if parents:
            self.storage.add_lineage_edges(rid, parents, session_id=session_id or "")

        conflicts = self._detect_and_link_contradictions(
            rid, text, scope=scope, kind=kind, source_ref=source_ref
        )
        self.storage.log_event(
            "record_agent",
            record_id=rid,
            session_id=session_id,
            actor=source_channel,
            payload={
                "scope": scope,
                "kind": kind,
                "derived_from": parents,
                "conflicts": len(conflicts),
            },
        )
        return WriteResult(
            id=rid,
            scope=scope,
            kind=kind,
            trust=TrustLevel.UNVERIFIED.value,
            status=RecordStatus.ACTIVE.value,
            source_channel=source_channel,
            derived_from=parents,
            conflicts=conflicts,
        )

    def promote(self, record_id: str, *, actor: str = "human") -> bool:
        """Promote an unverified or quarantined record to verified + active (app/human channel only)."""
        validate_record_id(record_id)
        rec = self.storage.get_record(record_id)
        if not rec or rec["status"] == RecordStatus.RETRACTED.value:
            return False
        ok = self.storage.update_record_state(
            record_id,
            trust=TrustLevel.VERIFIED.value,
            status=RecordStatus.ACTIVE.value,
        )
        if ok:
            self.storage.log_event("promote", record_id=record_id, actor=actor)
        return ok

    def quarantine(self, record_id: str, *, reason: str = "", actor: str = "human") -> bool:
        """Move a record into quarantine (excluded from default recall without deleting audit history)."""
        validate_record_id(record_id)
        rec = self.storage.get_record(record_id)
        if not rec or rec["status"] == RecordStatus.RETRACTED.value:
            return False
        ok = self.storage.update_record_state(
            record_id,
            trust=TrustLevel.QUARANTINED.value,
            status=RecordStatus.QUARANTINED.value,
        )
        if ok:
            self.storage.log_event(
                "quarantine",
                record_id=record_id,
                actor=actor,
                payload={"reason": reason[:500]},
            )
        return ok

    def supersede(
        self,
        old_id: str,
        new_text: str,
        *,
        trust: str = "verified",
        source_channel: str = "app",
        derived_from: Optional[Sequence[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        tags: Optional[Sequence[str]] = None,
        source_ref: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> WriteResult:
        """Replace an existing memory immutably, preserving full audit history."""
        validate_record_id(old_id)
        old_rec = self.storage.get_record(old_id)
        if not old_rec:
            raise ValueError(f"Record '{old_id}' does not exist.")

        # Enforce channel trust: agent/mcp callers cannot forge verified supersessions
        if source_channel in ("agent", "mcp") or trust != TrustLevel.VERIFIED.value:
            res = self.record_agent(
                new_text,
                scope=old_rec["scope"],
                kind=old_rec["kind"],
                derived_from=derived_from,
                metadata=metadata,
                tags=tags if tags is not None else old_rec["tags"],
                source_channel=source_channel if source_channel in ("agent", "mcp") else "agent",
                source_ref=source_ref if source_ref is not None else old_rec["source_ref"],
                collection=old_rec["collection"],
                session_id=session_id,
            )
        else:
            res = self.commit_verified(
                new_text,
                scope=old_rec["scope"],
                kind=old_rec["kind"],
                metadata=metadata,
                tags=tags if tags is not None else old_rec["tags"],
                source_channel=source_channel,
                source_ref=source_ref if source_ref is not None else old_rec["source_ref"],
                collection=old_rec["collection"],
                session_id=session_id,
            )

        self.storage.update_record_state(
            old_id,
            status=RecordStatus.SUPERSEDED.value,
            superseded_by=res.id,
        )
        self.storage.upsert_edge(res.id, old_id, "supersedes", 1.0)
        self.storage.log_event(
            "supersede",
            record_id=res.id,
            session_id=session_id,
            actor=source_channel,
            payload={"old_id": old_id, "new_id": res.id},
        )
        return res

    # ------------------------------------------------------------------
    # Surgical Taint-Aware Rollback with Selective Preservation
    # ------------------------------------------------------------------

    def taint_tree(self, root_id: str, *, max_depth: int = 12) -> TaintReport:
        """Trace transitive causal descendants via SQLite WITH RECURSIVE with selective preservation.

        A descendant is PRESERVED (not tainted) if it has at least one active, verified parent
        outside the tainted subgraph.
        """
        validate_record_id(root_id)
        descendants = self.storage.query_descendants_recursive(root_id, max_depth=max_depth)
        if not descendants:
            return TaintReport(
                root_id=root_id,
                tainted_ids=[],
                preserved_ids=[],
                paths={},
                max_depth=0,
            )

        desc_ids = [d["id"] for d in descendants]
        records_map = self.storage.get_records_by_ids([root_id] + desc_ids)
        parent_map: Dict[str, List[str]] = {
            nid: self.storage.get_parents(nid) for nid in desc_ids
        }
        all_parent_ids = {p for ps in parent_map.values() for p in ps}
        missing_parents = [p for p in all_parent_ids if p not in records_map]
        if missing_parents:
            records_map.update(self.storage.get_records_by_ids(missing_parents))

        tainted_set: Set[str] = {root_id}
        preserved_set: Set[str] = set()
        paths: Dict[str, str] = {}
        max_d = 0

        for item in descendants:
            nid = item["id"]
            paths[nid] = item["path"]
            max_d = max(max_d, item["depth"])
            rec = records_map.get(nid)
            if not rec or rec["status"] in (
                RecordStatus.RETRACTED.value,
                RecordStatus.SUPERSEDED.value,
            ):
                continue

            parents = parent_map.get(nid, [])
            has_tainted_parent = any(p in tainted_set for p in parents)
            if not has_tainted_parent:
                # Reached only through already-preserved nodes
                preserved_set.add(nid)
                continue

            has_independent_verified_parent = any(
                (p not in tainted_set)
                and (records_map.get(p) is not None)
                and (records_map[p]["status"] == RecordStatus.ACTIVE.value)
                and (records_map[p]["trust"] == TrustLevel.VERIFIED.value)
                for p in parents
            )
            if has_independent_verified_parent:
                preserved_set.add(nid)
            else:
                tainted_set.add(nid)

        tainted_list = [nid for nid in desc_ids if nid in tainted_set]
        preserved_list = [nid for nid in desc_ids if nid in preserved_set]
        return TaintReport(
            root_id=root_id,
            tainted_ids=tainted_list,
            preserved_ids=preserved_list,
            paths=paths,
            max_depth=max_d,
        )

    def retract(
        self,
        root_id: str,
        *,
        cascade: str = "quarantine",
        reason: str = "",
        actor: str = "human",
    ) -> RetractReport:
        """Surgically retract a poisoned memory and quarantine/deactivate ONLY unsupported descendants."""
        validate_record_id(root_id)
        if cascade not in ("quarantine", "deactivate", "none"):
            raise ValueError("cascade must be one of 'quarantine', 'deactivate', 'none'.")

        root = self.storage.get_record(root_id)
        if not root:
            raise ValueError(f"Record '{root_id}' does not exist.")

        tree = self.taint_tree(root_id) if cascade != "none" else TaintReport(root_id, [], [], {}, 0)

        retracted_ids: List[str] = [root_id]
        quarantined_ids: List[str] = []

        self.storage.update_record_state(
            root_id,
            trust=TrustLevel.RETRACTED.value,
            status=RecordStatus.RETRACTED.value,
        )

        if cascade == "quarantine":
            for tid in tree.tainted_ids:
                self.storage.update_record_state(
                    tid,
                    trust=TrustLevel.QUARANTINED.value,
                    status=RecordStatus.QUARANTINED.value,
                )
                quarantined_ids.append(tid)
        elif cascade == "deactivate":
            for tid in tree.tainted_ids:
                self.storage.update_record_state(
                    tid,
                    trust=TrustLevel.RETRACTED.value,
                    status=RecordStatus.RETRACTED.value,
                )
                retracted_ids.append(tid)

        self.storage.log_event(
            "retract",
            record_id=root_id,
            actor=actor,
            payload={
                "cascade": cascade,
                "reason": reason[:500],
                "retracted": retracted_ids,
                "quarantined": quarantined_ids,
                "preserved": tree.preserved_ids,
            },
        )
        return RetractReport(
            root_id=root_id,
            cascade=cascade,
            retracted_ids=retracted_ids,
            quarantined_ids=quarantined_ids,
            preserved_ids=tree.preserved_ids,
        )

    # ------------------------------------------------------------------
    # Zero-LLM Contradiction Detection & File-Hash Staleness Anchors
    # ------------------------------------------------------------------

    def _detect_and_link_contradictions(
        self,
        record_id: str,
        text: str,
        *,
        scope: str,
        kind: str = "fact",
        source_ref: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if not self.config.detect_contradictions or not text:
            return []
        allowed_kinds = set(self.config.contradiction_kinds)
        if kind not in allowed_kinds:
            return []

        fts_hits = self.storage.fts_search(
            text,
            scope=scope,
            statuses=(RecordStatus.ACTIVE.value,),
            limit=12,
        )
        cand_ids = [rid for rid, _ in fts_hits if rid != record_id]
        if not cand_ids:
            return []

        cands = self.storage.get_records_by_ids(cand_ids)
        conflicts: List[Dict[str, Any]] = []
        edges: List[Tuple[str, str, str, float]] = []

        for cid in cand_ids:
            other = cands.get(cid)
            if not other:
                continue
            if other.get("kind") not in allowed_kinds:
                continue
            if (
                not self.config.contradict_same_source_ref
                and source_ref
                and other.get("source_ref") == source_ref
            ):
                continue
            verdict = _analyze_contradiction(
                text, other["content"], self.config.contradiction_overlap_threshold
            )
            if verdict is not None:
                reason, overlap = verdict
                edges.append((record_id, cid, "possible_contradiction", overlap))
                conflicts.append(
                    {
                        "id": cid,
                        "content": other["content"][:200],
                        "trust": other["trust"],
                        "reason": reason,
                        "overlap": overlap,
                    }
                )

        if edges:
            self.storage.upsert_edges_batch(edges)
        return conflicts

    def check_stale(self, *, scope: Optional[str] = None) -> List[StaleItem]:
        """Deterministically detect active memories whose anchored file changed or disappeared."""
        if scope is not None:
            validate_scope_name(scope)
        anchored = self.storage.list_records(
            scope=scope,
            statuses=(RecordStatus.ACTIVE.value,),
            has_source_ref=True,
            limit=2000,
        )
        stale: List[StaleItem] = []
        for rec in anchored:
            ref = rec.get("source_ref")
            rec_hash = rec.get("source_hash")
            if not ref or not rec_hash:
                continue
            # Only hash local paths (skip http/https URLs)
            if ref.startswith(("http://", "https://")):
                continue
            cur_hash = _sha256_file(ref)
            if cur_hash is None:
                stale.append(
                    StaleItem(
                        id=rec["id"],
                        scope=rec["scope"],
                        content=rec["content"],
                        source_ref=ref,
                        recorded_hash=rec_hash,
                        current_hash=None,
                        reason="file_missing",
                    )
                )
            elif cur_hash != rec_hash:
                stale.append(
                    StaleItem(
                        id=rec["id"],
                        scope=rec["scope"],
                        content=rec["content"],
                        source_ref=ref,
                        recorded_hash=rec_hash,
                        current_hash=cur_hash,
                        reason="file_modified",
                    )
                )
        return stale

    def stale(self, *, scope: Optional[str] = None) -> List[StaleItem]:
        """Alias for `check_stale()` matching the CLI `simpac stale` command."""
        return self.check_stale(scope=scope)

    def stats(self) -> Dict[str, Any]:
        """Return database telemetry and active modes (matches `simpac stats`)."""
        return self._cmd_stats(expose_full_path=True)

    def status(self, *, scope: Optional[str] = None) -> Dict[str, Any]:
        """Return ledger health summary including stale count (matches MCP `memory_status`)."""
        st = self._cmd_stats(expose_full_path=True)
        stale_items = self.check_stale(scope=scope)
        return {
            "schema_version": st["schema_version"],
            "path": st["path"],
            "records": st["records"],
            "by_status": st["by_status"],
            "by_trust": st["by_trust"],
            "lineage_edges": st["lineage_edges"],
            "conflicts": st["conflicts"],
            "pending_vectors": st["pending_vectors"],
            "embedding_backend": st["embedding_backend"],
            "stale_count": len(stale_items),
            "stale_items": [s.to_dict() for s in stale_items[:20]],
        }

    def sync_path(
        self,
        path: str | Path,
        *,
        scope: str = "docs",
        kind: str = "document",
        chunk_chars: int = 1200,
        tags: Optional[Sequence[str]] = None,
        extensions: Sequence[str] = (".md", ".markdown", ".txt"),
        collection: str = "memories",
    ) -> SyncReport:
        """Idempotently ingest or update a file or directory of Markdown/text files with SHA-256 deduplication."""
        validate_scope_name(scope)
        target = Path(path).expanduser()
        if target.is_symlink():
            raise ValueError(f"Refusing to sync symlink path: {target}")
        target = target.resolve()
        if not target.exists():
            raise FileNotFoundError(f"Path does not exist: {target}")

        ext_set = {e.lower() for e in extensions}
        skip_dirs = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", "dist", "build"}
        files: List[Path] = []
        if target.is_file():
            files = [target]
        else:
            for root_dir, dirnames, filenames in os.walk(target, followlinks=False):
                dirnames[:] = sorted(
                    d for d in dirnames
                    if d not in skip_dirs and not d.startswith(".") and not (Path(root_dir) / d).is_symlink()
                )
                for fname in sorted(filenames):
                    fp = Path(root_dir) / fname
                    if fp.is_symlink() or fp.suffix.lower() not in ext_set:
                        continue
                    try:
                        if fp.stat().st_size > MAX_SYNC_FILE_BYTES:
                            continue
                    except OSError:
                        continue
                    files.append(fp)
                    if len(files) >= MAX_SYNC_FILES:
                        break
                if len(files) >= MAX_SYNC_FILES:
                    break

        existing_anchored = self.storage.list_records(
            scope=scope,
            statuses=(RecordStatus.ACTIVE.value,),
            has_source_ref=True,
            limit=5000,
        )
        by_ref: Dict[str, List[Dict[str, Any]]] = {}
        for rec in existing_anchored:
            ref = rec.get("source_ref")
            if ref:
                by_ref.setdefault(ref, []).append(rec)

        files_synced = 0
        files_skipped = 0
        chunks_written = 0
        chunks_replaced = 0
        base_tags = list(tags) if tags else []

        for fp in files:
            ref_str = str(fp)
            cur_hash = _sha256_file(fp)
            if cur_hash is None:
                continue

            prev = by_ref.get(ref_str, [])
            if prev and all(r.get("source_hash") == cur_hash for r in prev):
                files_skipped += 1
                continue

            try:
                raw_text = fp.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue

            chunks = _chunk_markdown_text(raw_text, max_chars=chunk_chars)
            if not chunks:
                files_skipped += 1
                continue

            # Replace outdated chunks cleanly without losing audit history
            for old_rec in prev:
                self.storage.update_record_state(
                    old_rec["id"],
                    status=RecordStatus.SUPERSEDED.value,
                )
                chunks_replaced += 1

            file_tags = list(dict.fromkeys(base_tags + [fp.stem]))
            for idx, (heading, body) in enumerate(chunks):
                self.commit_verified(
                    body,
                    scope=scope,
                    kind=kind,
                    metadata={"file": fp.name, "heading": heading, "chunk_index": idx},
                    tags=file_tags,
                    source_channel="app",
                    source_ref=ref_str,
                    source_hash=cur_hash,
                    collection=collection,
                )
                chunks_written += 1
            files_synced += 1

        return SyncReport(
            path=str(target),
            scope=scope,
            files_scanned=len(files),
            files_synced=files_synced,
            files_skipped=files_skipped,
            chunks_written=chunks_written,
            chunks_replaced=chunks_replaced,
        )

    def refresh_stale(
        self,
        *,
        scope: Optional[str] = None,
        chunk_chars: int = 1200,
    ) -> RefreshReport:
        """Re-sync modified anchored files and retract memories whose anchored files vanished."""
        stale_items = self.check_stale(scope=scope)
        if not stale_items:
            return RefreshReport(0, 0, 0, 0)

        modified_groups: Dict[Tuple[str, str], List[StaleItem]] = {}
        missing_items: List[StaleItem] = []

        for item in stale_items:
            if item.reason == "file_modified":
                modified_groups.setdefault((item.source_ref, item.scope), []).append(item)
            else:
                missing_items.append(item)

        files_refreshed = 0
        chunks_written = 0
        records_retracted = 0

        for (ref, sc), group in modified_groups.items():
            sample = self.storage.get_record(group[0].id)
            kind = sample["kind"] if sample else "document"
            collection = sample["collection"] if sample else "memories"
            rep = self.sync_path(
                ref,
                scope=sc,
                kind=kind,
                chunk_chars=chunk_chars,
                collection=collection,
            )
            files_refreshed += rep.files_synced
            chunks_written += rep.chunks_written
            records_retracted += rep.chunks_replaced

        missing_refs: Set[str] = set()
        for item in missing_items:
            self.retract(
                item.id,
                cascade="none",
                reason="Anchored source_ref file is missing",
                actor="app",
            )
            records_retracted += 1
            missing_refs.add(item.source_ref)

        return RefreshReport(
            files_refreshed=files_refreshed,
            files_missing_retracted=len(missing_refs),
            chunks_written=chunks_written,
            records_retracted=records_retracted,
        )

    def review_queue(
        self,
        *,
        scope: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """Collect active records needing human triage: unverified, conflicted, or stale."""
        if scope is not None:
            validate_scope_name(scope)

        stale_map = {s.id: s for s in self.check_stale(scope=scope)}
        active_recs = self.storage.list_records(
            scope=scope,
            statuses=(RecordStatus.ACTIVE.value,),
            limit=500,
        )
        queue: List[Dict[str, Any]] = []
        for rec in active_recs:
            reasons: List[str] = []
            if rec["trust"] == TrustLevel.UNVERIFIED.value:
                reasons.append("unverified")
            conflict_edges = self.storage.get_neighbors(
                rec["id"], relation="possible_contradiction", limit=5
            )
            if conflict_edges:
                reasons.append("has_conflicts")
            if rec["id"] in stale_map:
                reasons.append(f"stale:{stale_map[rec['id']].reason}")
            if not reasons:
                continue
            queue.append(
                {
                    "id": rec["id"],
                    "scope": rec["scope"],
                    "kind": rec["kind"],
                    "trust": rec["trust"],
                    "source_channel": rec["source_channel"],
                    "source_ref": rec["source_ref"],
                    "content": rec["content"],
                    "reasons": reasons,
                    "conflicts": [e["id"] for e in conflict_edges],
                }
            )
            if len(queue) >= limit:
                break
        return queue

    # ------------------------------------------------------------------
    # Scoped, Token-Budgeted Recall for AI Agents
    # ------------------------------------------------------------------

    def recall(
        self,
        query: str,
        *,
        scope: Optional[str] = None,
        exclude_scopes: Optional[Sequence[str]] = None,
        collection: Optional[str] = None,
        include_unverified: bool = True,
        include_quarantined: bool = False,
        budget_tokens: int = 1200,
        top_k: int = 10,
        min_score: float = 0.05,
        session_id: Optional[str] = None,
        semantics: Optional[bool] = None,
        fuzzy_recall: Optional[bool] = None,
        memory_decay: Optional[bool] = None,
        auto_graph: Optional[bool] = None,
    ) -> RecallResult:
        """Scoped, trust-aware, token-budgeted recall for AI agents."""
        if scope is not None:
            validate_scope_name(scope)
        excluded_set: Set[str] = set()
        if exclude_scopes:
            for sc in exclude_scopes:
                excluded_set.add(validate_scope_name(sc))

        statuses = [RecordStatus.ACTIVE.value]
        if include_quarantined:
            statuses.append(RecordStatus.QUARANTINED.value)

        hits = self.search(
            query,
            collection=collection,
            scope=scope,
            statuses=tuple(statuses),
            top_k=max(top_k * 2, 16),
            min_score=min_score,
            semantics=semantics,
            fuzzy_recall=fuzzy_recall,
            memory_decay=memory_decay,
            auto_graph=auto_graph,
        )

        filtered: List[SearchHit] = []
        for h in hits:
            if h.score < min_score:
                continue
            if excluded_set and h.scope in excluded_set:
                continue
            if not include_unverified and h.trust != TrustLevel.VERIFIED.value:
                continue
            filtered.append(h)

        safe_budget = max(64, int(budget_tokens))
        items: List[RecallItem] = []
        used = 0
        truncated = False

        for h in filtered:
            if len(items) >= top_k:
                truncated = True
                break
            cost = _approx_tokens(h.content)
            if used + cost > safe_budget and items:
                truncated = True
                break
            conflict_edges = self.storage.get_neighbors(
                h.id, relation="possible_contradiction", limit=5
            )
            parents = self.storage.get_parents(h.id)
            items.append(
                RecallItem(
                    id=h.id,
                    scope=h.scope,
                    kind=h.kind,
                    trust=h.trust,
                    status=h.status,
                    content=h.content,
                    score=h.score,
                    conflicts=[e["id"] for e in conflict_edges],
                    derived_from=parents,
                    source_ref=h.source_ref,
                    approx_tokens=cost,
                )
            )
            used += cost

        recall_id = f"rcl_{uuid.uuid4().hex[:12]}"
        return RecallResult(
            recall_id=recall_id,
            query=query[:2000],
            scope=scope,
            items=items,
            used_tokens=used,
            budget_tokens=safe_budget,
            truncated=truncated,
        )

    # ------------------------------------------------------------------
    # Document & Memory Storage (v0.1 Backwards-Compatible + v0.2 Fields)
    # ------------------------------------------------------------------

    def insert(
        self,
        collection: str,
        doc: Dict[str, Any] | str,
        *,
        text: Optional[str] = None,
        tags: Optional[Sequence[str]] = None,
        scope: str = "default",
        kind: str = "fact",
        trust: str = "verified",
        status: str = "active",
        source_channel: str = "app",
        source_ref: Optional[str] = None,
        source_hash: Optional[str] = None,
        importance: float = 1.0,
        pinned: bool = False,
        record_id: Optional[str] = None,
        created_at: Optional[float] = None,
        allow_overwrite: bool = True,
    ) -> str:
        """Store a JSON document or plain text into a collection with auto-indexing & graph linking."""
        validate_collection_name(collection)
        validate_scope_name(scope)
        if record_id is not None:
            validate_record_id(record_id)
        if not math.isfinite(importance) or importance < 0.0 or importance > 100.0:
            raise ValueError("importance must be a finite number between 0.0 and 100.0.")

        if isinstance(doc, str):
            data: Dict[str, Any] = {"text": doc}
            content = text if text is not None else doc
        elif isinstance(doc, dict):
            data = dict(doc)
            content = text if text is not None else _extract_searchable_text(data)
        else:
            raise TypeError("doc must be a dict or str.")

        content = content[:65_536]
        tag_list = [str(t)[:64] for t in (tags or [])][:32]

        with self._config_lock:
            use_sem = self.config.semantics
            use_graph = self.config.auto_graph

        vec = (
            self.embedder.embed(content)
            if (use_sem and self._vector_write_enabled and content)
            else None
        )

        rid = self.storage.insert_record(
            collection=collection,
            content=content,
            data=data,
            tags=tag_list,
            vector=vec,
            scope=scope,
            kind=kind,
            trust=trust,
            status=status,
            source_channel=source_channel,
            source_ref=source_ref,
            source_hash=source_hash,
            importance=importance,
            pinned=pinned,
            record_id=record_id,
            created_at=created_at,
            allow_overwrite=allow_overwrite,
        )

        if use_graph:
            self._auto_link_record(rid, vec, tag_list)

        record_snapshot = self.storage.get_record(rid)
        if record_snapshot:
            hooks = list(self._insert_hooks.get("*", []))
            if collection != "*":
                hooks.extend(self._insert_hooks.get(collection, []))
            for hook in hooks:
                try:
                    hook(record_snapshot)
                except Exception:
                    logger.exception("Simpac on_insert hook failed for record %s", rid)

        return rid

    def remember(
        self,
        text: str,
        *,
        metadata: Optional[Dict[str, Any]] = None,
        tags: Optional[Sequence[str]] = None,
        scope: str = "default",
        kind: str = "fact",
        importance: float = 1.0,
        pinned: bool = False,
        collection: str = "memories",
        created_at: Optional[float] = None,
    ) -> str:
        """Store a natural-language fact or memory (convenience wrapper returning record ID)."""
        doc = dict(metadata) if metadata else {}
        doc["text"] = text
        return self.insert(
            collection=collection,
            doc=doc,
            text=text,
            tags=tags,
            scope=scope,
            kind=kind,
            importance=importance,
            pinned=pinned,
            created_at=created_at,
        )

    def get(self, record_id: str) -> Optional[Dict[str, Any]]:
        validate_record_id(record_id)
        return self.storage.get_record(record_id)

    def find(
        self,
        collection: str,
        filter: Optional[Dict[str, Any]] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """MongoDB-style query over JSON documents in a collection."""
        validate_collection_name(collection)
        if limit <= 0:
            return []
        safe_limit = min(int(limit), 500)
        if filter is not None:
            _match_mongo_filter({}, filter)

        records = self.storage.list_records(collection=collection, limit=5000)
        results: List[Dict[str, Any]] = []
        for rec in records:
            if not filter or _match_mongo_filter(rec["data"], filter):
                results.append(rec)
                if len(results) >= safe_limit:
                    break
        return results

    def update(
        self,
        record_id: str,
        patch: Dict[str, Any],
        *,
        text: Optional[str] = None,
        tags: Optional[Sequence[str]] = None,
        importance: Optional[float] = None,
        pinned: Optional[bool] = None,
    ) -> bool:
        validate_record_id(record_id)
        existing = self.storage.get_record(record_id)
        if not existing:
            return False

        new_data = dict(existing["data"])
        new_data.update(patch)
        new_content = text if text is not None else _extract_searchable_text(new_data)
        new_tags = list(tags) if tags is not None else existing["tags"]
        new_imp = importance if importance is not None else existing["importance"]
        new_pin = pinned if pinned is not None else existing["pinned"]

        self.insert(
            collection=existing["collection"],
            doc=new_data,
            text=new_content,
            tags=new_tags,
            scope=existing["scope"],
            kind=existing["kind"],
            trust=existing["trust"],
            status=existing["status"],
            source_channel=existing["source_channel"],
            source_ref=existing["source_ref"],
            source_hash=existing["source_hash"],
            importance=new_imp,
            pinned=new_pin,
            record_id=record_id,
            created_at=existing["created_at"],
            allow_overwrite=True,
        )
        return True

    def delete(self, record_id: str) -> bool:
        validate_record_id(record_id)
        return self.storage.delete_record(record_id)

    # ------------------------------------------------------------------
    # Under-the-Hood Auto-Relationship Graph (Bounded & Batched)
    # ------------------------------------------------------------------

    def _auto_link_record(
        self,
        record_id: str,
        vector: Optional[Any],
        tags: Sequence[str],
        *,
        preloaded_vectors: Optional[Tuple[List[str], Any]] = None,
    ) -> int:
        pending_edges: List[Tuple[str, str, str, float]] = []
        max_links = max(1, int(self.config.graph_max_links_per_record))

        if vector is not None:
            v_dim = vector_dim(vector)
            if preloaded_vectors is not None:
                ids, matrix = preloaded_vectors
            else:
                ids, matrix = self.storage.fetch_vectors(expected_dim=v_dim)
            if ids:
                sims = cosine_similarities(vector, matrix)
                ranked = sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)
                linked = 0
                for idx in ranked:
                    other_id = ids[idx]
                    if other_id == record_id:
                        continue
                    sim = float(sims[idx])
                    if sim < self.config.graph_similarity_threshold:
                        break
                    pending_edges.append((record_id, other_id, "semantic_link", sim))
                    linked += 1
                    if linked >= max_links:
                        break

        if tags:
            tag_set = set(tags)
            tag_links = 0
            for other in self.storage.list_records(limit=100):
                if other["id"] == record_id:
                    continue
                shared = tag_set.intersection(other["tags"])
                if shared:
                    weight = min(1.0, 0.5 + 0.15 * len(shared))
                    pending_edges.append((record_id, other["id"], "tag_link", weight))
                    tag_links += 1
                    if tag_links >= max_links:
                        break

        if pending_edges:
            self.storage.upsert_edges_batch(pending_edges)
        return len(pending_edges)

    def link(
        self,
        source_id: str,
        target_id: str,
        relation: str = "related_to",
        weight: float = 1.0,
    ) -> None:
        validate_record_id(source_id)
        validate_record_id(target_id)
        if not math.isfinite(weight) or not (0.0 <= weight <= 1.0):
            raise ValueError("Edge weight must be finite and between 0.0 and 1.0.")
        self.storage.upsert_edge(source_id, target_id, str(relation)[:64], weight)

    def neighbors(self, record_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        validate_record_id(record_id)
        safe_limit = max(1, min(int(limit), 100))
        edges = self.storage.get_neighbors(record_id, limit=safe_limit)
        recs = self.storage.get_records_by_ids([e["id"] for e in edges])
        out = []
        for edge in edges:
            rec = recs.get(edge["id"])
            if rec:
                out.append(
                    {
                        "id": rec["id"],
                        "collection": rec["collection"],
                        "scope": rec["scope"],
                        "trust": rec["trust"],
                        "status": rec["status"],
                        "content": rec["content"],
                        "relation": edge["relation"],
                        "weight": round(edge["weight"], 4),
                    }
                )
        return out

    # ------------------------------------------------------------------
    # Memory Decay Math (Opt-In)
    # ------------------------------------------------------------------

    def compute_decay(self, record: Dict[str, Any], now: Optional[float] = None) -> float:
        if record.get("pinned"):
            return 1.0
        current = now if now is not None else time.time()
        last_touch = float(record.get("last_accessed_at", record.get("created_at", current)))
        age_hours = max(0.0, (current - last_touch) / 3600.0)
        access_count = int(record.get("access_count", 0))
        importance = max(0.1, float(record.get("importance", 1.0)))

        with self._config_lock:
            half_life = self.config.decay_half_life_hours
            boost = self.config.decay_access_boost

        effective_half_life = half_life * importance * (1.0 + boost * math.log1p(access_count))
        return float(math.exp(-math.log(2.0) * age_hours / max(1e-6, effective_half_life)))

    # ------------------------------------------------------------------
    # Hybrid Search (Content-Synced FTS5 + Optional Vector + Fuzzy + Graph + Decay)
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        *,
        collection: Optional[str] = None,
        scope: Optional[str] = None,
        statuses: Optional[Sequence[str]] = ("active",),
        top_k: int = 5,
        semantics: Optional[bool] = None,
        fuzzy_recall: Optional[bool] = None,
        memory_decay: Optional[bool] = None,
        auto_graph: Optional[bool] = None,
        min_score: float = 0.05,
        record_access: bool = True,
    ) -> List[SearchHit]:
        """Run unified Hybrid Search (strictly read-only unless memory_decay=True)."""
        if collection is not None:
            validate_collection_name(collection)
        if scope is not None:
            validate_scope_name(scope)
        safe_k = max(1, min(int(top_k), 100))
        safe_query = str(query)[:2000]

        with self._config_lock:
            use_sem = self.config.semantics if semantics is None else semantics
            use_fuzzy = self.config.fuzzy_recall if fuzzy_recall is None else fuzzy_recall
            use_decay = self.config.memory_decay if memory_decay is None else memory_decay
            use_graph = self.config.auto_graph if auto_graph is None else auto_graph
            graph_hops = self.config.graph_expansion_hops

        candidate_scores: Dict[str, Dict[str, float]] = {}

        def _ensure(rid: str) -> Dict[str, float]:
            if rid not in candidate_scores:
                candidate_scores[rid] = {
                    "sem": 0.0,
                    "kw": 0.0,
                    "fuzzy": 0.0,
                    "rrf": 0.0,
                    "via_graph": 0.0,
                }
            return candidate_scores[rid]

        # 1. Content-Synced FTS5 / Calibrated BM25
        fts_hits = self.storage.fts_search(
            safe_query,
            collection=collection,
            scope=scope,
            statuses=statuses,
            limit=max(20, safe_k * 4),
        )
        for rank, (rid, bm25_norm) in enumerate(fts_hits, start=1):
            entry = _ensure(rid)
            entry["kw"] = bm25_norm
            entry["rrf"] += 1.0 / (40.0 + rank)

        # 2. Vector Semantic Search (skipped cleanly if zero-dep pending mode on an ONNX DB)
        if use_sem and self._vector_write_enabled:
            q_vec = self.embedder.embed(safe_query)
            ids, matrix = self.storage.fetch_vectors(
                collection=collection,
                scope=scope,
                statuses=statuses,
                expected_dim=vector_dim(q_vec),
            )
            if ids:
                sem_floor = 0.56 if self.embedder.is_onnx else 0.15
                sims = cosine_similarities(q_vec, matrix)
                ranked = sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)[
                    : max(25, safe_k * 5)
                ]
                for rank, idx in enumerate(ranked, start=1):
                    sim = float(sims[idx])
                    if sim <= sem_floor:
                        continue
                    norm_sim = (sim - sem_floor) / (1.0 - sem_floor)
                    rid = ids[idx]
                    entry = _ensure(rid)
                    entry["sem"] = norm_sim
                    entry["rrf"] += 1.35 / (40.0 + rank)

        # 3. Opt-in Bounded Fuzzy Recall
        if use_fuzzy:
            q_tokens = tokenize(safe_query)
            if q_tokens:
                bounded_recs = self.storage.list_records(
                    collection=collection,
                    scope=scope,
                    statuses=statuses,
                    limit=MAX_FUZZY_SCAN_RECORDS,
                )
                fuzzy_ranked: List[Tuple[str, float]] = []
                for rec in bounded_recs:
                    fscore = fuzzy_token_score(
                        q_tokens, rec["content"] + " " + " ".join(rec["tags"])
                    )
                    if fscore >= 0.35:
                        fuzzy_ranked.append((rec["id"], fscore))
                fuzzy_ranked.sort(key=lambda x: x[1], reverse=True)
                for rank, (rid, fscore) in enumerate(
                    fuzzy_ranked[: max(20, safe_k * 4)], start=1
                ):
                    entry = _ensure(rid)
                    entry["fuzzy"] = fscore
                    entry["rrf"] += 0.9 / (40.0 + rank)

        if not candidate_scores:
            return []

        # Single batched lookup for all candidates (zero N+1 queries!)
        rec_cache = self.storage.get_records_by_ids(list(candidate_scores.keys()))
        allowed_status_set = set(statuses) if statuses else None

        now = time.time()
        prelim: List[Tuple[str, float, Dict[str, Any]]] = []

        for rid, sc in candidate_scores.items():
            rec = rec_cache.get(rid)
            if not rec:
                continue
            if allowed_status_set and rec["status"] not in allowed_status_set:
                continue
            raw = (
                (0.55 * sc["sem"])
                + (0.30 * sc["kw"])
                + (0.15 * sc["fuzzy"])
                + (sc["rrf"] * 4.0)
            )
            blended = min(1.0, raw / 1.15)
            prelim.append((rid, blended, sc))

        prelim.sort(key=lambda x: x[1], reverse=True)

        # 4. Relationship Graph Expansion (respects status & scope!)
        if use_graph and graph_hops > 0 and prelim:
            prelim_map = {rid: idx for idx, (rid, _, _) in enumerate(prelim)}
            seed_ids = [rid for rid, score, _ in prelim[: min(3, len(prelim))] if score >= 0.20]
            neighbor_ids_to_fetch: List[str] = []
            pending_neighbors: List[Tuple[str, float]] = []

            for seed_id in seed_ids:
                seed_score = prelim[prelim_map[seed_id]][1]
                for edge in self.storage.get_neighbors(seed_id, min_weight=0.45, limit=3):
                    if edge["relation"] in ("possible_contradiction", "supersedes"):
                        continue
                    nid = edge["id"]
                    if nid == seed_id:
                        continue
                    inherited = seed_score * edge["weight"] * 0.72
                    if nid in prelim_map:
                        p_idx = prelim_map[nid]
                        cur_rid, cur_score, cur_sc = prelim[p_idx]
                        if inherited > cur_score:
                            cur_sc["via_graph"] = 1.0
                            prelim[p_idx] = (cur_rid, inherited, cur_sc)
                    else:
                        neighbor_ids_to_fetch.append(nid)
                        pending_neighbors.append((nid, inherited))

            if neighbor_ids_to_fetch:
                fetched_neighbors = self.storage.get_records_by_ids(neighbor_ids_to_fetch)
                for nid, inherited in pending_neighbors:
                    if nid in prelim_map:
                        continue
                    nrec = fetched_neighbors.get(nid)
                    if not nrec:
                        continue
                    if allowed_status_set and nrec["status"] not in allowed_status_set:
                        continue
                    if collection is not None and nrec["collection"] != collection:
                        continue
                    if scope is not None and nrec["scope"] != scope:
                        continue
                    rec_cache[nid] = nrec
                    sc_entry = {
                        "sem": inherited,
                        "kw": 0.0,
                        "fuzzy": 0.0,
                        "rrf": 0.0,
                        "via_graph": 1.0,
                    }
                    candidate_scores[nid] = sc_entry
                    prelim_map[nid] = len(prelim)
                    prelim.append((nid, inherited, sc_entry))

        # 5. Apply optional Decay & Trust/Importance weighting
        hits: List[SearchHit] = []
        for rid, base_score, sc in prelim:
            rec = rec_cache[rid]
            decay = self.compute_decay(rec, now=now) if use_decay else 1.0
            trust_mult = 1.05 if rec["trust"] == TrustLevel.VERIFIED.value else 1.0
            final_score = base_score * decay * trust_mult * (0.85 + 0.15 * min(2.0, rec["importance"]))
            if not math.isfinite(final_score) or final_score < min_score:
                continue
            hits.append(
                SearchHit(
                    id=rec["id"],
                    collection=rec["collection"],
                    scope=rec["scope"],
                    kind=rec["kind"],
                    trust=rec["trust"],
                    status=rec["status"],
                    source_channel=rec["source_channel"],
                    source_ref=rec["source_ref"],
                    content=rec["content"],
                    data=rec["data"],
                    tags=rec["tags"],
                    score=final_score,
                    semantic_score=sc["sem"],
                    keyword_score=sc["kw"],
                    fuzzy_score=sc["fuzzy"],
                    decay_factor=decay,
                    via_graph=bool(sc["via_graph"] > 0.5),
                    pinned=rec["pinned"],
                    importance=rec["importance"],
                    access_count=rec["access_count"],
                )
            )

        hits.sort(key=lambda h: h.score, reverse=True)
        if hits:
            top_score = hits[0].score
            hits = [
                h
                for h in hits
                if h.via_graph or h.keyword_score >= 0.35 or h.score >= top_score * 0.45
            ]
        top_hits = hits[:safe_k]

        # Read-path immutability: NEVER write during search unless decay mode is actively enabled
        if record_access and top_hits and use_decay:
            self.storage.touch_records([h.id for h in top_hits])

        return top_hits

    # ------------------------------------------------------------------
    # Active Reply / Ask Mode (Prompt -> English Answer from Data)
    # ------------------------------------------------------------------

    def ask(
        self,
        prompt: str,
        *,
        collection: Optional[str] = None,
        scope: Optional[str] = None,
        top_k: int = 5,
        mode: Optional[ReplyMode] = None,
        verified_only: bool = False,
        prefer_verified_on_conflict: bool = True,
        semantics: Optional[bool] = None,
        fuzzy_recall: Optional[bool] = None,
        memory_decay: Optional[bool] = None,
        auto_graph: Optional[bool] = None,
    ) -> AskResponse:
        hits = self.search(
            prompt,
            collection=collection,
            scope=scope,
            top_k=top_k,
            semantics=semantics,
            fuzzy_recall=fuzzy_recall,
            memory_decay=memory_decay,
            auto_graph=auto_graph,
        )
        if verified_only:
            hits = [h for h in hits if h.trust == TrustLevel.VERIFIED.value]

        with self._config_lock:
            active_mode = mode or self.config.reply_mode

        hit_dicts: List[Dict[str, Any]] = []
        for h in hits:
            hd = h.to_dict()
            conflict_edges = self.storage.get_neighbors(
                h.id, relation="possible_contradiction", limit=5
            )
            hd["conflicts"] = [e["id"] for e in conflict_edges]
            hit_dicts.append(hd)

        answer = self.synthesizer.synthesize(
            prompt,
            hit_dicts,
            mode=active_mode,
            prefer_verified_on_conflict=prefer_verified_on_conflict,
        )
        confidence = float(hits[0].score) if hits else 0.0
        graph_links_used = sum(1 for h in hits if h.via_graph)
        return AskResponse(
            prompt=prompt[:2000],
            answer=answer,
            hits=hits,
            mode=active_mode.value,
            confidence=confidence,
            graph_links_used=graph_links_used,
        )

    # ------------------------------------------------------------------
    # Audit Log & One-Way Exports (Markdown + Deterministic JSONL Replay)
    # ------------------------------------------------------------------

    def log(self, limit: int = 50, record_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Read the immutable audit event log."""
        if record_id is not None:
            validate_record_id(record_id)
        return self.storage.list_events(limit=limit, record_id=record_id)

    def export_md(self, *, scope: Optional[str] = None) -> str:
        """Export a clean, one-way read-only Markdown audit snapshot of the ledger."""
        if scope is not None:
            validate_scope_name(scope)
        records = self.storage.list_records(scope=scope, limit=5000)
        verified = [r for r in records if r["status"] == "active" and r["trust"] == "verified"]
        unverified = [r for r in records if r["status"] == "active" and r["trust"] == "unverified"]
        quarantined = [r for r in records if r["status"] == "quarantined"]
        retracted = [r for r in records if r["status"] in ("retracted", "superseded")]

        lines = [
            f"# Simpac Memory Ledger Audit ({scope or 'all scopes'})",
            "",
            f"- Verified Active: **{len(verified)}**",
            f"- Unverified Staged: **{len(unverified)}**",
            f"- Quarantined: **{len(quarantined)}**",
            f"- Retracted / Superseded: **{len(retracted)}**",
            "",
        ]

        def _section(title: str, items: List[Dict[str, Any]]) -> None:
            lines.append(f"## {title}")
            if not items:
                lines.append("_None_")
                lines.append("")
                return
            for r in items:
                ref = f" (ref: `{r['source_ref']}`)" if r.get("source_ref") else ""
                lines.append(f"- `[{r['id'][:8]}]` **[{r['scope']}/{r['kind']}]** {r['content']}{ref}")
            lines.append("")

        _section("Verified Active Memories", verified)
        _section("Unverified Agent Memories", unverified)
        _section("Quarantined Memories", quarantined)
        _section("Retracted & Superseded History", retracted)
        return "\n".join(lines).strip() + "\n"

    def export_jsonl(self, *, scope: Optional[str] = None) -> str:
        """Export records and causal lineage as deterministic Git-friendly JSONL."""
        if scope is not None:
            validate_scope_name(scope)
        records = self.storage.list_records(scope=scope, limit=5000)
        records.sort(key=lambda r: (r["created_at"], r["id"]))
        lines: List[str] = []
        for r in records:
            parents = sorted(self.storage.get_parents(r["id"]))
            payload = {
                "type": "record",
                "id": r["id"],
                "collection": r["collection"],
                "scope": r["scope"],
                "kind": r["kind"],
                "trust": r["trust"],
                "status": r["status"],
                "source_channel": r["source_channel"],
                "source_ref": r["source_ref"],
                "source_hash": r["source_hash"],
                "superseded_by": r["superseded_by"],
                "content": r["content"],
                "data": r["data"],
                "tags": r["tags"],
                "importance": r["importance"],
                "pinned": r["pinned"],
                "created_at": r["created_at"],
                "derived_from": parents,
            }
            lines.append(json.dumps(payload, sort_keys=True, ensure_ascii=False))
        return "\n".join(lines) + ("\n" if lines else "")

    def replay_jsonl(self, jsonl_text: str) -> Dict[str, int]:
        """Deterministically replay a JSONL export into this Simpac database."""
        records_loaded = 0
        lineage_loaded = 0
        pending_lineage: List[Tuple[str, List[str]]] = []

        for raw in jsonl_text.splitlines():
            line = raw.strip()
            if not line:
                continue
            item = json.loads(line)
            if item.get("type") != "record":
                continue
            rid = self.insert(
                collection=item.get("collection", "memories"),
                doc=item.get("data", {"text": item.get("content", "")}),
                text=item.get("content", ""),
                tags=item.get("tags", []),
                scope=item.get("scope", "default"),
                kind=item.get("kind", "fact"),
                trust=item.get("trust", "verified"),
                status=item.get("status", "active"),
                source_channel=item.get("source_channel", "app"),
                source_ref=item.get("source_ref"),
                source_hash=item.get("source_hash"),
                importance=float(item.get("importance", 1.0)),
                pinned=bool(item.get("pinned", False)),
                record_id=item["id"],
                created_at=float(item.get("created_at", time.time())),
                allow_overwrite=True,
            )
            if item.get("superseded_by"):
                self.storage.update_record_state(rid, superseded_by=item["superseded_by"])
            records_loaded += 1
            if item.get("derived_from"):
                pending_lineage.append((rid, list(item["derived_from"])))

        for child_id, parents in pending_lineage:
            lineage_loaded += self.storage.add_lineage_edges(child_id, parents)

        return {"records_loaded": records_loaded, "lineage_edges_loaded": lineage_loaded}

    # ------------------------------------------------------------------
    # Active Commands & Reactive Triggers
    # ------------------------------------------------------------------

    def register_command(
        self,
        name: str,
        fn: Callable[..., Any],
        *,
        http_safe: bool = False,
    ) -> None:
        key = name.lower()
        self._commands[key] = fn
        if http_safe:
            self._http_safe_commands.add(key)
        else:
            self._http_safe_commands.discard(key)

    def on_insert(self, collection: str, fn: Callable[[Dict[str, Any]], None]) -> None:
        if collection != "*":
            validate_collection_name(collection)
        self._insert_hooks.setdefault(collection, []).append(fn)

    def run(self, command: str, **kwargs: Any) -> Any:
        key = command.lower()
        if key not in self._commands:
            raise ValueError(f"Unknown Simpac command '{command}'.")
        return self._commands[key](**kwargs)

    def run_http_command(self, command: str, **kwargs: Any) -> Any:
        key = command.lower()
        if key not in self._http_safe_commands:
            raise PermissionError(f"Command '{command}' is not permitted over HTTP.")
        return self._commands[key](**kwargs)

    def _register_builtin_commands(self) -> None:
        self.register_command("stats", self._cmd_stats, http_safe=True)
        self.register_command("summarize", self._cmd_summarize, http_safe=True)
        self.register_command("neighbors", self._cmd_neighbors, http_safe=True)
        self.register_command("taint_tree", self._cmd_taint_tree, http_safe=True)
        self.register_command("check_stale", self._cmd_check_stale, http_safe=False)
        self.register_command("relink", self._cmd_relink, http_safe=False)
        self.register_command("prune_decayed", self._cmd_prune_decayed, http_safe=False)
        self.register_command("set_mode", self._cmd_set_mode, http_safe=False)
        self.register_command("sync_vectors", self.sync_vectors, http_safe=False)

    def _cmd_stats(self, *, expose_full_path: bool = True) -> Dict[str, Any]:
        st = self.storage.stats(expose_full_path=expose_full_path)
        st["embedding_backend"] = self.embedder.backend
        st["vector_write_enabled"] = self._vector_write_enabled
        with self._config_lock:
            st["modes"] = {
                "semantics": self.config.semantics,
                "fuzzy_recall": self.config.fuzzy_recall,
                "memory_decay": self.config.memory_decay,
                "auto_graph": self.config.auto_graph,
                "detect_contradictions": self.config.detect_contradictions,
                "reply_mode": self.config.reply_mode.value,
            }
        st["commands"] = sorted(
            self._http_safe_commands if not expose_full_path else self._commands.keys()
        )
        return st

    def _cmd_taint_tree(self, record_id: str, max_depth: int = 12) -> Dict[str, Any]:
        return self.taint_tree(record_id, max_depth=max_depth).to_dict()

    def _cmd_check_stale(self, scope: Optional[str] = None) -> List[Dict[str, Any]]:
        return [s.to_dict() for s in self.check_stale(scope=scope)]

    def _cmd_relink(self, collection: Optional[str] = None) -> Dict[str, Any]:
        if collection is not None:
            validate_collection_name(collection)
        records = self.storage.list_records(collection=collection, limit=5000)
        preloaded = self.storage.fetch_vectors(collection=collection)
        id_to_vec = (
            {rid: preloaded[1][i] for i, rid in enumerate(preloaded[0])}
            if preloaded[0]
            else {}
        )
        total_links = 0
        for rec in records:
            vec = id_to_vec.get(rec["id"])
            if vec is None and rec["content"] and self._vector_write_enabled:
                vec = self.embedder.embed(rec["content"])
            total_links += self._auto_link_record(
                rec["id"], vec, rec["tags"], preloaded_vectors=preloaded
            )
        return {"records_scanned": len(records), "links_upserted": total_links}

    def _cmd_prune_decayed(
        self,
        threshold: Optional[float] = None,
        *,
        force: bool = False,
    ) -> Dict[str, Any]:
        with self._config_lock:
            if not self.config.memory_decay and not force:
                raise RuntimeError(
                    "Refusing to prune while memory_decay is disabled. "
                    "Enable memory_decay=True or pass force=True explicitly."
                )
            cutoff = float(threshold if threshold is not None else self.config.decay_prune_threshold)

        if not math.isfinite(cutoff) or not (0.0 < cutoff < 1.0):
            raise ValueError("Prune threshold must be a finite float strictly between 0.0 and 1.0.")

        now = time.time()
        pruned_ids: List[str] = []
        for rec in self.storage.list_records(limit=5000):
            if rec["pinned"]:
                continue
            if self.compute_decay(rec, now=now) < cutoff:
                self.storage.delete_record(rec["id"])
                pruned_ids.append(rec["id"])
        return {"pruned_count": len(pruned_ids), "pruned_ids": pruned_ids, "threshold": cutoff}

    def _cmd_summarize(self, collection: Optional[str] = None, limit: int = 10) -> str:
        if collection is not None:
            validate_collection_name(collection)
        safe_limit = max(1, min(int(limit), 100))
        records = self.storage.list_records(
            collection=collection,
            statuses=(RecordStatus.ACTIVE.value,),
            limit=safe_limit,
        )
        if not records:
            return "Simpac currently has no active records to summarize."
        col_label = f"collection '{collection}'" if collection else "the database"
        lines = [f"Summary of {col_label} ({len(records)} recent active record(s)):"]
        for idx, rec in enumerate(records, start=1):
            snippet = rec["content"][:160].replace("\n", " ")
            lines.append(f"{idx}. [{rec['collection']}|{rec['trust']}] {snippet}")
        return "\n".join(lines)

    def _cmd_neighbors(self, record_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        return self.neighbors(record_id, limit=limit)

    def _cmd_set_mode(self, **modes: Any) -> Dict[str, Any]:
        with self._config_lock:
            for key, val in modes.items():
                if key in (
                    "semantics",
                    "fuzzy_recall",
                    "memory_decay",
                    "auto_graph",
                    "detect_contradictions",
                ):
                    setattr(self.config, key, bool(val))
                elif key == "reply_mode":
                    self.config.reply_mode = ReplyMode(val) if isinstance(val, str) else val
                elif key == "decay_half_life_hours":
                    hl = float(val)
                    if not math.isfinite(hl) or hl <= 0 or hl > 87_600.0:
                        raise ValueError("decay_half_life_hours must be finite and in (0, 87600].")
                    self.config.decay_half_life_hours = hl
            return self.config.to_dict()
