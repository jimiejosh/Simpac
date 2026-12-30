"""Single-file `.simpac` storage engine v0.2: WAL + BEGIN IMMEDIATE + content-synced FTS5 + lineage + events."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

from .embeddings import has_numpy, pack_vector, tokenize, unpack_vector, vector_dim

try:
    import numpy as _np  # type: ignore
except ImportError:  # pragma: no cover
    _np = None

MAX_SQL_ROWS = 1000
MAX_LIST_LIMIT = 5000
MAX_SQL_LENGTH = 16_384
MAX_VALUE_BYTES = 1_048_576

_BLOCKED_SQL_FUNCTIONS = {
    "load_extension",
    "randomblob",
    "zeroblob",
    "sqlite_compileoption_get",
    "sqlite_compileoption_used",
    "sqlite_source_id",
}

_FTS_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "to", "of", "in", "on", "at",
    "for", "with", "by", "from", "and", "or", "but", "i", "me", "my", "you",
    "your", "we", "our", "they", "it", "can", "could", "get", "do", "does",
    "did", "how", "what", "when", "where", "why", "who", "this", "that",
}

_RECORD_COLUMNS = (
    "id, collection, scope, kind, trust, status, source_channel, source_ref, source_hash, "
    "superseded_by, content, data_json, tags_json, importance, pinned, "
    "created_at, updated_at, last_accessed_at, access_count"
)

SCHEMA_V2_SQL = """
CREATE TABLE IF NOT EXISTS _simpac_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS _simpac_records (
    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
    id TEXT UNIQUE NOT NULL,
    collection TEXT NOT NULL,
    scope TEXT NOT NULL DEFAULT 'default',
    kind TEXT NOT NULL DEFAULT 'fact',
    trust TEXT NOT NULL DEFAULT 'verified',
    status TEXT NOT NULL DEFAULT 'active',
    source_channel TEXT NOT NULL DEFAULT 'app',
    source_ref TEXT,
    source_hash TEXT,
    superseded_by TEXT,
    content TEXT NOT NULL,
    data_json TEXT NOT NULL,
    tags_json TEXT NOT NULL DEFAULT '[]',
    tags_text TEXT NOT NULL DEFAULT '',
    vector BLOB,
    vector_dim INTEGER NOT NULL DEFAULT 0,
    importance REAL NOT NULL DEFAULT 1.0,
    pinned INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    last_accessed_at REAL NOT NULL,
    access_count INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_simpac_records_collection
    ON _simpac_records(collection);

CREATE INDEX IF NOT EXISTS idx_simpac_records_scope_status
    ON _simpac_records(scope, status, trust);

CREATE INDEX IF NOT EXISTS idx_simpac_records_updated
    ON _simpac_records(updated_at);

CREATE INDEX IF NOT EXISTS idx_simpac_records_source_ref
    ON _simpac_records(source_ref);

CREATE VIRTUAL TABLE IF NOT EXISTS _simpac_fts USING fts5(
    content,
    tags_text,
    content='_simpac_records',
    content_rowid='rowid',
    tokenize="porter unicode61 tokenchars '_./-'"
);

CREATE TRIGGER IF NOT EXISTS _simpac_fts_ai AFTER INSERT ON _simpac_records BEGIN
    INSERT INTO _simpac_fts(rowid, content, tags_text)
    VALUES (new.rowid, new.content, new.tags_text);
END;

CREATE TRIGGER IF NOT EXISTS _simpac_fts_ad AFTER DELETE ON _simpac_records BEGIN
    INSERT INTO _simpac_fts(_simpac_fts, rowid, content, tags_text)
    VALUES ('delete', old.rowid, old.content, old.tags_text);
END;

CREATE TRIGGER IF NOT EXISTS _simpac_fts_au AFTER UPDATE OF content, tags_text ON _simpac_records BEGIN
    INSERT INTO _simpac_fts(_simpac_fts, rowid, content, tags_text)
    VALUES ('delete', old.rowid, old.content, old.tags_text);
    INSERT INTO _simpac_fts(rowid, content, tags_text)
    VALUES (new.rowid, new.content, new.tags_text);
END;

CREATE TABLE IF NOT EXISTS _simpac_edges (
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    relation TEXT NOT NULL,
    weight REAL NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (source_id, target_id, relation)
);

CREATE INDEX IF NOT EXISTS idx_simpac_edges_source
    ON _simpac_edges(source_id);

CREATE INDEX IF NOT EXISTS idx_simpac_edges_target
    ON _simpac_edges(target_id);

CREATE TABLE IF NOT EXISTS _simpac_lineage (
    child_id TEXT NOT NULL,
    parent_id TEXT NOT NULL,
    session_id TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    PRIMARY KEY (child_id, parent_id)
);

CREATE INDEX IF NOT EXISTS idx_simpac_lineage_parent
    ON _simpac_lineage(parent_id);

CREATE INDEX IF NOT EXISTS idx_simpac_lineage_child
    ON _simpac_lineage(child_id);

CREATE TABLE IF NOT EXISTS _simpac_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    record_id TEXT,
    session_id TEXT,
    actor TEXT NOT NULL DEFAULT 'app',
    payload_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_simpac_events_record
    ON _simpac_events(record_id);
"""


def _clamp_limit(limit: int, maximum: int = MAX_LIST_LIMIT) -> int:
    return max(1, min(int(limit), maximum))


def _is_simpac_table(name: Optional[str]) -> bool:
    return bool(name and name.lower().startswith("_simpac_"))


def _is_sqlite_catalog(name: Optional[str]) -> bool:
    return bool(
        name
        and name.lower()
        in ("sqlite_master", "sqlite_schema", "sqlite_temp_master", "sqlite_temp_schema")
    )


def _is_internal_table(name: Optional[str]) -> bool:
    if not name:
        return False
    low = name.lower()
    return low.startswith("_simpac_") or low.startswith("sqlite_")


def _make_sql_authorizer(read_only: bool):
    """Build a SQLite authorizer blocking ATTACH, PRAGMA, extension loads, and internal table tampering."""
    def _authorizer(
        action: int,
        arg1: Optional[str],
        arg2: Optional[str],
        db_name: Optional[str],
        trigger_name: Optional[str],
    ) -> int:
        blocked_actions = {
            sqlite3.SQLITE_ATTACH,
            sqlite3.SQLITE_DETACH,
            sqlite3.SQLITE_PRAGMA,
        }
        if hasattr(sqlite3, "SQLITE_SAVEPOINT"):
            blocked_actions.add(sqlite3.SQLITE_SAVEPOINT)
        if action in blocked_actions:
            return sqlite3.SQLITE_DENY

        if action == sqlite3.SQLITE_FUNCTION:
            if arg2 and arg2.lower() in _BLOCKED_SQL_FUNCTIONS:
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        if action in (
            sqlite3.SQLITE_DROP_TABLE,
            sqlite3.SQLITE_DROP_INDEX,
            sqlite3.SQLITE_DROP_VTABLE,
            sqlite3.SQLITE_ALTER_TABLE,
            sqlite3.SQLITE_CREATE_TABLE,
            sqlite3.SQLITE_CREATE_INDEX,
            sqlite3.SQLITE_CREATE_VTABLE,
            sqlite3.SQLITE_CREATE_TRIGGER,
            sqlite3.SQLITE_DROP_TRIGGER,
        ):
            if read_only:
                return sqlite3.SQLITE_DENY
            if (
                action == sqlite3.SQLITE_CREATE_INDEX
                and arg1
                and arg1.lower().startswith("sqlite_autoindex_")
                and not _is_internal_table(arg2)
            ):
                return sqlite3.SQLITE_OK
            if _is_internal_table(arg1) or _is_internal_table(arg2):
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        if action in (sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE):
            if read_only:
                return sqlite3.SQLITE_DENY
            if _is_simpac_table(arg1) or _is_simpac_table(arg2):
                return sqlite3.SQLITE_DENY
            if _is_internal_table(arg1) and not _is_sqlite_catalog(arg1):
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        if read_only:
            if action == sqlite3.SQLITE_SELECT:
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_READ:
                if _is_internal_table(arg1):
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        return sqlite3.SQLITE_OK

    return _authorizer


class SimpacStorage:
    """Thread-safe, multi-process-safe ACID storage layer for `.simpac` files."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        self._lock = threading.RLock()
        is_new_file = False

        if self.path != ":memory:":
            p = Path(self.path)
            p.parent.mkdir(parents=True, exist_ok=True)
            is_new_file = not p.exists()

        # isolation_level=None gives explicit BEGIN IMMEDIATE write control (no DEFERRED busy races)
        self.conn = sqlite3.connect(
            self.path,
            timeout=5.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self.conn.row_factory = sqlite3.Row
        self._configure_security_and_pragmas()
        self._init_schema()

        if is_new_file and self.path != ":memory:" and os.name == "posix":
            try:
                os.chmod(self.path, 0o600)
            except OSError:
                pass

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        """Serialize writes across threads (RLock) and processes (BEGIN IMMEDIATE)."""
        with self._lock:
            if self.conn.in_transaction:
                yield self.conn
                return
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                yield self.conn
                self.conn.execute("COMMIT")
            except Exception:
                try:
                    self.conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise

    def _configure_security_and_pragmas(self) -> None:
        with self._lock:
            if hasattr(self.conn, "enable_load_extension"):
                try:
                    self.conn.enable_load_extension(False)
                except sqlite3.OperationalError:
                    pass

            if hasattr(self.conn, "setlimit"):
                limit_map = [
                    ("SQLITE_LIMIT_LENGTH", MAX_VALUE_BYTES),
                    ("SQLITE_LIMIT_SQL_LENGTH", MAX_SQL_LENGTH),
                    ("SQLITE_LIMIT_ATTACHED", 0),
                    ("SQLITE_LIMIT_EXPR_DEPTH", 50),
                    ("SQLITE_LIMIT_COMPOUND_SELECT", 10),
                ]
                for attr, val in limit_map:
                    code = getattr(sqlite3, attr, None)
                    if code is not None:
                        try:
                            self.conn.setlimit(code, val)
                        except sqlite3.OperationalError:
                            pass

            self.conn.execute("PRAGMA foreign_keys = ON;")
            self.conn.execute("PRAGMA busy_timeout = 5000;")
            if self.path != ":memory:":
                self.conn.execute("PRAGMA journal_mode = WAL;")
                self.conn.execute("PRAGMA synchronous = NORMAL;")
            self.conn.execute("PRAGMA temp_store = MEMORY;")

    def _init_schema(self) -> None:
        with self._lock:
            # Check if upgrading from an existing v1 database
            tbl = self.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='_simpac_meta'"
            ).fetchone()
            existing_ver = None
            if tbl is not None:
                row = self.conn.execute(
                    "SELECT value FROM _simpac_meta WHERE key='schema_version'"
                ).fetchone()
                existing_ver = row["value"] if row else None

            if existing_ver == "1":
                self._migrate_v1_to_v2()
            else:
                self.conn.executescript(SCHEMA_V2_SQL)

            with self._write_tx():
                now = str(time.time())
                self.conn.execute(
                    "INSERT INTO _simpac_meta(key, value) VALUES ('schema_version', '2') "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value"
                )
                self.conn.execute(
                    "INSERT OR IGNORE INTO _simpac_meta(key, value) VALUES ('created_at', ?)",
                    (now,),
                )

    def _migrate_v1_to_v2(self) -> None:
        """Non-destructively migrate an existing v0.1 `.simpac` file to v0.2."""
        cols = {
            r["name"]
            for r in self.conn.execute("PRAGMA table_info(_simpac_records)").fetchall()
        }
        additions = [
            ("scope", "TEXT NOT NULL DEFAULT 'default'"),
            ("kind", "TEXT NOT NULL DEFAULT 'fact'"),
            ("trust", "TEXT NOT NULL DEFAULT 'verified'"),
            ("status", "TEXT NOT NULL DEFAULT 'active'"),
            ("source_channel", "TEXT NOT NULL DEFAULT 'app'"),
            ("source_ref", "TEXT"),
            ("source_hash", "TEXT"),
            ("superseded_by", "TEXT"),
            ("tags_text", "TEXT NOT NULL DEFAULT ''"),
        ]
        for col, spec in additions:
            if col not in cols:
                self.conn.execute(f"ALTER TABLE _simpac_records ADD COLUMN {col} {spec}")

        # Populate tags_text for migrated rows and rebuild content-synced FTS5
        rows = self.conn.execute("SELECT rowid, tags_json FROM _simpac_records").fetchall()
        for r in rows:
            try:
                t_list = json.loads(r["tags_json"] or "[]")
                t_text = " ".join(str(x) for x in t_list)
            except Exception:
                t_text = ""
            self.conn.execute(
                "UPDATE _simpac_records SET tags_text = ? WHERE rowid = ?",
                (t_text, r["rowid"]),
            )
        self.conn.execute("DROP TABLE IF EXISTS _simpac_fts")
        self.conn.executescript(SCHEMA_V2_SQL)
        self.conn.execute("INSERT INTO _simpac_fts(_simpac_fts) VALUES ('rebuild')")

    def close(self) -> None:
        with self._lock:
            if self.path != ":memory:":
                try:
                    self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                except sqlite3.Error:
                    pass
            self.conn.close()

    def pack(self, dest_path: str | Path) -> str:
        """Create a clean, self-contained, single-file `.simpac` snapshot via SQLite online backup."""
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            target = sqlite3.connect(str(dest), isolation_level=None)
            try:
                self.conn.backup(target)
                target.execute("PRAGMA journal_mode = DELETE;")
                target.execute("VACUUM;")
            finally:
                target.close()
        if os.name == "posix":
            try:
                os.chmod(dest, 0o600)
            except OSError:
                pass
        return str(dest)

    # ------------------------------------------------------------------
    # Meta helpers
    # ------------------------------------------------------------------

    def get_meta(self, key: str, default: Optional[str] = None) -> Optional[str]:
        with self._lock:
            row = self.conn.execute(
                "SELECT value FROM _simpac_meta WHERE key = ?", (key,)
            ).fetchone()
            return row["value"] if row else default

    def set_meta(self, key: str, value: str) -> None:
        with self._write_tx():
            self.conn.execute(
                "INSERT INTO _simpac_meta(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    # ------------------------------------------------------------------
    # Record CRUD (Documents, Memories, Trust, Lineage)
    # ------------------------------------------------------------------

    def insert_record(
        self,
        collection: str,
        content: str,
        data: Dict[str, Any],
        tags: Sequence[str],
        vector: Optional[Any],
        *,
        scope: str = "default",
        kind: str = "fact",
        trust: str = "verified",
        status: str = "active",
        source_channel: str = "app",
        source_ref: Optional[str] = None,
        source_hash: Optional[str] = None,
        superseded_by: Optional[str] = None,
        importance: float = 1.0,
        pinned: bool = False,
        record_id: Optional[str] = None,
        created_at: Optional[float] = None,
        allow_overwrite: bool = True,
    ) -> str:
        rid = record_id or str(uuid.uuid4())
        now = created_at if created_at is not None else time.time()
        vec_blob = pack_vector(vector) if vector is not None else None
        vec_dim = vector_dim(vector) if vector is not None else 0
        tags_list = [str(t) for t in tags]
        tags_text = " ".join(tags_list)

        with self._write_tx():
            existing = self.conn.execute(
                "SELECT 1 FROM _simpac_records WHERE id = ? LIMIT 1", (rid,)
            ).fetchone()
            if existing is not None:
                if not allow_overwrite:
                    raise FileExistsError(f"Record '{rid}' already exists.")
                self.conn.execute(
                    """
                    UPDATE _simpac_records SET
                        collection = ?, scope = ?, kind = ?, trust = ?, status = ?,
                        source_channel = ?, source_ref = ?, source_hash = ?, superseded_by = ?,
                        content = ?, data_json = ?, tags_json = ?, tags_text = ?,
                        vector = ?, vector_dim = ?, importance = ?, pinned = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        collection, scope, kind, trust, status,
                        source_channel, source_ref, source_hash, superseded_by,
                        content, json.dumps(data, ensure_ascii=False),
                        json.dumps(tags_list, ensure_ascii=False), tags_text,
                        vec_blob, vec_dim, float(importance), 1 if pinned else 0, now,
                        rid,
                    ),
                )
            else:
                self.conn.execute(
                    """
                    INSERT INTO _simpac_records (
                        id, collection, scope, kind, trust, status,
                        source_channel, source_ref, source_hash, superseded_by,
                        content, data_json, tags_json, tags_text,
                        vector, vector_dim, importance, pinned,
                        created_at, updated_at, last_accessed_at, access_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                    """,
                    (
                        rid, collection, scope, kind, trust, status,
                        source_channel, source_ref, source_hash, superseded_by,
                        content, json.dumps(data, ensure_ascii=False),
                        json.dumps(tags_list, ensure_ascii=False), tags_text,
                        vec_blob, vec_dim, float(importance), 1 if pinned else 0,
                        now, now, now,
                    ),
                )
        return rid

    def update_record_state(
        self,
        record_id: str,
        *,
        trust: Optional[str] = None,
        status: Optional[str] = None,
        superseded_by: Optional[str] = None,
    ) -> bool:
        sets: List[str] = ["updated_at = ?"]
        params: List[Any] = [time.time()]
        if trust is not None:
            sets.append("trust = ?")
            params.append(trust)
        if status is not None:
            sets.append("status = ?")
            params.append(status)
        if superseded_by is not None:
            sets.append("superseded_by = ?")
            params.append(superseded_by)
        params.append(record_id)
        with self._write_tx():
            cur = self.conn.execute(
                f"UPDATE _simpac_records SET {', '.join(sets)} WHERE id = ?",
                params,
            )
            return cur.rowcount > 0

    def update_record_vector(self, record_id: str, vector: Any) -> None:
        blob = pack_vector(vector)
        dim = vector_dim(vector)
        with self._write_tx():
            self.conn.execute(
                "UPDATE _simpac_records SET vector = ?, vector_dim = ? WHERE id = ?",
                (blob, dim, record_id),
            )

    def get_record(self, record_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self.conn.execute(
                f"SELECT {_RECORD_COLUMNS} FROM _simpac_records WHERE id = ?",
                (record_id,),
            ).fetchone()
            return self._row_to_record(row) if row else None

    def get_records_by_ids(self, record_ids: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        """Batch fetch records via a single IN (...) query (eliminates N+1 lookups)."""
        unique = list(dict.fromkeys(record_ids))
        if not unique:
            return {}
        out: Dict[str, Dict[str, Any]] = {}
        with self._lock:
            # Chunk into batches of 400 to stay well below SQLite variable limit
            for i in range(0, len(unique), 400):
                chunk = unique[i : i + 400]
                placeholders = ",".join("?" for _ in chunk)
                rows = self.conn.execute(
                    f"SELECT {_RECORD_COLUMNS} FROM _simpac_records WHERE id IN ({placeholders})",
                    chunk,
                ).fetchall()
                for r in rows:
                    rec = self._row_to_record(r)
                    out[rec["id"]] = rec
        return out

    def list_records(
        self,
        *,
        collection: Optional[str] = None,
        scope: Optional[str] = None,
        statuses: Optional[Sequence[str]] = None,
        trusts: Optional[Sequence[str]] = None,
        has_source_ref: bool = False,
        missing_vector: bool = False,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        sql = f"SELECT {_RECORD_COLUMNS} FROM _simpac_records"
        clauses: List[str] = []
        params: List[Any] = []
        if collection is not None:
            clauses.append("collection = ?")
            params.append(collection)
        if scope is not None:
            clauses.append("scope = ?")
            params.append(scope)
        if statuses:
            ph = ",".join("?" for _ in statuses)
            clauses.append(f"status IN ({ph})")
            params.extend(statuses)
        if trusts:
            ph = ",".join("?" for _ in trusts)
            clauses.append(f"trust IN ({ph})")
            params.extend(trusts)
        if has_source_ref:
            clauses.append("source_ref IS NOT NULL AND source_ref != ''")
        if missing_vector:
            clauses.append("vector IS NULL")
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY updated_at DESC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(_clamp_limit(limit))
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
            return [self._row_to_record(r) for r in rows]

    def delete_record(self, record_id: str) -> bool:
        with self._write_tx():
            # Content-synced FTS5 trigger handles FTS removal in O(1) automatically!
            cur = self.conn.execute(
                "DELETE FROM _simpac_records WHERE id = ?", (record_id,)
            )
            self.conn.execute(
                "DELETE FROM _simpac_edges WHERE source_id = ? OR target_id = ?",
                (record_id, record_id),
            )
            self.conn.execute(
                "DELETE FROM _simpac_lineage WHERE child_id = ? OR parent_id = ?",
                (record_id, record_id),
            )
            return cur.rowcount > 0

    def touch_records(self, record_ids: Sequence[str]) -> None:
        if not record_ids:
            return
        now = time.time()
        with self._write_tx():
            self.conn.executemany(
                "UPDATE _simpac_records SET access_count = access_count + 1, "
                "last_accessed_at = ? WHERE id = ?",
                [(now, rid) for rid in record_ids],
            )

    # ------------------------------------------------------------------
    # Content-Synced FTS5 Search (AND-first, OR-fallback, Sigmoid BM25)
    # ------------------------------------------------------------------

    def fts_search(
        self,
        query: str,
        *,
        collection: Optional[str] = None,
        scope: Optional[str] = None,
        statuses: Optional[Sequence[str]] = ("active",),
        limit: int = 20,
    ) -> List[Tuple[str, float]]:
        """Run calibrated BM25 search over content-synced FTS5 with Unicode & code identifiers."""
        raw_tokens = tokenize(query)
        tokens = [t for t in raw_tokens if len(t) >= 2 and t not in _FTS_STOPWORDS]
        if not tokens:
            tokens = [t for t in raw_tokens if len(t) >= 2]
        if not tokens:
            return []
        unique_tokens = list(dict.fromkeys(tokens))[:16]

        def _escape(tok: str) -> str:
            return tok.replace('"', '""')

        and_expr = " AND ".join(f'"{_escape(t)}"*' for t in unique_tokens)
        or_expr = " OR ".join(f'"{_escape(t)}"*' for t in unique_tokens)

        def _run_expr(expr: str) -> List[Tuple[str, float]]:
            clauses = ["_simpac_fts MATCH ?"]
            params: List[Any] = [expr]
            if collection is not None:
                clauses.append("r.collection = ?")
                params.append(collection)
            if scope is not None:
                clauses.append("r.scope = ?")
                params.append(scope)
            if statuses:
                ph = ",".join("?" for _ in statuses)
                clauses.append(f"r.status IN ({ph})")
                params.extend(statuses)
            sql = (
                "SELECT r.id AS record_id, bm25(_simpac_fts) AS rank "
                "FROM _simpac_fts "
                "JOIN _simpac_records r ON r.rowid = _simpac_fts.rowid "
                f"WHERE {' AND '.join(clauses)} "
                "ORDER BY rank LIMIT ?"
            )
            params.append(_clamp_limit(limit, maximum=500))
            with self._lock:
                try:
                    rows = self.conn.execute(sql, params).fetchall()
                except sqlite3.OperationalError:
                    return []
            # Confirmed FTS5 MATCH gets a monotonic [0.35, 1.0) score so small scopes
            # where df >= N/2 (SQLite clamped IDF ~1e-6) never collapse exact matches to 0.
            out: List[Tuple[str, float]] = []
            for r in rows:
                raw_bm25 = max(0.0, float(-r["rank"]))
                norm = 0.35 + 0.65 * (raw_bm25 / (raw_bm25 + 2.0))
                out.append((r["record_id"], norm))
            return out

        # Single-token queries run directly at full weight; multi-token queries prefer AND then OR fallback
        if len(unique_tokens) == 1:
            return _run_expr(or_expr)

        results = _run_expr(and_expr)
        if len(results) < min(limit, 5):
            seen = {rid for rid, _ in results}
            for rid, score in _run_expr(or_expr):
                if rid not in seen:
                    results.append((rid, score * 0.85))
                    seen.add(rid)
                    if len(results) >= limit:
                        break
        return results

    # ------------------------------------------------------------------
    # Vector Loading (Works with NumPy OR pure stdlib array('f'))
    # ------------------------------------------------------------------

    def fetch_vectors(
        self,
        *,
        collection: Optional[str] = None,
        scope: Optional[str] = None,
        statuses: Optional[Sequence[str]] = ("active",),
        expected_dim: Optional[int] = None,
        limit: int = 50_000,
    ) -> Tuple[List[str], Any]:
        clauses = ["vector IS NOT NULL"]
        params: List[Any] = []
        if collection is not None:
            clauses.append("collection = ?")
            params.append(collection)
        if scope is not None:
            clauses.append("scope = ?")
            params.append(scope)
        if statuses:
            ph = ",".join("?" for _ in statuses)
            clauses.append(f"status IN ({ph})")
            params.extend(statuses)
        if expected_dim is not None:
            clauses.append("vector_dim = ?")
            params.append(int(expected_dim))

        sql = (
            "SELECT id, vector, vector_dim FROM _simpac_records "
            f"WHERE {' AND '.join(clauses)} "
            "ORDER BY updated_at DESC LIMIT ?"
        )
        params.append(_clamp_limit(limit, maximum=100_000))

        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()

        empty = _np.empty((0, 0), dtype=_np.float32) if has_numpy() else []
        if not rows:
            return [], empty

        ids: List[str] = []
        vecs: List[Any] = []
        target_dim: Optional[int] = expected_dim
        for r in rows:
            blob = r["vector"]
            dim = int(r["vector_dim"])
            if not isinstance(blob, (bytes, bytearray)) or dim <= 0:
                continue
            if target_dim is None:
                target_dim = dim
            if dim != target_dim or len(blob) != target_dim * 4:
                continue
            ids.append(r["id"])
            vecs.append(unpack_vector(blob))
        if not vecs:
            return [], empty
        if has_numpy():
            return ids, _np.vstack(vecs)
        return ids, vecs

    # ------------------------------------------------------------------
    # Auto-Relationship Graph & Causal Lineage (WITH RECURSIVE Taint Tree)
    # ------------------------------------------------------------------

    def upsert_edge(
        self,
        source_id: str,
        target_id: str,
        relation: str,
        weight: float,
    ) -> None:
        if source_id == target_id:
            return
        self.upsert_edges_batch([(source_id, target_id, relation, float(weight))])

    def upsert_edges_batch(self, edges: Sequence[Tuple[str, str, str, float]]) -> None:
        if not edges:
            return
        now = time.time()
        filtered = [(s, t, r, float(w), now) for s, t, r, w in edges if s != t]
        if not filtered:
            return
        with self._write_tx():
            self.conn.executemany(
                """
                INSERT INTO _simpac_edges(source_id, target_id, relation, weight, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(source_id, target_id, relation)
                DO UPDATE SET weight = excluded.weight, created_at = excluded.created_at
                """,
                filtered,
            )

    def get_neighbors(
        self,
        record_id: str,
        min_weight: float = 0.0,
        relation: Optional[str] = None,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        safe_limit = _clamp_limit(limit, maximum=100)
        rel_clause = " AND relation = ?" if relation is not None else ""
        params_a: List[Any] = [record_id, float(min_weight)]
        params_b: List[Any] = [record_id, float(min_weight)]
        if relation is not None:
            params_a.append(relation)
            params_b.append(relation)
        sql = (
            f"SELECT target_id AS neighbor_id, relation, weight FROM _simpac_edges "
            f"WHERE source_id = ? AND weight >= ?{rel_clause} "
            f"UNION "
            f"SELECT source_id AS neighbor_id, relation, weight FROM _simpac_edges "
            f"WHERE target_id = ? AND weight >= ?{rel_clause} "
            f"ORDER BY weight DESC LIMIT ?"
        )
        with self._lock:
            rows = self.conn.execute(sql, params_a + params_b + [safe_limit]).fetchall()
        return [
            {
                "id": r["neighbor_id"],
                "relation": r["relation"],
                "weight": float(r["weight"]),
            }
            for r in rows
        ]

    def add_lineage_edges(
        self,
        child_id: str,
        parent_ids: Sequence[str],
        session_id: str = "",
    ) -> int:
        clean = [p for p in dict.fromkeys(parent_ids) if p and p != child_id]
        if not clean:
            return 0
        now = time.time()
        with self._write_tx():
            self.conn.executemany(
                """
                INSERT OR IGNORE INTO _simpac_lineage(child_id, parent_id, session_id, created_at)
                VALUES (?, ?, ?, ?)
                """,
                [(child_id, pid, session_id, now) for pid in clean],
            )
        return len(clean)

    def get_parents(self, child_id: str) -> List[str]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT parent_id FROM _simpac_lineage WHERE child_id = ?",
                (child_id,),
            ).fetchall()
            return [r["parent_id"] for r in rows]

    def query_descendants_recursive(
        self,
        root_id: str,
        max_depth: int = 12,
    ) -> List[Dict[str, Any]]:
        """Run a SQLite WITH RECURSIVE CTE to find all transitive causal descendants of `root_id`."""
        safe_depth = max(1, min(int(max_depth), 32))
        sql = """
        WITH RECURSIVE taint(node_id, parent_id, depth, path) AS (
            SELECT l.child_id, l.parent_id, 1, l.parent_id || '->' || l.child_id
            FROM _simpac_lineage l
            WHERE l.parent_id = ?
            UNION ALL
            SELECT l.child_id, l.parent_id, t.depth + 1, t.path || '->' || l.child_id
            FROM _simpac_lineage l
            JOIN taint t ON l.parent_id = t.node_id
            WHERE t.depth < ?
              AND instr(t.path, l.child_id) = 0
        )
        SELECT node_id, MIN(depth) AS min_depth, MIN(path) AS sample_path
        FROM taint
        GROUP BY node_id
        ORDER BY min_depth ASC
        """
        with self._lock:
            rows = self.conn.execute(sql, (root_id, safe_depth)).fetchall()
        return [
            {
                "id": r["node_id"],
                "depth": int(r["min_depth"]),
                "path": r["sample_path"],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Immutable Audit Event Ledger
    # ------------------------------------------------------------------

    def log_event(
        self,
        event_type: str,
        *,
        record_id: Optional[str] = None,
        session_id: Optional[str] = None,
        actor: str = "app",
        payload: Optional[Dict[str, Any]] = None,
    ) -> int:
        with self._write_tx():
            cur = self.conn.execute(
                """
                INSERT INTO _simpac_events(event_type, record_id, session_id, actor, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    event_type,
                    record_id,
                    session_id,
                    actor,
                    json.dumps(payload or {}, ensure_ascii=False),
                    time.time(),
                ),
            )
            return int(cur.lastrowid or 0)

    def list_events(self, limit: int = 50, record_id: Optional[str] = None) -> List[Dict[str, Any]]:
        safe_limit = _clamp_limit(limit, maximum=1000)
        sql = "SELECT seq, event_type, record_id, session_id, actor, payload_json, created_at FROM _simpac_events"
        params: List[Any] = []
        if record_id is not None:
            sql += " WHERE record_id = ?"
            params.append(record_id)
        sql += " ORDER BY seq DESC LIMIT ?"
        params.append(safe_limit)
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
        return [
            {
                "seq": int(r["seq"]),
                "event_type": r["event_type"],
                "record_id": r["record_id"],
                "session_id": r["session_id"],
                "actor": r["actor"],
                "payload": json.loads(r["payload_json"]),
                "created_at": float(r["created_at"]),
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Sandboxed Raw SQL & Introspection
    # ------------------------------------------------------------------

    def execute_sql(
        self,
        query: str,
        params: Sequence[Any] = (),
        *,
        read_only: bool = False,
        sandbox: bool = True,
        timeout_seconds: float = 2.0,
        max_rows: int = MAX_SQL_ROWS,
    ) -> List[Dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("SQL query must be a non-empty string.")
        if len(query) > MAX_SQL_LENGTH:
            raise ValueError(f"SQL query exceeds maximum length ({MAX_SQL_LENGTH} chars).")

        deadline = time.monotonic() + max(0.1, float(timeout_seconds))

        def _check_deadline() -> int:
            return 1 if time.monotonic() > deadline else 0

        with self._lock:
            if sandbox:
                self.conn.set_authorizer(_make_sql_authorizer(read_only=read_only))
            self.conn.set_progress_handler(_check_deadline, 10_000)
            try:
                cur = self.conn.execute(query, params)
                if cur.description is None:
                    return [{"rows_affected": cur.rowcount}]
                cols = [d[0] for d in cur.description]
                rows = cur.fetchmany(_clamp_limit(max_rows, maximum=MAX_SQL_ROWS))
                return [dict(zip(cols, row)) for row in rows]
            finally:
                self.conn.set_progress_handler(None, 0)
                if sandbox:
                    self.conn.set_authorizer(None)

    def list_collections(self) -> List[str]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT DISTINCT collection FROM _simpac_records ORDER BY collection"
            ).fetchall()
            return [r["collection"] for r in rows]

    def list_sql_tables(self) -> List[str]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE '_simpac_%' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
            return [r["name"] for r in rows]

    def stats(self, *, expose_full_path: bool = True) -> Dict[str, Any]:
        with self._lock:
            rec_count = self.conn.execute("SELECT COUNT(*) FROM _simpac_records").fetchone()[0]
            edge_count = self.conn.execute("SELECT COUNT(*) FROM _simpac_edges").fetchone()[0]
            lineage_count = self.conn.execute("SELECT COUNT(*) FROM _simpac_lineage").fetchone()[0]
            event_count = self.conn.execute("SELECT COUNT(*) FROM _simpac_events").fetchone()[0]
            status_rows = self.conn.execute(
                "SELECT status, COUNT(*) AS c FROM _simpac_records GROUP BY status"
            ).fetchall()
            trust_rows = self.conn.execute(
                "SELECT trust, COUNT(*) AS c FROM _simpac_records GROUP BY trust"
            ).fetchall()
            conflict_count = self.conn.execute(
                "SELECT COUNT(*) FROM _simpac_edges WHERE relation = 'possible_contradiction'"
            ).fetchone()[0]
            pending_vec = self.conn.execute(
                "SELECT COUNT(*) FROM _simpac_records WHERE vector IS NULL AND status = 'active'"
            ).fetchone()[0]

        collections = self.list_collections()
        sql_tables = self.list_sql_tables()
        file_size = 0
        display_path = self.path
        if self.path != ":memory:":
            p = Path(self.path)
            if p.exists():
                file_size = p.stat().st_size
            if not expose_full_path:
                display_path = p.name
        return {
            "schema_version": 2,
            "path": display_path,
            "file_size_bytes": file_size,
            "records": rec_count,
            "by_status": {r["status"]: int(r["c"]) for r in status_rows},
            "by_trust": {r["trust"]: int(r["c"]) for r in trust_rows},
            "graph_edges": edge_count,
            "lineage_edges": lineage_count,
            "conflicts": conflict_count,
            "events": event_count,
            "pending_vectors": pending_vec,
            "collections": collections,
            "sql_tables": sql_tables,
        }

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "collection": row["collection"],
            "scope": row["scope"],
            "kind": row["kind"],
            "trust": row["trust"],
            "status": row["status"],
            "source_channel": row["source_channel"],
            "source_ref": row["source_ref"],
            "source_hash": row["source_hash"],
            "superseded_by": row["superseded_by"],
            "content": row["content"],
            "data": json.loads(row["data_json"]),
            "tags": json.loads(row["tags_json"]),
            "importance": float(row["importance"]),
            "pinned": bool(row["pinned"]),
            "created_at": float(row["created_at"]),
            "updated_at": float(row["updated_at"]),
            "last_accessed_at": float(row["last_accessed_at"]),
            "access_count": int(row["access_count"]),
        }
