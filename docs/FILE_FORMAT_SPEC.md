# Simpac File Format Specification (v2)

**Status**: Stable (`schema_version = 2`)
**Container**: SQLite 3 binary database file (`.simpac`)
**Cross-OS Compatibility**: Endian-independent and byte-compatible across Linux, macOS, Windows, Android, iOS, and WebAssembly.

Any runtime (Python, Node.js, Java, Rust, Go, C#) that implements this specification can read, query, verify, and mutate the exact same `.simpac` file interchangeably.

---

## 1. Container & Concurrency Rules

1. **File Format**: Standard SQLite 3 database file (`header magic: "SQLite format 3\000"`).
2. **File Permissions (POSIX)**: New `.simpac` files MUST be created with owner-only mode `0600`.
3. **Required Connection Pragmas**:
   - `PRAGMA foreign_keys = ON;`
   - `PRAGMA busy_timeout = 5000;`
   - `PRAGMA journal_mode = WAL;` (for live multi-reader/writer files)
   - `PRAGMA synchronous = NORMAL;`
4. **Write Serialization**: All write transactions MUST start with `BEGIN IMMEDIATE` (never deferred lock upgrades) to avoid multi-process `SQLITE_BUSY` deadlocks.
5. **Single-File Portable Packing (`pack`)**: Before copying or shipping a `.simpac` file across machines, run SQLite online backup into a target file with `PRAGMA journal_mode = DELETE; VACUUM;` (or `PRAGMA wal_checkpoint(TRUNCATE);` on clean close) so no sidecar `-wal` or `-shm` files are required.

---

## 2. Canonical Internal Tables

All Simpac internal tables are prefixed with `_simpac_`. User SQL tables may use any name not starting with `_simpac_` or `sqlite_`.

### 2.1 `_simpac_meta` (Key-Value Metadata & Embedding Lock)
```sql
CREATE TABLE IF NOT EXISTS _simpac_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
```
Reserved keys:
- `schema_version`: `"2"`
- `created_at`: Unix epoch timestamp string (float)
- `embedding_backend`: e.g. `"stdlib_trigram"` or `"onnx:BAAI/bge-small-en-v1.5"`
- `embedding_dim`: e.g. `"256"` or `"384"`

**Embedding Lock Invariant**:
- Implementations MUST NEVER write vectors from a different model/space into a database locked to another `embedding_backend`.
- If a zero-dependency runtime opens a database locked to an `onnx:*` backend, it MUST write `vector = NULL, vector_dim = 0` (pending-vector mode). Records remain immediately searchable via FTS5 and can be backfilled later via `sync_vectors()`.

### 2.2 `_simpac_records` (Unified Documents, Memories, Trust & Staleness)
```sql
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
```

Allowed enum values:
- `trust`: `verified` | `unverified` | `quarantined` | `retracted`
- `status`: `active` | `quarantined` | `retracted` | `superseded`
- `source_channel`: `app` | `human` | `ci` | `agent` | `mcp`
- `kind`: `fact` | `rule` | `constraint` | `failed_attempt` | `document` | `event` | `preference`

**Channel-Enforced Security Invariant**:
- Writes arriving via `agent` or `mcp` channels MUST ALWAYS set `trust = 'unverified'` and `pinned = 0`.
- Only `app`, `human`, or `ci` channels may create `trust = 'verified'` records or call `promote()`.

### 2.3 Binary Vector Encoding (`vector` BLOB)
- Contiguous IEEE 754 **little-endian `float32`** array (`<f` struct order).
- Byte length MUST equal `vector_dim * 4`.
- Vectors MUST be unit L2-normalized (`||v||_2 == 1.0`) so cosine similarity equals dot product (`dot(a, b)`).
- Readers MUST validate `len(vector) == vector_dim * 4` before decoding and skip malformed blobs cleanly.

### 2.4 `_simpac_fts` (Content-Synced Full-Text Index)
```sql
CREATE VIRTUAL TABLE IF NOT EXISTS _simpac_fts USING fts5(
    content,
    tags_text,
    content='_simpac_records',
    content_rowid='rowid',
    tokenize="porter unicode61 tokenchars '_./-'"
);
```
Synchronized automatically in O(1) via `AFTER INSERT`, `AFTER DELETE`, and `AFTER UPDATE OF content, tags_text` SQLite triggers.

### 2.5 `_simpac_edges` (Semantic, Tag, Contradiction & Supersession Graph)
```sql
CREATE TABLE IF NOT EXISTS _simpac_edges (
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    relation TEXT NOT NULL,
    weight REAL NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (source_id, target_id, relation)
);
```
Standard relations: `semantic_link`, `tag_link`, `possible_contradiction`, `supersedes`, `related_to`.

### 2.6 `_simpac_lineage` (Causal Read-Set Provenance DAG)
```sql
CREATE TABLE IF NOT EXISTS _simpac_lineage (
    child_id TEXT NOT NULL,
    parent_id TEXT NOT NULL,
    session_id TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    PRIMARY KEY (child_id, parent_id)
);
```

### 2.7 `_simpac_events` (Immutable Audit Event Log)
```sql
CREATE TABLE IF NOT EXISTS _simpac_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    record_id TEXT,
    session_id TEXT,
    actor TEXT NOT NULL DEFAULT 'app',
    payload_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);
```

---

## 3. Canonical Taint-Aware Rollback Algorithm

Given a poisoned root record `root_id`:
1. Traverse `_simpac_lineage` transitively using SQLite `WITH RECURSIVE` (cycle-safe via path check, depth-ordered ascending):
   ```sql
   WITH RECURSIVE taint(node_id, parent_id, depth, path) AS (
       SELECT l.child_id, l.parent_id, 1, l.parent_id || '->' || l.child_id
       FROM _simpac_lineage l
       WHERE l.parent_id = ?
       UNION ALL
       SELECT l.child_id, l.parent_id, t.depth + 1, t.path || '->' || l.child_id
       FROM _simpac_lineage l
       JOIN taint t ON l.parent_id = t.node_id
       WHERE t.depth < ? AND instr(t.path, l.child_id) = 0
   )
   SELECT node_id, MIN(depth) AS min_depth, MIN(path) AS sample_path
   FROM taint
   GROUP BY node_id
   ORDER BY min_depth ASC;
   ```
2. **Selective Preservation**: Initialize `tainted = {root_id}`. For each descendant `D` in ascending depth order:
   - Skip if `D.status IN ('retracted', 'superseded')`.
   - If `D` has no parent in `tainted`, mark `D` as `preserved`.
   - Else if `D` has at least one parent `P` where `P NOT IN tainted`, `P.status == 'active'`, and `P.trust == 'verified'`, mark `D` as `preserved`.
   - Else add `D` to `tainted`.
3. **Retraction**:
   - Mark `root_id` as `status = 'retracted', trust = 'retracted'`.
   - If `cascade == 'quarantine'`, mark every other node in `tainted` as `status = 'quarantined', trust = 'quarantined'`.
   - If `cascade == 'deactivate'`, mark every other node in `tainted` as `status = 'retracted', trust = 'retracted'`.
   - Leave all `preserved` and unrelated nodes completely untouched.

---

## 4. Wire Protocols (Cross-Language Interoperability)

### 4.1 Stdio MCP Protocol (`simpac mcp <db>`)
- Transport: Newline-delimited JSON-RPC 2.0 (NDJSON) over `stdin` / `stdout`.
- OS `fd 1` MUST be isolated before importing libraries so stray logs/warnings route exclusively to `stderr`.
- Tool surface is strictly capped at 4 channel-enforced tools:
  1. `memory_recall`
  2. `memory_record` (always `trust='unverified'`, `source_channel='mcp'`)
  3. `memory_supersede` (always `trust='unverified'`, `source_channel='mcp'`)
  4. `memory_status`

### 4.2 Deterministic JSONL Ledger Format (`export-jsonl` / `replay-jsonl`)
One JSON object per line (`sort_keys=True`, UTF-8), sorted by `(created_at, id)`:
```json
{"collection":"memories","content":"...","created_at":1700000000.0,"data":{"text":"..."},"derived_from":["..."],"id":"...","importance":1.0,"kind":"fact","pinned":false,"scope":"default","source_channel":"app","source_hash":null,"source_ref":null,"status":"active","superseded_by":null,"tags":[],"trust":"verified","type":"record"}
```
