<p align="center">
  <img src="https://raw.githubusercontent.com/jimiejosh/Simpac/main/assets/simpac-logo.jpg" alt="Simpac Logo" width="260" />
</p>

<h1 align="center">Simpac v0.2</h1>

<p align="center">
  <strong>Zero-dependency, single-file AI-native database and anti-poisoning causal memory ledger.</strong><br/>
  SQL + JSON Documents + Content-Synced FTS5 + Causal Taint-Aware Rollback + Zero-LLM Contradiction Flagging + Optional Local ONNX Vectors + 4-Tool Stdio MCP.
</p>

---

## Why Simpac?

Traditional databases match exact strings. Flat vector databases and black-box AI memory tools silently let a single Day-1 hallucination poison Day-10 agent decisions, forcing an ugly choice: delete only the source (leaving tainted downstream memories alive) or wipe the entire database (destroying valid work).

**Simpac** solves both inside one portable `.simpac` file with **zero mandatory third-party dependencies** (pure Python 3.10+ stdlib + `sqlite3`):

* **Zero-Dependency Core (<100 KB):** Installs instantly with zero heavy native ML bloat. Add `pip install "simpac[semantic]"` whenever you want local offline ONNX embeddings (`BAAI/bge-small-en-v1.5`), and `pip install "simpac[server]"` for the hardened FastAPI HTTP server.
* **Channel-Enforced Trust & Quarantine:** Separates `commit_verified()` (app/human/CI) from `record_agent()` (LLM/MCP). Agent writes land as `trust="unverified"` by default; an LLM physically cannot forge `verified` trust.
* **Automatic Session Causal Lineage & Surgical Taint-Aware Rollback:** Inside `with db.session("run_42") as s:`, every `recall()` records returned IDs into the session read-set, and every `record_agent()` automatically stores `derived_from` lineage edges. When hallucination `R1` is caught days later, `db.taint_tree(R1)` (SQLite `WITH RECURSIVE`) traces every affected descendant, **preserves** any node backed by an independent `verified` parent, and `db.retract(R1, cascade="quarantine")` surgically isolates ONLY the poisoned branch.
* **Zero-LLM Write-Time Contradiction Flagging & File-Hash Staleness:** Every write flags conflicting active memories in the same scope at $0 LLM token cost; `source_ref` + SHA-256 lets `db.check_stale()` deterministically spot memories invalidated by code or config edits.
* **Multipurpose Storage & Hybrid Retrieval:** Standard sandboxed **SQL** (plus `SEMANTIC(col, 'query')`), **MongoDB-style JSON collections**, **Content-Synced FTS5** (Unicode + code-identifier tokenization), optional **ONNX vectors**, **token-budgeted `recall()`**, **offline English `ask()`**, **one-way Markdown / deterministic JSONL audit exports**, **`pack()` single-file snapshots**, and a **zero-dep 4-tool stdio MCP server** (`simpac mcp`).
* **Hardened by Default:** Multi-process `BEGIN IMMEDIATE` write locking, `0600` DB file permissions, SQLite `set_authorizer` sandboxing, mandatory Bearer API key + anti-DNS-rebinding `TrustedHostMiddleware` on `simpac serve`, SSRF-hardened LLM bridge, and fd-1 isolated stdio MCP.

---

## Quickstart

### Install (Python / PyPI)

```bash
# Zero-dependency core (56 KB pure stdlib + sqlite3)
pip install simpac

# Optional local offline ONNX semantic embeddings
pip install "simpac[semantic]"

# Optional hardened HTTP API server
pip install "simpac[server]"

# Everything
pip install "simpac[all]"
```

### Standalone Cross-OS Binaries (Zero Python Required)

Download directly from [GitHub Releases](https://github.com/jimiejosh/Simpac/releases/latest) (SHA-256 checksums included in `SHA256SUMS.txt`):

**Linux (x64):**
```bash
curl -fsSL https://github.com/jimiejosh/Simpac/releases/latest/download/simpac-linux-x64 -o simpac && chmod +x simpac
./simpac shell brain.simpac
```

**macOS (Apple Silicon):**
```bash
curl -fsSL https://github.com/jimiejosh/Simpac/releases/latest/download/simpac-macos-arm64 -o simpac && chmod +x simpac
./simpac shell brain.simpac
```

**Windows (PowerShell):**
```powershell
Invoke-WebRequest -Uri "https://github.com/jimiejosh/Simpac/releases/latest/download/simpac-windows-x64.exe" -OutFile "simpac.exe"
.\simpac.exe shell brain.simpac
```

### Anti-Poisoning Causal Memory & Surgical Rollback

```python
from simpac import Simpac

with Simpac("brain.simpac") as db:
    # 1. Verified rule from app/human channel
    v = db.commit_verified("Production API runs on port 8080.", scope="infra", source_ref="config.yaml")

    # 2. Agent session automatically tracks read-set -> derived_from lineage
    with db.session("run_101") as s:
        bad = s.record_agent("Production API uses port 9090.", scope="infra")
        print("Conflicts flagged at $0 LLM cost:", bad.conflicts)

    with db.session("run_102") as s:
        s.recall("production API port", scope="infra")
        tainted_plan = s.record_agent("Deploy nginx proxy targeting port 9090.", scope="infra")

    # 3. Inspect causal blast radius & surgically retract ONLY the poisoned branch
    tree = db.taint_tree(bad.id)
    report = db.retract(bad.id, cascade="quarantine", reason="Hallucinated port")
    print("Retracted:", report.retracted_ids)
    print("Quarantined:", report.quarantined_ids)
    print("Preserved:", report.preserved_ids)
```

### Multipurpose SQL, JSON Documents & Offline English Ask

```python
from simpac import Simpac

with Simpac("app.simpac") as db:
    # MongoDB-style JSON collection
    db.insert("users", {"name": "Ada", "role": "Engineer", "score": 98})
    top = db.find("users", {"score": {"$gte": 90}})

    # Sandboxed SQL + native SEMANTIC()
    db.sql("CREATE TABLE IF NOT EXISTS notes (id INTEGER PRIMARY KEY, body TEXT)")
    db.sql("INSERT INTO notes (body) VALUES (?)", ("Troubleshooting sluggish notebook performance",))
    rows = db.sql("SELECT body, SEMANTIC(body, 'slow laptop') AS score FROM notes ORDER BY score DESC")

    # Plain-English reply directly from stored data
    reply = db.ask("How do we troubleshoot notebook performance?")
    print(reply.answer)
```

### Zero-Dep Stdio MCP Server (Claude Desktop, Cursor, OpenAI Agents, Custom Agents)

```bash
simpac mcp brain.simpac
```

Exposes strictly 4 channel-enforced tools (`memory_recall`, `memory_record`, `memory_supersede`, `memory_status`) over NDJSON JSON-RPC 2.0 with OS fd-1 stdout pipe isolation.

### Interactive CLI Shell & Hardened HTTP API

```bash
simpac shell brain.simpac
simpac serve brain.simpac --port 7420 --api-key "your-strong-key"
```

---

## Cross-OS & Multi-Language Portability

Every `.simpac` file is a byte-compatible, endian-independent SQLite 3 binary container governed by the formal [Simpac File Format v2 Specification](https://github.com/jimiejosh/Simpac/blob/main/docs/FILE_FORMAT_SPEC.md).

* **Zero-Python Standalone Binaries (Linux, macOS, Windows):** Tagged releases automatically compile and attach standalone executables (`simpac-linux-x64`, `simpac-macos-arm64`, `simpac-windows-x64.exe`) with SHA-256 checksums via `.github/workflows/release.yml`.
* **Node.js (Zero npm Dependencies):** See [clients/node/simpac-client.mjs](https://github.com/jimiejosh/Simpac/blob/main/clients/node/simpac-client.mjs) for a pure Node.js ESM adapter over `simpac mcp`.
* **Java 11+ (Zero Maven Dependencies):** See [clients/java/SimpacClient.java](https://github.com/jimiejosh/Simpac/blob/main/clients/java/SimpacClient.java) for a pure stdlib Java adapter over `simpac mcp`.
* **Roadmap & Day-14 Rust Core Gate:** See [docs/ROADMAP_GATE.md](https://github.com/jimiejosh/Simpac/blob/main/docs/ROADMAP_GATE.md) for the Day-14 validation criteria unlocking the unified Rust `libsimpac` core (`PyO3`, `napi-rs`, `UniFFI`/Java, Go, WASM).

---

## Running Tests

```bash
pytest -v
```

## License

MIT
