<p align="center">
  <img src="https://raw.githubusercontent.com/jimiejosh/Simpac/main/assets/simpac-logo.jpg" alt="Simpac Logo" width="260" />
</p>

<h1 align="center">Simpac</h1>

<p align="center">
  <strong>The database that actually answers back... and refuses to let AI hallucinations poison your data.</strong><br/>
  56 KB. Zero dependencies. One portable <code>.simpac</code> file.<br/>
  SQL + JSON Documents + Full-Text Search + Causal Taint Rollback + Plain-English <code>ASK</code> + Stdio MCP.
</p>

<p align="center">
  <a href="https://pypi.org/project/simpac/">PyPI</a> &bull;
  <a href="https://github.com/jimiejosh/Simpac/releases/latest">Standalone Binaries (Linux / macOS / Windows)</a> &bull;
  <a href="https://github.com/jimiejosh/Simpac/blob/main/docs/FILE_FORMAT_SPEC.md">File Format Spec</a> &bull;
  <a href="https://github.com/jimiejosh/Simpac/blob/main/SECURITY.md">Security Policy</a>
</p>

<p align="center">
  <a href="https://mcpservers.org/servers/jimiejosh/simpac">
    <img src="https://mcpservers.org/badge.svg" alt="Listed on mcpservers.org" />
  </a>
  <a href="https://glama.ai/mcp/servers/jimiejosh/Simpac">
    <img src="https://glama.ai/mcp/servers/jimiejosh/Simpac/badges/score.svg" alt="jimiejosh/Simpac MCP server on Glama" />
  </a>
</p>

---

## See It in 15 Seconds

Install in 2 seconds (`pip install simpac` or grab a zero-Python binary below), open a `.simpac` file, and talk to your database directly:

```text
$ simpac shell demo.simpac
Simpac v0.2.4: opening 'demo.simpac' (type HELP for commands, EXIT to quit)
Embedding backend: stdlib_trigram | Session: sess_92b476839bf7

simpac> COMMIT Production API runs on port 8080.
simpac> RECORD Production API runs on port 9090.
{
  "trust": "unverified",
  "conflicts": [
    {
      "content": "Production API runs on port 8080.",
      "trust": "verified",
      "reason": "value_conflict",
      "overlap": 0.667
    }
  ]
}

simpac> ASK how are you?

No matching records were found in Simpac. Store relevant data first or broaden your search.

simpac> ASK where does the productio api run?

Production API runs on port 8080. [1]

[Conflict warning: 1 unverified record contradicts this answer and was excluded: [2] "Production API runs on port 9090." (use RETRACT or `simpac review` to resolve).]
```

Look at what just happened... **with zero API keys, zero LLM tokens, and zero external dependencies**:
1. `COMMIT` stored a **verified** ground-truth fact.
2. `RECORD` logged an agent write as **unverified** and immediately flagged the `8080` vs `9090` **value conflict at $0 LLM cost**.
3. `ASK how are you?` **refused to hallucinate** because nothing in the database matched.
4. `ASK where does the productio api run?` handled the typo (`productio`) offline, **answered strictly from the verified record**, excluded the contradicting unverified claim from the primary answer with a transparent conflict warning, and kept all hits available in `reply.hits` (pass `verified_only=True` on `db.ask()` to filter hits strictly to verified records).

---

## The Problem Simpac Solves

Today, giving an app or AI agent persistent memory forces a painful trade-off:
* **Traditional databases** (MySQL, Postgres, SQLite) store rows reliably, but they do not understand meaning, cannot reply in plain English, and know nothing about AI memory provenance.
* **Vector DBs and flat RAG memory tools** require 3 to 4 moving parts (Docker + Postgres/Mongo + Vector DB + Graph DB + embedding APIs)... and when an AI agent hallucinates on Day 1, that bad fact silently propagates into Day-10 decisions. Your only options are deleting the source (leaving tainted downstream memories alive) or wiping the entire database (destroying valid work).

**Simpac collapses that entire stack into one 56 KB, single-file `.simpac` database:**

| What You Need | Without Simpac | With Simpac |
| :--- | :--- | :--- |
| **Install size** | 250 MB+ ML deps + Docker containers | **56 KB** pure stdlib wheel (or 1 standalone binary) |
| **Storage modes** | Separate SQL DB + Mongo + FTS + Vector DB | **All in one `.simpac` file** (SQL + JSON + FTS5 + Graph + optional ONNX) |
| **AI Hallucinations** | Silent drift or wipe the whole DB | **Surgical `taint_tree()` + `retract()`** quarantines ONLY poisoned descendants |
| **Contradictions** | Paid LLM judge on every write | **Deterministic write-time conflict flagging** at **$0 LLM cost** |
| **Stale docs/code** | Forgotten until production breaks | **SHA-256 `source_ref` anchors** (`check_stale()`) catch modified/deleted files |
| **Agent Integration** | Custom glue code | **Built-in 4-tool stdio MCP server** (`simpac mcp`) + hardened HTTP API |

---

## Install (Takes 3 Seconds)

### Python / PyPI

```bash
pip install simpac                # 56 KB zero-dependency core (pure Python 3.10+ stdlib)
pip install "simpac[semantic]"    # + optional local offline ONNX neural vectors (BAAI/bge-small)
pip install "simpac[server]"      # + optional hardened FastAPI HTTP server
pip install "simpac[all]"         # Everything
```

### Standalone Cross-OS Binaries (Zero Python Required)

Download directly from [GitHub Releases](https://github.com/jimiejosh/Simpac/releases/latest) (checksums in `SHA256SUMS.txt`):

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

---

## Interactive Shell Command Cheat Sheet

Launch the interactive shell anytime with `simpac shell demo.simpac` (type `HELP` inside the shell). Every command you can run:

| Command | Example | What It Does |
| :--- | :--- | :--- |
| **`COMMIT`** | `COMMIT Production API runs on port 8080.` | Stores a **verified** ground-truth memory (human/app channel). |
| **`RECORD`** | `RECORD Staging uses port 9090.` | Stores an **unverified** agent memory, auto-links session lineage, and flags contradictions. |
| **`RECALL`** | `RECALL production api port` | Scoped, token-budgeted recall (adds returned IDs to your session read-set). |
| **`ASK`** | `ASK where does the production api run?` | Replies directly in **plain English** from stored data (zero hallucinations on missing data). |
| **`TAINT`** | `TAINT <record_id>` | Runs SQLite `WITH RECURSIVE` to map every downstream memory derived from `<record_id>`. |
| **`RETRACT`** | `RETRACT <record_id> quarantine` | Surgically retracts a bad memory and quarantines **only** unsupported tainted descendants. |
| **`STALE`** | `STALE` | Re-hashes file-anchored memories (`source_ref`) to flag code/config drift. |
| **`SYNC`** | `SYNC ./docs docs` | Idempotently chunks and syncs Markdown/text files with SHA-256 deduplication. |
| **`REFRESH-STALE`** | `REFRESH-STALE` | Re-syncs modified anchored files and retracts orphaned missing files in one command. |
| **`INSERT`** | `INSERT users {"name":"Ada","score":98}` | MongoDB-style JSON document insert into any collection. |
| **`FIND`** | `FIND users {"score":{"$gte":90}}` | MongoDB-style query (`$eq`, `$ne`, `$gt`, `$gte`, `$lt`, `$lte`, `$in`, `$contains`). |
| **`SEARCH`** | `SEARCH api port` | Hybrid search combining Content-Synced FTS5 (BM25), vectors, and graph neighbors. |
| **`SQL`** | `SELECT * FROM notes WHERE SEMANTIC(body,'slow laptop') > 0.4` | Standard sandboxed SQLite SQL with native `SEMANTIC(col, query)` support. |
| **`MODE`** | `MODE memory_decay=on fuzzy_recall=on` | Toggle cognitive modes (`semantics`, `fuzzy_recall`, `memory_decay`, `auto_graph`, `reply_mode`). |
| **`RUN`** | `RUN stats` / `RUN summarize` | Execute active database commands (`stats`, `summarize`, `relink`, `prune_decayed`, `neighbors`). |
| **`LOG`** | `LOG 20` | Inspect the immutable audit event ledger. |
| **`PACK`** | `PACK backup.simpac` | Export a compacted, single-file portable snapshot online. |

---

## Python SDK Examples

### 1. Anti-Poisoning Causal Lineage & Surgical Rollback

```python
from simpac import Simpac

with Simpac("brain.simpac") as db:
    # 1. Ground-truth rule from your app or human channel (trust='verified')
    db.commit_verified(
        "Production API runs on port 8080.",
        scope="infra",
        source_ref="config.yaml",  # Auto-hashes file for `db.check_stale()`
    )

    # 2. Agent writes a hallucination (always trust='unverified'; flags conflict at $0 LLM cost)
    bad = db.record_agent("Legacy webhook runs on port 9999.", scope="infra")

    # 3. Later session reads the hallucination and derives a downstream decision
    with db.session("run_102") as s:
        s.recall("9999", scope="infra")
        tainted = s.record_agent("Open firewall ingress for port 9999.", scope="infra")

    # 4. Inspect causal blast radius & surgically quarantine ONLY the poisoned branch
    tree = db.taint_tree(bad.id)
    report = db.retract(bad.id, cascade="quarantine", reason="Hallucinated port")
    print("Retracted:", report.retracted_ids)
    print("Quarantined:", report.quarantined_ids)
    print("Preserved:", report.preserved_ids)  # Nodes with independent verified parents survive!
```

### 2. Multipurpose SQL + Mongo-Style JSON + Plain-English `ask()`

```python
from simpac import Simpac

with Simpac("app.simpac") as db:
    # MongoDB-style JSON documents
    db.insert("users", {"name": "Ada", "role": "Engineer", "score": 98})
    top = db.find("users", {"score": {"$gte": 90}})

    # Sandboxed SQL + native SEMANTIC()
    db.sql("CREATE TABLE IF NOT EXISTS notes (id INTEGER PRIMARY KEY, body TEXT)")
    db.sql("INSERT INTO notes (body) VALUES (?)", ("Troubleshooting slow laptop performance",))
    rows = db.sql(
        "SELECT body, SEMANTIC(body, 'fix slow laptop') AS score FROM notes ORDER BY score DESC"
    )

    # Ask in plain English directly from stored data
    reply = db.ask("How do I fix a slow laptop?")
    print(reply.answer)

    # First-class Python inspection & Markdown sync parity with CLI
    sync_rep = db.sync_path("./docs", scope="docs")       # Idempotent SHA-256 Markdown sync
    stale_items = db.stale()                              # Dict-like StaleItem list
    refresh_rep = db.refresh_stale()                      # Re-sync modified, retract missing
    print(db.status())                                    # Records, trust, conflicts, stale count
    print(db.stats())                                     # Full telemetry & active modes
```

### CLI Workflows: Markdown Sync, Staleness Refresh & Human Review

```bash
# Sync a Markdown folder idempotently (zero duplicate chunks on re-run)
simpac sync brain.simpac ./docs --scope docs

# Re-sync modified files & retract missing ones automatically
simpac refresh-stale brain.simpac

# Interactive human triage for unverified, conflicted, or stale memories ([v]erify / [q]uarantine / [r]etract / [s]kip)
simpac review brain.simpac
```

---

## Plug Into Any AI Agent or Language

### Built-In 4-Tool Stdio MCP Server (Claude Desktop, Cursor, OpenAI Agents, Custom Agents)

```bash
simpac mcp brain.simpac
```

Drop straight into **Claude Desktop** or **Cursor** (`mcpServers` config):

```json
{
  "mcpServers": {
    "simpac": {
      "command": "simpac",
      "args": ["mcp", "/path/to/brain.simpac"]
    }
  }
}
```

Exposes strictly 4 channel-enforced tools over NDJSON JSON-RPC 2.0 with OS `fd 1` stdout isolation:
* `memory_recall` (scoped, token-budgeted recall; auto-tracks session read-set)
* `memory_record` (hard-locked to `trust="unverified"`, `source_channel="mcp"`)
* `memory_supersede` (immutable replacement preserving audit history)
* `memory_status` (ledger health, conflict count, and stale file-anchored memories)

### Hardened Local HTTP API (`pip install "simpac[server]"`)

```bash
simpac serve brain.simpac --port 7420 --api-key "your-strong-key"
```

Secured out of the box with mandatory Bearer API key authentication (`hmac.compare_digest`), anti-DNS-rebinding `TrustedHostMiddleware`, 1 MB body cap, token-bucket rate limiting, HTTP security headers, SSRF-hardened LLM bridge, and `/sql` disabled by default.

### Cross-OS & Multi-Language Clients (Node.js & Java)

Every `.simpac` file is an endian-independent SQLite 3 binary container governed by the [Simpac File Format v2 Specification](https://github.com/jimiejosh/Simpac/blob/main/docs/FILE_FORMAT_SPEC.md).

* **Node.js (Zero npm Dependencies):** [clients/node/simpac-client.mjs](https://github.com/jimiejosh/Simpac/blob/main/clients/node/simpac-client.mjs)
* **Java 11+ (Zero Maven Dependencies):** [clients/java/SimpacClient.java](https://github.com/jimiejosh/Simpac/blob/main/clients/java/SimpacClient.java)
* **Roadmap & Day-14 Rust Core Gate:** See [docs/ROADMAP_GATE.md](https://github.com/jimiejosh/Simpac/blob/main/docs/ROADMAP_GATE.md) for the Day-14 validation criteria unlocking the unified Rust `libsimpac` core (`PyO3`, `napi-rs`, `UniFFI`/Java, Go, WASM).

---

## Development & Tests

```bash
git clone https://github.com/jimiejosh/Simpac.git
cd Simpac
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[all,dev]"
pytest -v
```

## License

MIT
