# Simpac Portability Roadmap & Day-14 Validation Gate

## Phase 1 (Live Now in v0.2.0): Path 1 + File Format Spec

Zero-overhead universal portability across Linux, macOS, Windows, Node.js, and Java without premature rewrite cost:

1. **Pure-Python Zero-Dep Package (`PyPI`)**: `pip install simpac` installs a `<100 KB` pure stdlib package on Python 3.10+ across all OSes.
2. **Standalone OS Executables (`GitHub Releases`)**: `.github/workflows/release.yml` compiles single-file native binaries (`simpac-linux-x64`, `simpac-macos-arm64`, `simpac-windows-x64.exe`) with SHA-256 checksums so users on any OS can run `simpac` with **zero Python installation**.
3. **Formal `.simpac` File Format v2 Spec**: [FILE_FORMAT_SPEC.md](FILE_FORMAT_SPEC.md) defines the exact cross-OS SQLite schema, binary vector layout, recursive taint rollback algorithm, JSONL schema, and 4-tool stdio MCP wire protocol.
4. **Zero-Dep Thin Language Clients**:
   - Node.js ESM (`clients/node/simpac-client.mjs`)
   - Java 11+ (`clients/java/SimpacClient.java`)
   Both communicate directly with the standalone `simpac mcp` binary over NDJSON stdio (zero external npm/Maven packages required).

---

## Day-14 Validation Gate (Hard Decision Checkpoint)

Before investing engineering weeks into a compiled Rust core, Simpac v0.2 MUST pass real-world validation:

1. **Hour-72 Internal Dogfood Gate**:
   - Run Simpac live inside an active Python agent / orchestrator for 72 hours.
   - Must produce genuine conflict alerts, staleness flags, or surgical retractions with zero ergonomic friction.
2. **Day-14 Public Release Gate (Measured 14 days after PyPI + Show HN / Reddit launch)**:
   - **PASS (Unlock Phase 2 Rust Core)** if ANY of the following hold:
     - `>= 100` GitHub stars, OR
     - `>= 200` organic PyPI downloads (excluding CI/mirrors), OR
     - Active external issues / PRs requesting native Node.js, Java, Go, or >100k-vector scale.
   - **FREEZE (Keep Lean Phase 1)** if `< 100` stars AND `< 200` organic installs AND `0` external issues/PRs. Maintain v0.2 cleanly as a fast zero-dep internal library with zero sunk rewrite cost.

---

## Phase 2 (Gated Behind Day-14 PASS): Path 2 Rust `libsimpac` Core

Once the Day-14 Gate passes, rebuild the ~1,500-line engine core once in **Rust** (`crates/simpac-core`) strictly conforming to `FILE_FORMAT_SPEC.md` v2:

- **Storage**: Embedded `rusqlite` (bundled SQLite + FTS5) + optional `usearch` / `sqlite-vec` ANN index + optional `ort` local ONNX Runtime.
- **Universal Multi-Language Bindings from One Codebase**:
  - **Python**: `PyO3` + `maturin` (drop-in replacement for pure-Python `simpac` with 50x faster vector/graph throughput)
  - **Node.js / TypeScript / Bun / Deno**: `napi-rs` (`npm install simpac`)
  - **Java / Kotlin / Android / Swift**: `UniFFI` / `JNI` (Maven Central)
  - **Go / C / C++ / C#**: C ABI (`libsimpac.so` / `.dylib` / `.dll`)
  - **Browser & Edge Workers**: `wasm32` (`WebAssembly`)
  - **Static CLI Binary**: ~5 to 10 MB standalone native binary for Linux, macOS, and Windows.
