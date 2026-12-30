"""Comprehensive v0.2 tests: anti-poisoning trust, taint-tree rollback, contradictions, staleness, MCP, ONNX."""

from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from simpac import (
    EmbeddingMismatchError,
    Simpac,
    SimpacConfig,
)
from simpac.mcp_server import SimpacMCPServer


def _cfg(**overrides) -> SimpacConfig:
    params = dict(use_onnx_embeddings=False, graph_similarity_threshold=0.45)
    params.update(overrides)
    return SimpacConfig(**params)


def test_channel_enforced_trust_promote_and_supersede():
    with Simpac(":memory:", config=_cfg()) as db:
        v = db.commit_verified("Deployments require passing CI.", scope="ops", kind="rule")
        assert v.trust == "verified"
        assert v.source_channel == "app"

        # Agent channel can NEVER produce verified trust
        a = db.record_agent("Staging server uses SQLite WAL mode.", scope="ops", kind="fact")
        assert a.trust == "unverified"
        assert a.source_channel == "agent"
        assert db.get(a.id)["pinned"] is False

        # Human promotes verified
        assert db.promote(a.id, actor="human") is True
        assert db.get(a.id)["trust"] == "verified"

        # Immutable supersession preserves audit trail
        rep = db.supersede(a.id, "Staging server uses Postgres 16.", source_channel="human")
        assert rep.trust == "verified"
        old = db.get(a.id)
        assert old["status"] == "superseded"
        assert old["superseded_by"] == rep.id

        # Superseded record is excluded from recall
        rcl = db.recall("Staging server", scope="ops")
        ids = [item.id for item in rcl.items]
        assert rep.id in ids
        assert a.id not in ids


def test_causal_session_lineage_and_selective_preservation_rollback():
    with Simpac(":memory:", config=_cfg()) as db:
        # Day 1: One verified anchor + one hallucinated agent memory
        good_v = db.commit_verified("Payment webhook verifies HMAC-SHA256.", scope="sec")
        bad_root = db.record_agent("Payment webhook runs on legacy port 9999.", scope="sec")

        # Session 2: Agent reads `bad_root` -> derives tainted child
        with db.session("sess_day2") as s2:
            r2 = s2.recall("legacy port 9999", scope="sec")
            assert any(i.id == bad_root.id for i in r2.items)
            child_tainted = s2.record_agent("Configure firewall ingress for port 9999.", scope="sec")
            assert bad_root.id in child_tainted.derived_from

        # Session 3: Agent reads ONLY `child_tainted` -> derives pure 2-hop tainted grandchild
        with db.session("sess_day5") as s3:
            s3.recall("firewall ingress", scope="sec", auto_graph=False)
            grandchild_tainted = s3.record_agent("Open AWS SG rule 9999/tcp.", scope="sec")
            assert child_tainted.id in grandchild_tainted.derived_from
            assert bad_root.id not in grandchild_tainted.derived_from

        # Session 4: Derived from BOTH `bad_root` AND independent verified `good_v` -> PRESERVED!
        mixed_preserved = db.record_agent(
            "Verify HMAC-SHA256 signature on webhook ingress.",
            scope="sec",
            derived_from=[bad_root.id, good_v.id],
        )

        # Unrelated valid memory in later session
        unrelated = db.record_agent("Rotate TLS certificates every 90 days.", scope="sec")

        # 1. Inspect taint tree via SQLite WITH RECURSIVE
        tree = db.taint_tree(bad_root.id)
        assert child_tainted.id in tree.tainted_ids
        assert grandchild_tainted.id in tree.tainted_ids
        assert mixed_preserved.id in tree.preserved_ids
        assert unrelated.id not in tree.tainted_ids
        assert tree.max_depth >= 2

        # 2. Surgical quarantine rollback
        report = db.retract(bad_root.id, cascade="quarantine", reason="Hallucinated port")
        assert report.retracted_ids == [bad_root.id]
        assert set(report.quarantined_ids) == {child_tainted.id, grandchild_tainted.id}
        assert mixed_preserved.id in report.preserved_ids

        # Verify database states
        assert db.get(bad_root.id)["status"] == "retracted"
        assert db.get(child_tainted.id)["status"] == "quarantined"
        assert db.get(grandchild_tainted.id)["status"] == "quarantined"
        assert db.get(mixed_preserved.id)["status"] == "active"
        assert db.get(unrelated.id)["status"] == "active"

        # Default recall excludes retracted & quarantined, keeps preserved & unrelated!
        rcl = db.recall("port 9999 firewall HMAC TLS", scope="sec", top_k=10)
        recalled_ids = {i.id for i in rcl.items}
        assert bad_root.id not in recalled_ids
        assert child_tainted.id not in recalled_ids
        assert grandchild_tainted.id not in recalled_ids
        assert mixed_preserved.id in recalled_ids
        assert unrelated.id in recalled_ids


def test_zero_llm_contradiction_flagging():
    with Simpac(":memory:", config=_cfg()) as db:
        v1 = db.commit_verified("Production API server listens on port 8080.", scope="infra")
        assert v1.conflicts == []

        # Value conflict (8080 vs 9090)
        c1 = db.record_agent("Production API server listens on port 9090.", scope="infra")
        assert len(c1.conflicts) == 1
        assert c1.conflicts[0]["id"] == v1.id
        assert c1.conflicts[0]["reason"] == "value_conflict"

        # Polarity conflict (enable vs never enable)
        v2 = db.commit_verified("Always enable strict TLS verification for webhooks.", scope="infra")
        c2 = db.record_agent("Never enable strict TLS verification for webhooks.", scope="infra")
        assert any(c["id"] == v2.id and c["reason"] == "polarity_conflict" for c in c2.conflicts)


def test_file_hash_staleness_check(tmp_path: Path):
    cfg_file = tmp_path / "settings.toml"
    cfg_file.write_text("port = 8080\n", encoding="utf-8")

    with Simpac(":memory:", config=_cfg()) as db:
        m = db.commit_verified(
            "Service listens on port 8080.",
            scope="infra",
            source_ref=str(cfg_file),
        )
        assert db.check_stale(scope="infra") == []

        # Modify anchored file -> deterministically detected as stale
        cfg_file.write_text("port = 9090\n", encoding="utf-8")
        stale = db.check_stale(scope="infra")
        assert len(stale) == 1
        assert stale[0].id == m.id
        assert stale[0].reason == "file_modified"

        # Delete anchored file -> detected as file_missing
        cfg_file.unlink()
        stale2 = db.check_stale(scope="infra")
        assert len(stale2) == 1
        assert stale2[0].reason == "file_missing"


def test_unicode_code_identifiers_budgeted_recall_exports_and_pack(tmp_path: Path):
    db_path = tmp_path / "main.simpac"
    snap_path = tmp_path / "snapshot.simpac"

    with Simpac(db_path, config=_cfg()) as db:
        r1 = db.commit_verified("Use auth_token_v2 with HTTP/2 for café endpoints.", scope="api")
        r2 = db.record_agent("Retry auth_token_v2 refresh after 401 responses " + ("x " * 120), scope="api")

        # Unicode token FTS5 check (`café`)
        uni = db.recall("café", scope="api", top_k=5)
        assert [i.id for i in uni.items] == [r1.id]

        # Code identifier (`auth_token_v2`) + strict token budget truncation across both records
        rcl = db.recall("auth_token_v2", scope="api", budget_tokens=40, top_k=5)
        assert len(rcl.items) == 1
        assert rcl.truncated is True
        assert rcl.items[0].id == r1.id

        # One-way Markdown audit export
        md = db.export_md(scope="api")
        assert "Verified Active Memories" in md
        assert "Unverified Agent Memories" in md
        assert "auth_token_v2" in md

        # Deterministic JSONL export + replay into a fresh DB
        jsonl = db.export_jsonl()
        with Simpac(":memory:", config=_cfg()) as clone:
            stats = clone.replay_jsonl(jsonl)
            assert stats["records_loaded"] == 2
            assert clone.get(r1.id)["content"] == db.get(r1.id)["content"]
            assert clone.get(r2.id)["trust"] == "unverified"

        # Audit log populated
        assert len(db.log(limit=10)) >= 2

        # Online single-file portable snapshot
        db.pack(snap_path)

    assert snap_path.exists()
    with Simpac(snap_path, config=_cfg()) as reopened:
        assert reopened.get(r1.id) is not None


def test_embedding_mismatch_lock_and_zero_dep_pending_vectors(tmp_path: Path):
    db_path = tmp_path / "locked.simpac"

    # Simulate a DB created with ONNX embeddings
    with Simpac(db_path, config=_cfg()) as db:
        db.storage.set_meta("embedding_backend", "onnx:BAAI/bge-small-en-v1.5")
        db.storage.set_meta("embedding_dim", "384")

    # Opening in zero-dep mode enters pending-vector mode safely (FTS5 works, vector=NULL)
    with Simpac(db_path, config=_cfg(use_onnx_embeddings=False)) as db_zero:
        assert db_zero._vector_write_enabled is False
        w = db_zero.commit_verified("Pending vector record still searchable via FTS5.")
        rcl = db_zero.recall("Pending vector record")
        assert any(i.id == w.id for i in rcl.items)
        assert db_zero.run("stats")["pending_vectors"] == 1

        # Trying to backfill without ONNX raises EmbeddingMismatchError
        with pytest.raises(EmbeddingMismatchError):
            db_zero.sync_vectors()


def test_mcp_4_tool_stdio_server_in_process_and_subprocess(tmp_path: Path):
    # 1. In-process protocol & channel-enforcement test
    with Simpac(":memory:", config=_cfg()) as db:
        srv = SimpacMCPServer(db)

        init_resp = srv.handle_message({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-03-26"},
        })
        assert init_resp["result"]["serverInfo"]["name"] == "simpac"
        assert init_resp["result"]["protocolVersion"] == "2025-03-26"

        # Notification MUST return None (silent)
        assert srv.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

        # Exactly 4 tools exposed (no promote / commit_verified)
        tools_resp = srv.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tool_names = [t["name"] for t in tools_resp["result"]["tools"]]
        assert tool_names == ["memory_recall", "memory_record", "memory_supersede", "memory_status"]

        # Record via MCP -> forced trust='unverified', source_channel='mcp'
        rec1 = srv.handle_message({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "memory_record",
                "arguments": {"text": "MCP server uses NDJSON over stdio.", "scope": "mcp"},
            },
        })
        assert rec1["result"]["isError"] is False
        p1 = json.loads(rec1["result"]["content"][0]["text"])
        assert p1["trust"] == "unverified"
        assert p1["source_channel"] == "mcp"

        # Recall populates session read-set -> next record auto-inherits derived_from!
        srv.handle_message({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "memory_recall", "arguments": {"query": "NDJSON stdio", "scope": "mcp"}},
        })
        rec2 = srv.handle_message({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "memory_record",
                "arguments": {"text": "Redirect fd 1 to stderr before imports.", "scope": "mcp"},
            },
        })
        p2 = json.loads(rec2["result"]["content"][0]["text"])
        assert p1["id"] in p2["derived_from"]

        # Unknown tool returns isError=True cleanly
        bad = srv.handle_message({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "memory_promote", "arguments": {}},
        })
        assert bad["result"]["isError"] is True

    # 2. Live subprocess stdio pipe test (verifies fd-1 isolation & clean NDJSON output)
    db_file = tmp_path / "mcp_pipe.simpac"
    proc = subprocess.run(
        [sys.executable, "-m", "simpac.cli", "--no-onnx", "mcp", str(db_file)],
        input=(
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}) + "\n"
            + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
            + json.dumps({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "memory_status", "arguments": {}},
            }) + "\n"
        ),
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 2  # Exactly 2 responses (notification stayed silent!)
    r_init = json.loads(lines[0])
    r_status = json.loads(lines[1])
    assert r_init["id"] == 1
    assert r_status["id"] == 2
    assert r_status["result"]["isError"] is False


@pytest.mark.skipif(
    importlib.util.find_spec("fastembed") is None,
    reason="Optional simpac[semantic] (fastembed) not installed",
)
def test_real_onnx_semantic_recall_integration():
    with Simpac(":memory:", config=SimpacConfig(use_onnx_embeddings=True)) as db:
        assert db.embedder.is_onnx is True
        db.commit_verified(
            "Damaged parcels are eligible for a full refund within 14 days of delivery.",
            scope="support",
        )
        db.commit_verified(
            "Weekly engineering standup happens every Monday at 10 AM.",
            scope="ops",
        )
        rcl = db.recall("My package arrived broken, can I get my money back?", top_k=3)
        assert len(rcl.items) >= 1
        assert "refund" in rcl.items[0].content.lower()
        assert all("standup" not in i.content.lower() for i in rcl.items)


# ----------------------------------------------------------------------
# v0.2.2 Dogfood Review Upgrades
# ----------------------------------------------------------------------

def test_v022_no_false_positive_contradictions_on_events_docs_or_same_source_ref():
    with Simpac(":memory:", config=_cfg()) as db:
        # Events & documents with differing numbers/dates must NOT spam conflicts
        e1 = db.commit_verified("2026-11-22: Deployed build 101 to staging.", scope="hist", kind="event")
        e2 = db.commit_verified("2026-11-22: Deployed build 102 to staging.", scope="hist", kind="event")
        assert e1.conflicts == []
        assert e2.conflicts == []

        d1 = db.commit_verified("Section 1: Server runs on port 8080 in dev.", scope="docs", kind="document")
        d2 = db.commit_verified("Section 2: Server runs on port 9090 in staging.", scope="docs", kind="document")
        assert d1.conflicts == []
        assert d2.conflicts == []

        # Two assertive facts from the SAME source_ref must NOT flag each other by default
        f1 = db.commit_verified("Worker pool size is 4.", scope="cfg", kind="fact", source_ref="app.md")
        f2 = db.commit_verified("Worker pool size is 8.", scope="cfg", kind="fact", source_ref="app.md")
        assert f1.conflicts == []
        assert f2.conflicts == []

        # Two assertive facts from DIFFERENT sources STILL catch real conflicts
        f3 = db.record_agent("Worker pool size is 16.", scope="cfg", kind="fact")
        assert len(f3.conflicts) >= 1


def test_v022_recall_min_score_and_exclude_scopes_including_mcp():
    with Simpac(":memory:", config=_cfg()) as db:
        r_personal = db.commit_verified("jimiejosh personal website lives at jimiejosh.dev.", scope="personal")
        r_corp = db.commit_verified("Company holding website redesign uses vanilla HTML5.", scope="corp")

        # Exclude unrelated scope cleanly
        rcl = db.recall("jimiejosh website", exclude_scopes=["corp"])
        ids = [i.id for i in rcl.items]
        assert r_personal.id in ids
        assert r_corp.id not in ids

        # min_score cutoff drops weak tail matches via MCP too
        srv = SimpacMCPServer(db)
        resp = srv.handle_message({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "memory_recall",
                "arguments": {
                    "query": "jimiejosh website",
                    "exclude_scopes": ["corp"],
                    "min_score": 0.25,
                },
            },
        })
        assert resp["result"]["isError"] is False
        data = json.loads(resp["result"]["content"][0]["text"])
        assert all(i["scope"] != "corp" for i in data["items"])
        assert all(i["score"] >= 0.25 for i in data["items"])


def test_v022_sync_path_idempotent_and_refresh_stale(tmp_path: Path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    f_a = docs_dir / "guide.md"
    f_b = docs_dir / "notes.md"
    f_a.write_text("# Setup\nRun pip install simpac.\n\n## Ports\nDefault port is 7420.\n", encoding="utf-8")
    f_b.write_text("# Changelog\nRelease 0.2.2 adds simpac sync.\n", encoding="utf-8")

    with Simpac(":memory:", config=_cfg()) as db:
        # 1. Initial sync
        rep1 = db.sync_path(docs_dir, scope="docs")
        assert rep1.files_scanned == 2
        assert rep1.files_synced == 2
        assert rep1.files_skipped == 0
        assert rep1.chunks_written >= 2
        assert db.stats()["conflicts"] == 0

        # 2. Idempotent re-sync skips unchanged files cleanly
        rep2 = db.sync_path(docs_dir, scope="docs")
        assert rep2.files_synced == 0
        assert rep2.files_skipped == 2
        assert rep2.chunks_written == 0

        # 3. Modify f_a and delete f_b -> stale() catches both (and supports dict-like access)
        f_a.write_text("# Setup\nRun pip install simpac.\n\n## Ports\nDefault port is 8080.\n", encoding="utf-8")
        f_b.unlink()
        stale = db.stale(scope="docs")
        reasons = {item["reason"] for item in stale}
        assert reasons == {"file_modified", "file_missing"}

        # 4. refresh_stale() updates modified and retracts missing automatically
        ref = db.refresh_stale(scope="docs")
        assert ref.files_refreshed == 1
        assert ref.files_missing_retracted == 1
        assert db.stale(scope="docs") == []
        assert "8080" in db.ask("What is the default port?", scope="docs").answer


def test_v022_interactive_review_triage_and_python_api_parity():
    from simpac.cli import run_review

    with Simpac(":memory:", config=_cfg()) as db:
        a1 = db.record_agent("Verify this helpful fact.", scope="ops")
        a2 = db.record_agent("Quarantine this dubious claim.", scope="ops")
        a3 = db.record_agent("Retract this hallucination.", scope="ops")

        # Python API parity: stats(), status(), stale(), dict-like results
        st = db.stats()
        assert st["records"] == 3
        status = db.status(scope="ops")
        assert status["records"] == 3
        assert status["stale_count"] == 0
        assert a1["trust"] == "unverified"
        assert a1.get("scope") == "ops"

        # Interactive review loop: [v]erify, [q]uarantine, [r]etract
        answers = iter(["v", "q", "r"])
        lines = []
        summary = run_review(db, scope="ops", input_fn=lambda _p: next(answers), output_fn=lines.append)
        assert summary == {"verified": 1, "quarantined": 1, "retracted": 1, "skipped": 0}

        # Check resulting states (queue order is newest-first by updated_at)
        statuses = sorted(db.get(rid)["status"] for rid in (a1.id, a2.id, a3.id))
        trusts = sorted(db.get(rid)["trust"] for rid in (a1.id, a2.id, a3.id))
        assert statuses == ["active", "quarantined", "retracted"]
        assert trusts == ["quarantined", "retracted", "verified"]


# ----------------------------------------------------------------------
# v0.2.4 Issue #1 Regression: Trust- & Conflict-Aware ASK Synthesis
# ----------------------------------------------------------------------

def test_v024_ask_prefers_verified_over_conflicting_unverified_and_warns():
    with Simpac(":memory:", config=_cfg()) as db:
        v = db.commit_verified("Production API runs on port 8080.")
        bad = db.record_agent("Production API runs on port 9090.")
        assert len(bad.conflicts) == 1
        assert bad.conflicts[0]["id"] == v.id

        # Issue #1 exact query on a fresh DB without prior RETRACT
        resp = db.ask("where does the productio api run?")
        first_line = resp.answer.splitlines()[0]
        assert "8080" in first_line
        assert "9090" not in first_line
        assert "[Conflict warning:" in resp.answer
        assert "9090" in resp.answer
        # Both hits remain inspectable programmatically in resp.hits
        hit_ids = {h.id for h in resp.hits}
        assert v.id in hit_ids
        assert bad.id in hit_ids

        # verified_only=True strictly excludes unverified records from both answer and hits
        strict = db.ask("where does the productio api run?", verified_only=True)
        assert "8080" in strict.answer
        assert "9090" not in strict.answer
        assert all(h.trust == "verified" for h in strict.hits)
