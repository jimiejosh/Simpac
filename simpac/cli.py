"""Interactive CLI shell, MCP stdio launcher, and CLI subcommands for Simpac v0.2."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict

from .config import ReplyMode, SimpacConfig
from .engine import Simpac

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

SHELL_HELP = """
Simpac v0.2 Interactive Shell Commands:
  COMMIT <text>                      Commit a verified memory (human/app channel)
  RECORD <text>                      Record an unverified agent memory (tracks session lineage)
  RECALL <query>                     Scoped, token-budgeted recall (adds hits to session read-set)
  TAINT <record_id>                  Trace causal descendants with selective preservation
  RETRACT <record_id> [quarantine|deactivate|none]  Surgically retract poisoned branch
  STALE                              Detect active memories whose anchored files changed
  SYNC <path> [scope]                Idempotently sync Markdown/text file or folder into Simpac
  REFRESH-STALE [scope]              Re-sync modified anchored files and retract missing ones
  ASK <prompt>                       Ask in plain English; Simpac replies from stored data
  REMEMBER <text>                    Store a fact/memory into `memories`
  INSERT <collection> <json|text>    Insert a JSON document or text into a collection
  FIND <collection> [json_filter]    Mongo-style query over a collection
  SEARCH <query>                     Hybrid search (Content-Synced FTS5 + Vector + Graph)
  MODE key=val ...                   Toggle modes (semantics, fuzzy_recall, memory_decay, auto_graph, reply_mode)
  RUN <cmd> [json_args]              Run an active command (stats, summarize, relink, prune_decayed, neighbors)
  LOG [limit]                        Show immutable audit event ledger
  PACK <dest_path>                   Export clean single-file `.simpac` snapshot
  SELECT / CREATE / INSERT INTO ...  Execute sandboxed SQL (supports SEMANTIC(col, 'query'))
  HELP                               Show this help menu
  EXIT / QUIT                        Close Simpac
""".strip()


def _parse_bool(val: str) -> Any:
    low = val.lower()
    if low in ("on", "true", "1", "yes"):
        return True
    if low in ("off", "false", "0", "no"):
        return False
    return val


def _run_shell_line(db: Simpac, line: str, session: Any = None) -> bool:
    """Execute one shell command. Returns False if user requested exit."""
    raw = line.strip()
    if not raw:
        return True

    upper = raw.upper()
    if upper in ("EXIT", "QUIT", ".EXIT", ".QUIT"):
        return False
    if upper in ("HELP", ".HELP", "?"):
        print(SHELL_HELP)
        return True

    if upper.startswith("COMMIT "):
        text = raw[7:].strip()
        if not text:
            print("Usage: COMMIT <text>")
            return True
        res = (session or db).commit_verified(text)
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        return True

    if upper.startswith("RECORD "):
        text = raw[7:].strip()
        if not text:
            print("Usage: RECORD <text>")
            return True
        res = (session or db).record_agent(text)
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        return True

    if upper.startswith("RECALL "):
        query = raw[7:].strip()
        if not query:
            print("Usage: RECALL <query>")
            return True
        res = (session or db).recall(query)
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        return True

    if upper.startswith("TAINT "):
        rid = raw[6:].strip()
        if not rid:
            print("Usage: TAINT <record_id>")
            return True
        rep = db.taint_tree(rid)
        print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
        return True

    if upper.startswith("RETRACT "):
        parts = raw.split()
        if len(parts) < 2:
            print("Usage: RETRACT <record_id> [quarantine|deactivate|none]")
            return True
        rid = parts[1]
        cascade = parts[2] if len(parts) >= 3 else "quarantine"
        rep = db.retract(rid, cascade=cascade)
        print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
        return True

    if upper == "STALE":
        items = [s.to_dict() for s in db.check_stale()]
        print(json.dumps(items, indent=2, ensure_ascii=False))
        return True

    if upper.startswith("SYNC "):
        parts = raw.split()
        if len(parts) < 2:
            print("Usage: SYNC <path> [scope]")
            return True
        target_path = parts[1]
        sc = parts[2] if len(parts) >= 3 else "docs"
        rep = db.sync_path(target_path, scope=sc)
        print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
        return True

    if upper == "REFRESH-STALE" or upper.startswith("REFRESH-STALE "):
        parts = raw.split()
        sc = parts[1] if len(parts) >= 2 else None
        rep = db.refresh_stale(scope=sc)
        print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
        return True

    if upper == "LOG" or upper.startswith("LOG "):
        parts = raw.split()
        lim = int(parts[1]) if len(parts) >= 2 else 20
        print(json.dumps(db.log(limit=lim), indent=2, ensure_ascii=False))
        return True

    if upper.startswith("PACK "):
        dest = raw[5:].strip()
        if not dest:
            print("Usage: PACK <dest_path>")
            return True
        out = db.pack(dest)
        print(f"Packed single-file snapshot to '{out}'")
        return True

    if upper.startswith("ASK "):
        prompt = raw[4:].strip()
        if not prompt:
            print("Usage: ASK <prompt>")
            return True
        resp = db.ask(prompt)
        print(f"\n{resp.answer}\n")
        return True

    if upper.startswith("REMEMBER "):
        text = raw[9:].strip()
        if not text:
            print("Usage: REMEMBER <text>")
            return True
        rid = db.remember(text)
        print(f"Remembered [{rid[:8]}]")
        return True

    if upper.startswith("SEARCH "):
        query = raw[7:].strip()
        if not query:
            print("Usage: SEARCH <query>")
            return True
        hits = db.search(query)
        if not hits:
            print("No matching records found.")
            return True
        for idx, h in enumerate(hits, start=1):
            via = " [graph]" if h.via_graph else ""
            print(f"[{idx}] ({h.collection}|{h.trust} | score={h.score:.2f}{via}) {h.content}")
        return True

    if upper.startswith("INSERT ") and not upper.startswith("INSERT INTO "):
        parts = raw.split(None, 2)
        if len(parts) < 3:
            print("Usage: INSERT <collection> <json_or_text>")
            return True
        _, col, payload = parts
        try:
            doc = json.loads(payload)
        except json.JSONDecodeError:
            doc = payload
        rid = db.insert(col, doc)
        print(f"Inserted into '{col}' [{rid[:8]}]")
        return True

    if upper == "FIND" or upper.startswith("FIND "):
        parts = raw.split(None, 2)
        if len(parts) < 2:
            print("Usage: FIND <collection> [json_filter]")
            return True
        col = parts[1]
        flt: Dict[str, Any] | None = None
        if len(parts) == 3:
            parsed = json.loads(parts[2])
            if not isinstance(parsed, dict):
                raise ValueError("FIND filter must be a JSON object.")
            flt = parsed
        rows = db.find(col, flt)
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return True

    if upper.startswith("MODE "):
        pairs = raw[5:].strip().split()
        updates: Dict[str, Any] = {}
        for pair in pairs:
            if "=" not in pair:
                continue
            k, v = pair.split("=", 1)
            updates[k.strip()] = _parse_bool(v.strip())
        res = db.run("set_mode", **updates)
        print(json.dumps(res, indent=2))
        return True

    if upper == "RUN" or upper.startswith("RUN "):
        parts = raw.split(None, 2)
        if len(parts) < 2:
            print("Usage: RUN <command> [json_args]")
            return True
        cmd = parts[1]
        kwargs: Dict[str, Any] = {}
        if len(parts) == 3:
            parsed = json.loads(parts[2])
            if not isinstance(parsed, dict):
                raise ValueError("RUN arguments must be a JSON object.")
            kwargs = parsed
        res = db.run(cmd, **kwargs)
        if isinstance(res, str):
            print(res)
        else:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        return True

    rows = db.sql(raw)
    print(json.dumps(rows, indent=2, ensure_ascii=False))
    return True


def run_review(
    db: Simpac,
    *,
    scope: str | None = None,
    input_fn: Any = input,
    output_fn: Any = print,
) -> Dict[str, int]:
    """Interactive human-in-the-loop triage for unverified, conflicted, and stale memories."""
    queue = db.review_queue(scope=scope, limit=100)
    summary = {"verified": 0, "quarantined": 0, "retracted": 0, "skipped": 0}
    if not queue:
        output_fn("Nothing to review: no unverified, conflicted, or stale memories found.")
        return summary

    total = len(queue)
    output_fn(f"Simpac Review Queue: {total} item(s) to triage.\n")
    for idx, item in enumerate(queue, start=1):
        reasons = ", ".join(item["reasons"])
        output_fn(
            f"[{idx}/{total}] id={item['id'][:8]} | scope={item['scope']} | "
            f"kind={item['kind']} | trust={item['trust']} | flags={reasons}"
        )
        if item.get("source_ref"):
            output_fn(f"  source_ref: {item['source_ref']}")
        if item.get("conflicts"):
            output_fn(f"  conflicts:  {', '.join(c[:8] for c in item['conflicts'])}")
        output_fn(f"  content:    {item['content'][:300]}")

        while True:
            try:
                choice = str(input_fn("  Action [v]erify / [q]uarantine / [r]etract / [s]kip / [x]exit: ")).strip().lower()
            except (EOFError, KeyboardInterrupt):
                choice = "x"

            if choice in ("v", "verify"):
                db.promote(item["id"], actor="human")
                summary["verified"] += 1
                output_fn("  -> Verified.\n")
                break
            if choice in ("q", "quarantine"):
                db.quarantine(item["id"], reason="Human review quarantine", actor="human")
                summary["quarantined"] += 1
                output_fn("  -> Quarantined.\n")
                break
            if choice in ("r", "retract"):
                rep = db.retract(
                    item["id"],
                    cascade="quarantine",
                    reason="Human review retraction",
                    actor="human",
                )
                summary["retracted"] += 1
                output_fn(
                    f"  -> Retracted (quarantined {len(rep.quarantined_ids)} descendant(s), "
                    f"preserved {len(rep.preserved_ids)}).\n"
                )
                break
            if choice in ("s", "skip", ""):
                summary["skipped"] += 1
                output_fn("  -> Skipped.\n")
                break
            if choice in ("x", "exit", "quit"):
                output_fn(f"Review ended early: {json.dumps(summary)}")
                return summary
            output_fn("  Please enter v, q, r, s, or x.")

    output_fn(f"Review complete: {json.dumps(summary)}")
    return summary


def run_shell(db_path: str, config: SimpacConfig) -> None:
    print(f"Simpac v0.2.2: opening '{db_path}' (type HELP for commands, EXIT to quit)")
    with Simpac(db_path, config=config) as db, db.session() as sess:
        print(f"Embedding backend: {db.embedder.backend} | Session: {sess.session_id}")
        while True:
            try:
                line = input("simpac> ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            try:
                if not _run_shell_line(db, line, session=sess):
                    break
            except Exception as exc:
                print(f"Error: {exc}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="simpac",
        description="Simpac v0.2: Zero-dependency single-file AI database & anti-poisoning causal memory ledger.",
    )
    parser.add_argument(
        "--no-onnx",
        action="store_true",
        help="Use zero-dependency stdlib vector fallback instead of ONNX embeddings.",
    )
    sub = parser.add_subparsers(dest="command")

    p_shell = sub.add_parser("shell", help="Launch the interactive Simpac shell.")
    p_shell.add_argument("db", nargs="?", default="simpac.simpac", help="Path to .simpac file.")

    p_mcp = sub.add_parser("mcp", help="Run the zero-dependency 4-tool stdio MCP server.")
    p_mcp.add_argument("db", nargs="?", default="simpac.simpac", help="Path to .simpac file.")

    p_serve = sub.add_parser("serve", help="Run the hardened local Simpac HTTP API server (requires simpac[server]).")
    p_serve.add_argument("db", nargs="?", default="simpac.simpac", help="Path to .simpac file.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=7420)
    p_serve.add_argument("--api-key", default=None)
    p_serve.add_argument("--enable-docs", action="store_true")
    p_serve.add_argument("--enable-sql", action="store_true")

    p_ask = sub.add_parser("ask", help="Ask a single question in English against a .simpac file.")
    p_ask.add_argument("db", help="Path to .simpac file.")
    p_ask.add_argument("prompt", help="Natural-language question.")
    p_ask.add_argument(
        "--mode",
        choices=[m.value for m in ReplyMode],
        default=ReplyMode.ENGLISH_EXTRACTIVE.value,
    )

    p_sql = sub.add_parser("sql", help="Run a sandboxed SQL statement against a .simpac file.")
    p_sql.add_argument("db", help="Path to .simpac file.")
    p_sql.add_argument("query", help="SQL query.")

    p_taint = sub.add_parser("taint", help="Inspect causal taint tree for a record ID.")
    p_taint.add_argument("db", help="Path to .simpac file.")
    p_taint.add_argument("record_id", help="Root record ID.")

    p_retract = sub.add_parser("retract", help="Surgically retract a poisoned memory branch.")
    p_retract.add_argument("db", help="Path to .simpac file.")
    p_retract.add_argument("record_id", help="Root record ID.")
    p_retract.add_argument("--cascade", choices=["quarantine", "deactivate", "none"], default="quarantine")
    p_retract.add_argument("--reason", default="")

    p_stale = sub.add_parser("stale", help="Check file-anchored memories for staleness.")
    p_stale.add_argument("db", help="Path to .simpac file.")
    p_stale.add_argument("--scope", default=None)

    p_sync = sub.add_parser("sync", help="Idempotently sync a Markdown/text file or directory into Simpac.")
    p_sync.add_argument("db", help="Path to .simpac file.")
    p_sync.add_argument("path", help="File or directory path to sync.")
    p_sync.add_argument("--scope", default="docs", help="Scope namespace (default: docs).")
    p_sync.add_argument("--kind", default="document", help="Memory kind (default: document).")
    p_sync.add_argument("--chunk-chars", type=int, default=1200, help="Max characters per chunk (default: 1200).")

    p_refresh = sub.add_parser("refresh-stale", help="Re-sync modified anchored files and retract missing ones.")
    p_refresh.add_argument("db", help="Path to .simpac file.")
    p_refresh.add_argument("--scope", default=None)
    p_refresh.add_argument("--chunk-chars", type=int, default=1200)

    p_review = sub.add_parser("review", help="Interactive triage for unverified, conflicted, and stale memories.")
    p_review.add_argument("db", help="Path to .simpac file.")
    p_review.add_argument("--scope", default=None)

    p_md = sub.add_parser("export-md", help="Export a one-way Markdown audit report.")
    p_md.add_argument("db", help="Path to .simpac file.")
    p_md.add_argument("--scope", default=None)

    p_jsonl = sub.add_parser("export-jsonl", help="Export deterministic Git-friendly JSONL.")
    p_jsonl.add_argument("db", help="Path to .simpac file.")
    p_jsonl.add_argument("--scope", default=None)

    p_pack = sub.add_parser("pack", help="Export a single-file compacted `.simpac` snapshot.")
    p_pack.add_argument("db", help="Source .simpac file.")
    p_pack.add_argument("dest", help="Destination .simpac snapshot path.")

    p_stats = sub.add_parser("stats", help="Show database stats and active modes.")
    p_stats.add_argument("db", help="Path to .simpac file.")

    args = parser.parse_args(argv)
    config = SimpacConfig(use_onnx_embeddings=not args.no_onnx)

    if args.command in (None, "shell"):
        db_path = getattr(args, "db", "simpac.simpac")
        run_shell(db_path, config)
        return 0

    if args.command == "mcp":
        from .mcp_server import run_stdio_mcp

        return run_stdio_mcp(args.db, config=config)

    if args.command == "serve":
        try:
            import uvicorn
            from .server import create_app
        except ImportError:
            print(
                "Error: HTTP server dependencies are optional. Install with: pip install 'simpac[server]'",
                file=sys.stderr,
            )
            return 2

        explicit_key = args.api_key or os.environ.get("SIMPAC_API_KEY")
        if args.host not in _LOOPBACK_HOSTS and not explicit_key:
            print(
                "Error: Refusing to bind to non-loopback host without an explicit API key. "
                "Set SIMPAC_API_KEY or pass --api-key.",
                file=sys.stderr,
            )
            return 2

        allowed_hosts = ["127.0.0.1", "localhost", "[::1]"]
        if args.host not in _LOOPBACK_HOSTS:
            allowed_hosts.append(args.host)

        app = create_app(
            args.db,
            config=config,
            api_key=explicit_key,
            enable_raw_sql=args.enable_sql,
            sql_read_only=True,
            enable_docs=args.enable_docs,
            allowed_hosts=allowed_hosts,
        )
        if not explicit_key:
            print(
                f"Simpac generated ephemeral session API key (use Authorization: Bearer <key>): "
                f"{app.state.api_key}",
                file=sys.stderr,
            )
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    if args.command == "ask":
        with Simpac(args.db, config=config) as db:
            resp = db.ask(args.prompt, mode=ReplyMode(args.mode))
            print(resp.answer)
        return 0

    if args.command == "sql":
        with Simpac(args.db, config=config) as db:
            print(json.dumps(db.sql(args.query), indent=2, ensure_ascii=False))
        return 0

    if args.command == "taint":
        with Simpac(args.db, config=config) as db:
            print(json.dumps(db.taint_tree(args.record_id).to_dict(), indent=2, ensure_ascii=False))
        return 0

    if args.command == "retract":
        with Simpac(args.db, config=config) as db:
            rep = db.retract(args.record_id, cascade=args.cascade, reason=args.reason)
            print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
        return 0

    if args.command == "stale":
        with Simpac(args.db, config=config) as db:
            items = [s.to_dict() for s in db.check_stale(scope=args.scope)]
            print(json.dumps(items, indent=2, ensure_ascii=False))
        return 0

    if args.command == "sync":
        with Simpac(args.db, config=config) as db:
            rep = db.sync_path(
                args.path,
                scope=args.scope,
                kind=args.kind,
                chunk_chars=args.chunk_chars,
            )
            print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
        return 0

    if args.command == "refresh-stale":
        with Simpac(args.db, config=config) as db:
            rep = db.refresh_stale(scope=args.scope, chunk_chars=args.chunk_chars)
            print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
        return 0

    if args.command == "review":
        with Simpac(args.db, config=config) as db:
            run_review(db, scope=args.scope)
        return 0

    if args.command == "export-md":
        with Simpac(args.db, config=config) as db:
            print(db.export_md(scope=args.scope), end="")
        return 0

    if args.command == "export-jsonl":
        with Simpac(args.db, config=config) as db:
            print(db.export_jsonl(scope=args.scope), end="")
        return 0

    if args.command == "pack":
        with Simpac(args.db, config=config) as db:
            print(db.pack(args.dest))
        return 0

    if args.command == "stats":
        with Simpac(args.db, config=config) as db:
            print(json.dumps(db.run("stats"), indent=2, ensure_ascii=False))
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
