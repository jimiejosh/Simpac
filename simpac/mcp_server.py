"""Zero-dependency, OS fd-1 isolated 4-tool stdio MCP server for Simpac v0.2."""

from __future__ import annotations

import json
import math
import os
import sys
import uuid
from typing import Any, Dict, IO, List, Optional

from .config import SimpacConfig
from .engine import Simpac

SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2024-11-05")

MCP_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "memory_recall",
        "description": (
            "Search and recall active Simpac memories within a token budget. "
            "Automatically records returned IDs into the session read-set for causal lineage."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query or topic."},
                "scope": {"type": "string", "description": "Optional scope namespace."},
                "exclude_scopes": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of scopes to exclude from recall.",
                },
                "min_score": {
                    "type": "number",
                    "description": "Minimum relevance score cutoff in [0, 1] to prevent low-signal tail noise (default 0.05).",
                    "default": 0.05,
                },
                "budget_tokens": {
                    "type": "integer",
                    "description": "Approximate token budget (default 1200).",
                    "default": 1200,
                },
                "top_k": {
                    "type": "integer",
                    "description": "Max items to return (default 8).",
                    "default": 8,
                },
                "include_unverified": {
                    "type": "boolean",
                    "description": "Include unverified agent memories (default true).",
                    "default": True,
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_record",
        "description": (
            "Record an agent memory into Simpac. Always stored as trust='unverified' "
            "with automatic causal lineage from memories recalled earlier in this session "
            "and write-time contradiction checks."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Memory fact, constraint, or failed_attempt."},
                "scope": {"type": "string", "description": "Namespace scope (default 'default')."},
                "kind": {
                    "type": "string",
                    "enum": ["fact", "rule", "constraint", "failed_attempt", "document", "event", "preference"],
                    "description": "Memory kind (default 'fact').",
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional tags.",
                },
                "derived_from": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional explicit parent record IDs (merged with session read-set).",
                },
                "source_ref": {
                    "type": "string",
                    "description": "Optional local file path or URI anchor for staleness checks.",
                },
            },
            "required": ["text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_supersede",
        "description": (
            "Replace an outdated memory immutably with updated text while preserving "
            "audit history and causal lineage (stored as unverified on the MCP channel)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "old_id": {"type": "string", "description": "ID of the memory being replaced."},
                "new_text": {"type": "string", "description": "Replacement text."},
                "derived_from": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional explicit parent record IDs.",
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional updated tags.",
                },
            },
            "required": ["old_id", "new_text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_status",
        "description": (
            "Inspect Simpac ledger health: active/quarantined/retracted counts, "
            "open contradictions, lineage count, and stale file-anchored memories."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "scope": {"type": "string", "description": "Optional scope for staleness check."},
            },
            "additionalProperties": False,
        },
    },
]


def isolate_protocol_stdout() -> IO[str]:
    """Duplicate OS fd 1 for pure JSON-RPC writes and redirect fd 1 + sys.stdout to stderr.

    Prevents third-party libraries (C++ ONNX Runtime, tqdm, warnings) from ever
    emitting stray bytes onto the MCP JSON-RPC stdout pipe.
    """
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)


class SimpacMCPServer:
    """Pure-stdlib NDJSON JSON-RPC 2.0 MCP server exposing strictly 4 channel-enforced tools."""

    def __init__(self, db: Simpac, session_id: Optional[str] = None) -> None:
        self.db = db
        self.session = db.session(session_id or f"mcp_{uuid.uuid4().hex[:10]}")

    def handle_message(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process one JSON-RPC 2.0 message. Returns None for notifications."""
        if not isinstance(msg, dict):
            return self._error_response(None, -32600, "Invalid JSON-RPC request.")

        req_id = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") or {}

        # JSON-RPC 2.0 notifications omit 'id' and MUST NOT receive a response
        if "id" not in msg:
            return None

        if method == "initialize":
            client_ver = str(params.get("protocolVersion", SUPPORTED_PROTOCOL_VERSIONS[0]))
            negotiated = (
                client_ver
                if client_ver in SUPPORTED_PROTOCOL_VERSIONS
                else SUPPORTED_PROTOCOL_VERSIONS[0]
            )
            return self._result_response(
                req_id,
                {
                    "protocolVersion": negotiated,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "simpac", "version": "0.2.3"},
                },
            )

        if method == "ping":
            return self._result_response(req_id, {})

        if method == "tools/list":
            return self._result_response(req_id, {"tools": MCP_TOOLS})

        if method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments") or {}
            if not isinstance(arguments, dict):
                return self._tool_error(req_id, "Tool arguments must be a JSON object.")
            return self._dispatch_tool(req_id, str(tool_name or ""), arguments)

        return self._error_response(req_id, -32601, f"Method not found: {method}")

    def _dispatch_tool(
        self, req_id: Any, name: str, args: Dict[str, Any]
    ) -> Dict[str, Any]:
        try:
            if name == "memory_recall":
                query = args.get("query")
                if not isinstance(query, str) or not query.strip():
                    return self._tool_error(req_id, "'query' must be a non-empty string.")
                min_score = float(args.get("min_score", 0.05))
                if not math.isfinite(min_score) or not (0.0 <= min_score <= 1.0):
                    return self._tool_error(req_id, "'min_score' must be a finite number in [0.0, 1.0].")
                excl = args.get("exclude_scopes")
                if excl is not None:
                    if not isinstance(excl, list) or len(excl) > 32 or not all(isinstance(s, str) for s in excl):
                        return self._tool_error(req_id, "'exclude_scopes' must be a list of up to 32 strings.")
                budget = max(64, min(int(args.get("budget_tokens", 1200)), 32_000))
                top_k = max(1, min(int(args.get("top_k", 8)), 100))
                res = self.session.recall(
                    query,
                    scope=args.get("scope"),
                    exclude_scopes=excl,
                    budget_tokens=budget,
                    top_k=top_k,
                    min_score=min_score,
                    include_unverified=bool(args.get("include_unverified", True)),
                )
                return self._tool_ok(req_id, res.to_dict())

            if name == "memory_record":
                text = args.get("text")
                if not isinstance(text, str) or not text.strip():
                    return self._tool_error(req_id, "'text' must be a non-empty string.")
                # Security invariant: MCP tool ALWAYS records via agent/mcp channel (trust='unverified')
                res = self.session.record_agent(
                    text,
                    scope=args.get("scope", "default"),
                    kind=args.get("kind", "fact"),
                    tags=args.get("tags"),
                    derived_from=args.get("derived_from"),
                    source_ref=args.get("source_ref"),
                    source_channel="mcp",
                )
                return self._tool_ok(req_id, res.to_dict())

            if name == "memory_supersede":
                old_id = args.get("old_id")
                new_text = args.get("new_text")
                if not isinstance(old_id, str) or not isinstance(new_text, str):
                    return self._tool_error(req_id, "'old_id' and 'new_text' are required strings.")
                res = self.session.supersede(
                    old_id,
                    new_text,
                    trust="unverified",
                    source_channel="mcp",
                    derived_from=args.get("derived_from"),
                    tags=args.get("tags"),
                )
                return self._tool_ok(req_id, res.to_dict())

            if name == "memory_status":
                st = self.db._cmd_stats(expose_full_path=False)
                stale = self.db.check_stale(scope=args.get("scope"))
                payload = {
                    "schema_version": st["schema_version"],
                    "records": st["records"],
                    "by_status": st["by_status"],
                    "by_trust": st["by_trust"],
                    "lineage_edges": st["lineage_edges"],
                    "conflicts": st["conflicts"],
                    "pending_vectors": st["pending_vectors"],
                    "embedding_backend": st["embedding_backend"],
                    "session_id": self.session.session_id,
                    "session_read_set_size": len(self.session.read_set),
                    "stale_count": len(stale),
                    "stale_items": [s.to_dict() for s in stale[:20]],
                }
                return self._tool_ok(req_id, payload)

            return self._tool_error(req_id, f"Unknown tool '{name}'.")
        except Exception as exc:
            return self._tool_error(req_id, str(exc))

    def serve_streams(self, inp: IO[str], out: IO[str]) -> None:
        """Read NDJSON JSON-RPC messages from `inp` and write responses to `out`."""
        for raw_line in inp:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                resp = self._error_response(None, -32700, "Parse error.")
                out.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out.flush()
                continue

            resp = self.handle_message(msg)
            if resp is not None:
                out.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out.flush()

    @staticmethod
    def _result_response(req_id: Any, result: Any) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _error_response(req_id: Any, code: int, message: str) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    @classmethod
    def _tool_ok(cls, req_id: Any, payload: Any) -> Dict[str, Any]:
        return cls._result_response(
            req_id,
            {
                "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                "isError": False,
            },
        )

    @classmethod
    def _tool_error(cls, req_id: Any, message: str) -> Dict[str, Any]:
        return cls._result_response(
            req_id,
            {
                "content": [{"type": "text", "text": message}],
                "isError": True,
            },
        )


def run_stdio_mcp(db_path: str, config: Optional[SimpacConfig] = None) -> int:
    """Entry point for `simpac mcp <db>` with OS fd-1 pipe isolation."""
    proto_out = isolate_protocol_stdout()
    try:
        with Simpac(db_path, config=config) as db:
            server = SimpacMCPServer(db)
            server.serve_streams(sys.stdin, proto_out)
    finally:
        proto_out.close()
    return 0
