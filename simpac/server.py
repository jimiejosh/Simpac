"""Hardened local FastAPI HTTP server for Simpac."""

from __future__ import annotations

import hmac
import logging
import os
import secrets
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Sequence, Union

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .config import ReplyMode, SimpacConfig
from .engine import Simpac, validate_collection_name, validate_record_id, validate_scope_name

logger = logging.getLogger("simpac.server")
_bearer_scheme = HTTPBearer(auto_error=False)


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class InsertRequest(_StrictModel):
    collection: str = Field(default="records", min_length=1, max_length=64)
    doc: Union[Dict[str, Any], str]
    text: Optional[str] = Field(default=None, max_length=65_536)
    tags: List[str] = Field(default_factory=list, max_length=32)
    importance: float = Field(default=1.0, ge=0.0, le=100.0, allow_inf_nan=False)
    pinned: bool = False
    record_id: Optional[str] = Field(default=None, min_length=1, max_length=64)

    @field_validator("collection")
    @classmethod
    def _val_col(cls, v: str) -> str:
        return validate_collection_name(v)

    @field_validator("record_id")
    @classmethod
    def _val_id(cls, v: Optional[str]) -> Optional[str]:
        return validate_record_id(v) if v is not None else None

    @field_validator("tags")
    @classmethod
    def _val_tags(cls, v: List[str]) -> List[str]:
        for tag in v:
            if len(tag) > 64:
                raise ValueError("Each tag must be at most 64 characters.")
        return v


class RememberRequest(_StrictModel):
    text: str = Field(..., min_length=1, max_length=65_536)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    tags: List[str] = Field(default_factory=list, max_length=32)
    importance: float = Field(default=1.0, ge=0.0, le=100.0, allow_inf_nan=False)
    pinned: bool = False
    collection: str = Field(default="memories", min_length=1, max_length=64)

    @field_validator("collection")
    @classmethod
    def _val_col(cls, v: str) -> str:
        return validate_collection_name(v)

    @field_validator("tags")
    @classmethod
    def _val_tags(cls, v: List[str]) -> List[str]:
        for tag in v:
            if len(tag) > 64:
                raise ValueError("Each tag must be at most 64 characters.")
        return v


class FindRequest(_StrictModel):
    collection: str = Field(..., min_length=1, max_length=64)
    filter: Optional[Dict[str, Any]] = None
    limit: int = Field(default=50, ge=1, le=200)

    @field_validator("collection")
    @classmethod
    def _val_col(cls, v: str) -> str:
        return validate_collection_name(v)


class SqlRequest(_StrictModel):
    query: str = Field(..., min_length=1, max_length=16_384)
    params: List[Any] = Field(default_factory=list, max_length=100)


class SearchRequest(_StrictModel):
    query: str = Field(..., min_length=1, max_length=2000)
    collection: Optional[str] = Field(default=None, min_length=1, max_length=64)
    top_k: int = Field(default=5, ge=1, le=100)
    semantics: Optional[bool] = None
    fuzzy_recall: Optional[bool] = None
    memory_decay: Optional[bool] = None
    auto_graph: Optional[bool] = None

    @field_validator("collection")
    @classmethod
    def _val_col(cls, v: Optional[str]) -> Optional[str]:
        return validate_collection_name(v) if v is not None else None


class AskRequest(_StrictModel):
    prompt: str = Field(..., min_length=1, max_length=2000)
    collection: Optional[str] = Field(default=None, min_length=1, max_length=64)
    top_k: int = Field(default=5, ge=1, le=100)
    mode: Optional[ReplyMode] = None
    verified_only: bool = False
    semantics: Optional[bool] = None
    fuzzy_recall: Optional[bool] = None
    memory_decay: Optional[bool] = None
    auto_graph: Optional[bool] = None

    @field_validator("collection")
    @classmethod
    def _val_col(cls, v: Optional[str]) -> Optional[str]:
        return validate_collection_name(v) if v is not None else None


class CommandRequest(_StrictModel):
    command: str = Field(..., min_length=1, max_length=64)
    args: Dict[str, Any] = Field(default_factory=dict)


class ModeUpdateRequest(_StrictModel):
    semantics: Optional[bool] = None
    fuzzy_recall: Optional[bool] = None
    memory_decay: Optional[bool] = None
    auto_graph: Optional[bool] = None
    reply_mode: Optional[ReplyMode] = None
    decay_half_life_hours: Optional[float] = Field(
        default=None, gt=0.0, le=87_600.0, allow_inf_nan=False
    )


class _TokenBucketLimiter:
    """Thread-safe in-memory token bucket rate limiter per client IP."""

    def __init__(self, rate_per_minute: int = 120) -> None:
        self.capacity = max(1, int(rate_per_minute))
        self.refill_per_sec = self.capacity / 60.0
        self._buckets: Dict[str, List[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            if len(self._buckets) > 4096:
                self._buckets.clear()
            bucket = self._buckets.get(key)
            if bucket is None:
                self._buckets[key] = [float(self.capacity - 1), now]
                return True
            tokens, last = bucket
            tokens = min(float(self.capacity), tokens + (now - last) * self.refill_per_sec)
            if tokens < 1.0:
                bucket[0] = tokens
                bucket[1] = now
                return False
            bucket[0] = tokens - 1.0
            bucket[1] = now
            return True


def create_app(
    db_path: str = "simpac.simpac",
    config: Optional[SimpacConfig] = None,
    *,
    api_key: Optional[str] = None,
    enable_raw_sql: bool = False,
    sql_read_only: bool = True,
    enable_docs: bool = False,
    allowed_hosts: Optional[Sequence[str]] = None,
    cors_origins: Optional[Sequence[str]] = None,
    max_request_bytes: int = 1_048_576,
    rate_limit_per_minute: int = 120,
) -> FastAPI:
    """Create a hardened FastAPI application bound to a `.simpac` file.

    Security defaults:
    - Mandatory Bearer API key authentication (via `api_key`, `SIMPAC_API_KEY`, or auto-generated).
    - `TrustedHostMiddleware` restricting Host headers to loopback (anti-DNS-rebinding).
    - Raw `/sql` disabled by default (`enable_raw_sql=False`); sandboxed read-only if enabled.
    - `/command` restricted strictly to `http_safe=True` commands.
    - OpenAPI `/docs` disabled by default (`enable_docs=False`).
    - Security headers, 1 MB request body limit, and per-IP token-bucket rate limiting enabled.
    """
    resolved_key = api_key or os.environ.get("SIMPAC_API_KEY") or secrets.token_urlsafe(32)
    db = Simpac(db_path, config=config)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            db.close()

    app = FastAPI(
        title="Simpac Database API",
        description="Hardened single-file AI-native database & causal memory ledger API.",
        version="0.2.4",
        docs_url="/docs" if enable_docs else None,
        redoc_url="/redoc" if enable_docs else None,
        openapi_url="/openapi.json" if enable_docs else None,
        lifespan=lifespan,
    )
    app.state.db = db
    app.state.api_key = resolved_key

    # Anti-DNS-rebinding Host allowlist
    hosts = list(allowed_hosts) if allowed_hosts is not None else [
        "127.0.0.1",
        "localhost",
        "[::1]",
        "testserver",
    ]
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)

    # Explicit deny-by-default CORS (never allow wildcard '*')
    if cors_origins:
        safe_origins = [o for o in cors_origins if o != "*"]
        if safe_origins:
            app.add_middleware(
                CORSMiddleware,
                allow_origins=safe_origins,
                allow_credentials=False,
                allow_methods=["GET", "POST"],
                allow_headers=["Authorization", "Content-Type"],
            )

    limiter = _TokenBucketLimiter(rate_per_minute=rate_limit_per_minute)

    @app.middleware("http")
    async def security_middleware(request: Request, call_next):
        # 1. Request size check (header + streaming body guard)
        cl = request.headers.get("content-length")
        if cl is not None:
            try:
                if int(cl) > max_request_bytes:
                    return JSONResponse(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        content={"detail": "Request payload too large."},
                    )
            except ValueError:
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={"detail": "Invalid Content-Length header."},
                )

        if request.method in ("POST", "PUT", "PATCH"):
            body = await request.body()
            if len(body) > max_request_bytes:
                return JSONResponse(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    content={"detail": "Request payload too large."},
                )

        # 2. Per-client rate limiting (skip /health liveness)
        if request.url.path != "/health":
            client_ip = request.client.host if request.client else "unknown"
            if not limiter.allow(client_ip):
                return JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content={"detail": "Rate limit exceeded."},
                )

        response = await call_next(request)

        # 3. Defense-in-depth HTTP security headers
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        if not enable_docs:
            response.headers["Content-Security-Policy"] = "default-src 'none'; frame-ancestors 'none'"
        return response

    def verify_api_key(
        creds: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
    ) -> None:
        if creds is None or not hmac.compare_digest(creds.credentials, resolved_key):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required.",
                headers={"WWW-Authenticate": "Bearer"},
            )

    @app.get("/health")
    def health() -> Dict[str, str]:
        return {"status": "ok"}

    @app.get("/stats", dependencies=[Depends(verify_api_key)])
    def stats() -> Dict[str, Any]:
        return db._cmd_stats(expose_full_path=False)

    @app.post("/config", dependencies=[Depends(verify_api_key)])
    def update_config(req: ModeUpdateRequest) -> Dict[str, Any]:
        updates = {k: v for k, v in req.model_dump().items() if v is not None}
        return db.run("set_mode", **updates)

    @app.post("/insert", dependencies=[Depends(verify_api_key)])
    def insert(req: InsertRequest) -> Dict[str, Any]:
        try:
            rid = db.insert(
                collection=req.collection,
                doc=req.doc,
                text=req.text,
                tags=req.tags,
                importance=req.importance,
                pinned=req.pinned,
                record_id=req.record_id,
                allow_overwrite=False,
            )
            return {"id": rid, "collection": req.collection}
        except FileExistsError:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="A record with that record_id already exists.",
            )
        except (ValueError, TypeError):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid insert payload.",
            )

    @app.post("/remember", dependencies=[Depends(verify_api_key)])
    def remember(req: RememberRequest) -> Dict[str, Any]:
        try:
            rid = db.remember(
                text=req.text,
                metadata=req.metadata,
                tags=req.tags,
                importance=req.importance,
                pinned=req.pinned,
                collection=req.collection,
            )
            return {"id": rid, "collection": req.collection}
        except (ValueError, TypeError):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid remember payload.",
            )

    @app.post("/find", dependencies=[Depends(verify_api_key)])
    def find(req: FindRequest) -> Dict[str, Any]:
        try:
            records = db.find(collection=req.collection, filter=req.filter, limit=req.limit)
            return {"count": len(records), "records": records}
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid filter query.",
            )

    @app.post("/sql", dependencies=[Depends(verify_api_key)])
    def sql(req: SqlRequest) -> Dict[str, Any]:
        if not enable_raw_sql:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Raw SQL over HTTP is disabled by default.",
            )
        try:
            rows = db.sql(req.query, req.params, read_only=sql_read_only, sandbox=True)
            return {"count": len(rows), "rows": rows}
        except Exception:
            logger.warning("Rejected SQL query over HTTP", exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="SQL query rejected or failed.",
            )

    @app.post("/search", dependencies=[Depends(verify_api_key)])
    def search(req: SearchRequest) -> Dict[str, Any]:
        hits = db.search(
            query=req.query,
            collection=req.collection,
            top_k=req.top_k,
            semantics=req.semantics,
            fuzzy_recall=req.fuzzy_recall,
            memory_decay=req.memory_decay,
            auto_graph=req.auto_graph,
        )
        return {"count": len(hits), "hits": [h.to_dict() for h in hits]}

    @app.post("/ask", dependencies=[Depends(verify_api_key)])
    def ask(req: AskRequest) -> Dict[str, Any]:
        resp = db.ask(
            prompt=req.prompt,
            collection=req.collection,
            top_k=req.top_k,
            mode=req.mode,
            verified_only=req.verified_only,
            semantics=req.semantics,
            fuzzy_recall=req.fuzzy_recall,
            memory_decay=req.memory_decay,
            auto_graph=req.auto_graph,
        )
        return resp.to_dict()

    @app.post("/command", dependencies=[Depends(verify_api_key)])
    def command(req: CommandRequest) -> Dict[str, Any]:
        try:
            if req.command.lower() == "stats":
                return {"command": "stats", "result": db._cmd_stats(expose_full_path=False)}
            result = db.run_http_command(req.command, **req.args)
            return {"command": req.command, "result": result}
        except PermissionError:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Command is not permitted over HTTP.",
            )
        except Exception:
            logger.warning("Rejected command '%s' over HTTP", req.command, exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid command or arguments.",
            )

    return app
