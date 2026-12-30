"""Zero-dependency embedding & similarity layer with optional lazy ONNX (`simpac[semantic]`)."""

from __future__ import annotations

import array
import hashlib
import math
import os
import re
import threading
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

try:
    import numpy as _np  # type: ignore
except ImportError:  # pragma: no cover - verified in zero-dep bare-Python test
    _np = None

Vector = Union[List[float], "array.array[float]", object]

# Allowlist of trusted fastembed ONNX embedding models (override with allow_custom_models=True)
ALLOWED_EMBEDDING_MODELS: Set[str] = {
    "BAAI/bge-small-en-v1.5",
    "BAAI/bge-base-en-v1.5",
    "sentence-transformers/all-MiniLM-L6-v2",
    "intfloat/multilingual-e5-large",
    "Snowflake/snowflake-arctic-embed-xs",
    "Snowflake/snowflake-arctic-embed-s",
}

# Unicode-friendly word & code-identifier tokenizer (preserves non-ASCII letters and _, ., /, -)
_TOKEN_RE = re.compile(r"[^\W_]+(?:[_./-][^\W_]+)*", re.UNICODE)
_MODEL_CACHE: Dict[Tuple[str, str], object] = {}
_MODEL_CACHE_LOCK = threading.Lock()

_FUZZY_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "to", "of", "in", "on", "at",
    "for", "with", "by", "from", "and", "or", "but", "i", "me", "my", "you",
    "your", "we", "our", "they", "it", "can", "could", "get", "do", "does",
    "did", "how", "what", "when", "where", "why", "who", "this", "that",
}

MAX_FUZZY_QUERY_TOKENS = 24
MAX_FUZZY_DOC_TOKENS = 256
MAX_FUZZY_TOKEN_LEN = 64


def has_numpy() -> bool:
    return _np is not None


def _resolve_secure_cache_dir(cache_dir: Optional[str] = None) -> str:
    """Return a user-owned, mode-0700 cache directory (never shared /tmp)."""
    raw = cache_dir or os.environ.get("SIMPAC_CACHE_DIR")
    target = Path(raw).expanduser() if raw else (Path.home() / ".cache" / "simpac" / "fastembed")
    target.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        try:
            st = target.stat()
            if hasattr(os, "getuid") and st.st_uid != os.getuid():
                raise PermissionError(
                    f"Refusing to use cache directory not owned by current user: {target}"
                )
            os.chmod(target, 0o700)
        except OSError:
            pass
    return str(target)


def tokenize(text: str) -> List[str]:
    """Extract lowercase Unicode + code-identifier tokens."""
    if not text:
        return []
    return [m.group(0).lower() for m in _TOKEN_RE.finditer(text)]


def char_trigrams(token: str) -> List[str]:
    """Return padded character trigrams for morphology and typo-tolerant hashing."""
    padded = f"^{token}$"
    if len(padded) < 3:
        return [padded]
    return [padded[i : i + 3] for i in range(len(padded) - 2)]


def fuzzy_token_score(query_tokens: List[str], doc_text: str) -> float:
    """Compute a bounded, normalized [0, 1] fuzzy token overlap score."""
    if not query_tokens or not doc_text:
        return 0.0

    meaningful = [
        t for t in dict.fromkeys(query_tokens)
        if t not in _FUZZY_STOPWORDS and len(t) <= MAX_FUZZY_TOKEN_LEN
    ]
    if not meaningful:
        meaningful = [t for t in dict.fromkeys(query_tokens) if len(t) <= MAX_FUZZY_TOKEN_LEN]
    active_tokens = meaningful[:MAX_FUZZY_QUERY_TOKENS]
    if not active_tokens:
        return 0.0

    doc_tokens = list(dict.fromkeys(tokenize(doc_text)))[:MAX_FUZZY_DOC_TOKENS]
    if not doc_tokens:
        return 0.0
    doc_set = set(doc_tokens)

    total = 0.0
    for qt in active_tokens:
        if qt in doc_set:
            total += 1.0
            continue
        best = 0.0
        for dt in doc_tokens:
            if len(dt) > MAX_FUZZY_TOKEN_LEN or abs(len(qt) - len(dt)) > 3:
                continue
            ratio = SequenceMatcher(None, qt, dt).ratio()
            if ratio > best:
                best = ratio
        if best >= 0.72:
            total += best
    return total / len(active_tokens)


class SemanticEmbedder:
    """Lazy-loading local semantic embedder.

    - When `use_onnx=True` and `simpac[semantic]` (`fastembed` + `numpy`) is installed,
      lazily loads the local ONNX neural model on first `embed()` call (zero import cost!).
    - When `use_onnx=False` or `simpac[semantic]` is not installed, uses a zero-dependency
      pure-stdlib subword/trigram hash embedder (dim=256) so vector dimensions NEVER silently
      collide with 384-dim ONNX models.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        use_onnx: bool = True,
        fallback_dim: int = 256,
        cache_dir: Optional[str] = None,
        allow_custom_models: bool = False,
    ) -> None:
        if use_onnx and not allow_custom_models and model_name not in ALLOWED_EMBEDDING_MODELS:
            raise ValueError(
                f"Embedding model '{model_name}' is not in the trusted allowlist. "
                "Set allow_custom_models=True to override explicitly."
            )
        self.model_name = model_name
        self.use_onnx = use_onnx
        self.fallback_dim = fallback_dim
        self.cache_dir = cache_dir
        self._onnx_model = None
        self._onnx_attempted = False
        self._backend = "stdlib_trigram"
        self._dim = fallback_dim
        self._init_lock = threading.Lock()

        # Detect whether fastembed is installed without loading weights yet (fast startup)
        if self.use_onnx:
            try:
                import importlib.util

                if importlib.util.find_spec("fastembed") is not None and _np is not None:
                    self._backend = f"onnx:{self.model_name}"
                    self._dim = 384 if "small" in self.model_name or "MiniLM" in self.model_name else 768
            except Exception:
                pass

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def is_onnx(self) -> bool:
        return self._backend.startswith("onnx:")

    def _ensure_onnx_loaded(self) -> None:
        if self._onnx_attempted or not self.use_onnx or _np is None:
            return
        with self._init_lock:
            if self._onnx_attempted:
                return
            self._onnx_attempted = True
            try:
                secure_cache = _resolve_secure_cache_dir(self.cache_dir)
                cache_key = (self.model_name, secure_cache)
                with _MODEL_CACHE_LOCK:
                    if cache_key in _MODEL_CACHE:
                        self._onnx_model = _MODEL_CACHE[cache_key]
                        self._backend = f"onnx:{self.model_name}"
                        return
                    from fastembed import TextEmbedding

                    model = TextEmbedding(model_name=self.model_name, cache_dir=secure_cache)
                    _MODEL_CACHE[cache_key] = model
                    self._onnx_model = model
                    self._backend = f"onnx:{self.model_name}"
            except Exception:
                self._onnx_model = None
                self._backend = "stdlib_trigram"
                self._dim = self.fallback_dim

    def embed(self, text: str) -> List[float]:
        """Embed a single string into a unit-normalized float32 vector."""
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: Iterable[str]) -> List[List[float]]:
        """Embed multiple strings into unit-normalized vectors."""
        text_list = [t if t is not None else "" for t in texts]
        if not text_list:
            return []

        if self.use_onnx:
            self._ensure_onnx_loaded()

        if self._onnx_model is not None and _np is not None:
            raw_vecs = list(self._onnx_model.embed(text_list))
            out: List[List[float]] = []
            for v in raw_vecs:
                arr = _np.asarray(v, dtype=_np.float32)
                norm = float(_np.linalg.norm(arr))
                if norm > 0:
                    arr = arr / norm
                self._dim = int(arr.shape[0])
                out.append(arr)
            return out

        return [self._fallback_embed(t) for t in text_list]

    def _fallback_embed(self, text: str) -> List[float]:
        """Zero-dependency pure-stdlib word + subword trigram hash vector (dim=256)."""
        dim = self.fallback_dim
        vec = [0.0] * dim
        tokens = tokenize(text)[:512]
        if not tokens:
            return vec

        for tok in tokens:
            # Whole-token feature
            self._add_feature(vec, dim, f"w:{tok}", 1.8)
            # Sub-parts for code identifiers (e.g., auth_token -> auth, token)
            if any(sep in tok for sep in ("_", ".", "/", "-")):
                for part in re.split(r"[_./-]+", tok):
                    if len(part) >= 2:
                        self._add_feature(vec, dim, f"p:{part}", 1.2)
            # Character trigrams for morphology / typo resilience
            for tri in char_trigrams(tok):
                self._add_feature(vec, dim, f"t:{tri}", 0.45)

        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0.0:
            inv = 1.0 / norm
            vec = [x * inv for x in vec]
        return vec

    @staticmethod
    def _add_feature(vec: List[float], dim: int, feat: str, weight: float) -> None:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        idx = val % dim
        sign = 1.0 if ((val >> 16) & 1) == 0 else -1.0
        vec[idx] += sign * weight


def vector_dim(vec: Any) -> int:
    if _np is not None and isinstance(vec, _np.ndarray):
        return int(vec.shape[0])
    return len(vec)


def dot_product(a: Any, b: Any) -> float:
    if _np is not None and isinstance(a, _np.ndarray) and isinstance(b, _np.ndarray):
        return float(_np.dot(a, b))
    return float(sum(x * y for x, y in zip(a, b)))


def cosine_similarities(query_vec: Any, matrix: Any) -> List[float]:
    """Compute cosine similarities using NumPy when installed or pure stdlib fallback."""
    if _np is not None and isinstance(matrix, _np.ndarray):
        if matrix.size == 0:
            return []
        q = _np.asarray(query_vec, dtype=_np.float32)
        sims = matrix @ q
        return [float(x) for x in sims]

    if not matrix:
        return []
    q_list = list(query_vec)
    return [float(sum(x * y for x, y in zip(row, q_list))) for row in matrix]


def pack_vector(vec: Any) -> bytes:
    """Serialize float32 vector to compact binary blob (works with or without NumPy)."""
    if _np is not None and isinstance(vec, _np.ndarray):
        return _np.asarray(vec, dtype=_np.float32).tobytes()
    arr = array.array("f", (float(x) for x in vec))
    return arr.tobytes()


def unpack_vector(blob: bytes) -> Any:
    """Deserialize binary blob back to float32 array (NumPy if installed, stdlib array otherwise)."""
    if _np is not None:
        return _np.frombuffer(blob, dtype=_np.float32).copy()
    arr = array.array("f")
    arr.frombytes(blob)
    return arr
