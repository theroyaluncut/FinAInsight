"""Chooses an embedder per document classification (the privacy policy for embeddings).

* `confidential` documents are embedded locally unless ALLOW_EXTERNAL_CONFIDENTIAL=true.
* `public` / `synthetic` documents use the external OpenAI-compatible model when a key is configured.
Vectors from different embedders live in separate Chroma collections (named by `Embedder.key`) and are searched side by side.
"""
from __future__ import annotations

import logging
import threading
import time

from app.config import get_settings
from app.embeddings.base import Embedder, EmbeddingUnavailable
from app.embeddings.local import HashEmbedder, MiniLMEmbedder
from app.embeddings.openai_compat import OpenAICompatEmbedder

log = logging.getLogger("finainsight.embeddings")

_lock = threading.Lock()
_external: Embedder | None = None
_local: Embedder | None = None
_local_failed_at = 0.0
_RETRY_LOCAL_AFTER = 300.0


def reset() -> None:
    global _external, _local, _local_failed_at
    with _lock:
        _external = _local = None
        _local_failed_at = 0.0


def external_embedder() -> Embedder | None:
    global _external
    s = get_settings()
    if s.embedding_provider not in ("auto", "openai") or not s.openai_api_key:
        return None
    with _lock:
        if _external is None:
            _external = OpenAICompatEmbedder(
                s.openai_api_key, s.embedding_model, s.embedding_base_url, s.embedding_dimensions, s.embedding_timeout_seconds
            )
        return _external


def local_embedder() -> Embedder:
    """The on-machine embedder: MiniLM when its files exist, otherwise the (flagged) hashing stand-in."""
    global _local, _local_failed_at
    s = get_settings()
    with _lock:
        if _local is not None and not (_local.degraded and time.monotonic() - _local_failed_at > _RETRY_LOCAL_AFTER):
            return _local
        if s.embedding_provider == "hash":
            _local = HashEmbedder()
            return _local
        candidate = MiniLMEmbedder(s.local_embedding_dir or None)
        try:
            candidate._load()
            _local = candidate
        except EmbeddingUnavailable as exc:
            log.warning("Local embedding model unavailable (%s); using the non-semantic hashing stand-in", exc)
            _local = HashEmbedder(degraded=True)
            _local_failed_at = time.monotonic()
        return _local


def embedder_for(classification: str | None) -> Embedder:
    ext = external_embedder()
    if ext is not None and (classification != "confidential" or get_settings().allow_external_confidential):
        return ext
    return local_embedder()


def all_embedders() -> list[Embedder]:
    out = [local_embedder()]
    ext = external_embedder()
    if ext is not None:
        out.append(ext)
    return out
