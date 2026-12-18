"""ChromaDB persistent vector store.

* One collection per embedding space (`fi_<embedder.key>`), cosine distance. Vectors from different embedders are never mixed.
* Embeddings are computed by us (policy-aware, see app.embeddings.router) and passed in; Chroma never calls an embedding service.
* Chunk text is NOT stored in Chroma - SQLite stays the single source of truth for document content. Chroma holds vectors, ids
  and filterable metadata (doc id, sector, ticker, date, section, speaker, classification).
* Telemetry is disabled.
"""
from __future__ import annotations

import logging
import threading
from datetime import date

import numpy as np

from app.config import get_settings
from app.embeddings.base import Embedder

log = logging.getLogger("finainsight.vector")
PREFIX = "fi_"
_lock = threading.RLock()
_client = None


def get_client():
    global _client
    with _lock:
        if _client is None:
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            path = get_settings().chroma_path
            _client = chromadb.PersistentClient(path=path, settings=ChromaSettings(anonymized_telemetry=False, allow_reset=False))
        return _client


def reset_client() -> None:
    """Drop the cached client (tests point CHROMA_PATH at a temp folder)."""
    global _client
    with _lock:
        _client = None


def collection_name(embedder: Embedder) -> str:
    return f"{PREFIX}{embedder.key}"


def _collection(embedder: Embedder, create: bool = True):
    client = get_client()
    name = collection_name(embedder)
    if create:
        return client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine", "embedder": embedder.key})
    try:
        return client.get_collection(name)
    except Exception:  # noqa: BLE001 - chroma raises different types per version when missing
        return None


def ordinal(d: date | None) -> int:
    return d.toordinal() if d else 0


def chunk_metadata(doc, chunk) -> dict:
    a = chunk.attrs or {}
    return {
        "doc_id": int(doc.id), "chunk_idx": int(chunk.idx),
        "sector": doc.sector or "", "ticker": doc.ticker or "", "company": doc.company or "", "doc_type": doc.doc_type,
        "classification": doc.classification, "published_ord": ordinal(doc.published_date),
        "section": chunk.section or "", "speaker": str(a.get("speaker") or ""), "analyst": str(a.get("analyst") or ""),
        "page_start": int(a.get("page_start") or 0),
    }


def upsert(embedder: Embedder, chunk_ids: list[int], vectors: np.ndarray, metadatas: list[dict], sub_idx: list[int] | None = None) -> None:
    """Store one vector per (chunk, child passage). Vector id = '<chunk_id>:<n>'; `chunk_id` is also kept as filterable metadata."""
    if not chunk_ids:
        return
    sub_idx = sub_idx or [0] * len(chunk_ids)
    with _lock:
        col = _collection(embedder)
        for i in range(0, len(chunk_ids), 500):
            sl = slice(i, i + 500)
            col.upsert(
                ids=[f"{c}:{j}" for c, j in zip(chunk_ids[sl], sub_idx[sl])],
                embeddings=vectors[sl].tolist(),
                metadatas=[{**m, "chunk_id": int(c)} for m, c in zip(metadatas[sl], chunk_ids[sl])],
            )


def build_where(*, sectors: list[str] | None, date_from: date | None, date_to: date | None, doc_ids: list[int] | None) -> dict | None:
    conds: list[dict] = []
    if sectors is not None:
        conds.append({"sector": {"$in": list(sectors)}})
    if doc_ids:
        conds.append({"doc_id": {"$in": [int(d) for d in doc_ids]}})
    if date_from:
        conds.append({"published_ord": {"$gte": date_from.toordinal()}})
    if date_to:
        conds.append({"published_ord": {"$lte": date_to.toordinal()}})
    if not conds:
        return None
    return conds[0] if len(conds) == 1 else {"$and": conds}


def _chunk_of(vector_id: str) -> int:
    return int(vector_id.split(":", 1)[0])


def query(embedder: Embedder, vector: np.ndarray, n: int, where: dict | None) -> list[tuple[int, float]]:
    """Nearest chunks as (chunk_id, cosine similarity), best first. A chunk scores as its best child passage."""
    with _lock:
        col = _collection(embedder, create=False)
        if col is None or col.count() == 0:
            return []
        res = col.query(query_embeddings=[vector.tolist()], n_results=min(n * 4, col.count()), where=where, include=["distances"])
    best: dict[int, float] = {}
    for vid, dist in zip(res["ids"][0], res["distances"][0]):
        cid, sim = _chunk_of(vid), 1.0 - float(dist)
        if sim > best.get(cid, -2.0):
            best[cid] = sim
    return sorted(best.items(), key=lambda kv: -kv[1])[:n]


def delete_document(doc_id: int) -> None:
    with _lock:
        for name in _collection_names():
            try:
                get_client().get_collection(name).delete(where={"doc_id": int(doc_id)})
            except Exception as exc:  # noqa: BLE001
                log.warning("vector delete failed for %s doc %s: %s", name, doc_id, type(exc).__name__)


def delete_chunks(embedder: Embedder, chunk_ids: list[int]) -> None:
    if not chunk_ids:
        return
    with _lock:
        col = _collection(embedder, create=False)
        if col is not None:
            col.delete(where={"chunk_id": {"$in": [int(i) for i in chunk_ids]}})


def _collection_names() -> list[str]:
    names = []
    for c in get_client().list_collections():
        n = getattr(c, "name", c)
        if str(n).startswith(PREFIX):
            names.append(str(n))
    return names


def stored_ids(embedder: Embedder) -> set[int]:
    with _lock:
        col = _collection(embedder, create=False)
        if col is None or col.count() == 0:
            return set()
        return {_chunk_of(i) for i in col.get(include=[])["ids"]}


def count(embedder: Embedder) -> int:
    with _lock:
        col = _collection(embedder, create=False)
        return col.count() if col is not None else 0


def collections_info() -> list[dict]:
    with _lock:
        out = []
        for name in _collection_names():
            col = get_client().get_collection(name)
            out.append({"collection": name, "chunks": col.count()})
        return out


def drop_all() -> None:
    with _lock:
        for name in _collection_names():
            get_client().delete_collection(name)
