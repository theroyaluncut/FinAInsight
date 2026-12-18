"""Embeds document chunks and writes them to ChromaDB. Idempotent: re-running updates in place.

Each chunk is embedded together with its context line (company, call, section, who asked what) so an answer chunk
"knows" the question that produced it. That context is used for retrieval only; the chunk text shown to users is unchanged.
"""
from __future__ import annotations

import logging
from collections.abc import Callable

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Chunk, Document
from app.db.session import SessionLocal
from app.embeddings import router
from app.embeddings.base import Embedder, EmbeddingError
from app.ingest.normalize import split_sentences
from app.vector import store

log = logging.getLogger("finainsight.indexer")


def _context(doc: Document, chunk: Chunk) -> str:
    a = chunk.attrs or {}
    ctx = a.get("context")
    if not ctx:
        ctx = " | ".join(x for x in [doc.company or doc.title, doc.title if doc.company else None, chunk.section] if x)
    when = doc.published_date.isoformat() if doc.published_date else ""
    return f"{ctx} | {when}".strip(" |")


def _windows(text: str, limit: int) -> list[str]:
    """Sentence-aligned child passages of at most ~`limit` characters, overlapping by one sentence."""
    sents = split_sentences(text) or [text]
    out: list[list[str]] = []
    cur: list[str] = []
    size = 0
    for s in sents:
        if cur and size + len(s) + 1 > limit:
            out.append(cur)
            cur = cur[-1:] if len(cur[-1]) < limit // 3 else []
            size = sum(len(x) + 1 for x in cur)
        cur.append(s)
        size += len(s) + 1
    if cur and (not out or len(cur) > 1 or cur[0] not in out[-1]):
        out.append(cur)
    return [" ".join(w)[: limit * 2] for w in out]


def embedding_units(doc: Document, chunk: Chunk, embedder: Embedder) -> list[str]:
    """Texts to embed for one chunk: the whole chunk, or child passages when the embedder's window is small. Each carries the context line."""
    ctx = _context(doc, chunk)
    limit = embedder.max_chars
    if limit is None or len(chunk.text) <= limit:
        return [f"{ctx}\n{chunk.text}"]
    return [f"{ctx}\n{w}" for w in _windows(chunk.text, limit)]


def embedding_text(doc: Document, chunk: Chunk) -> str:
    """Whole-chunk embedding text (kept for callers that do not need child passages)."""
    return f"{_context(doc, chunk)}\n{chunk.text}"


def index_document(doc_id: int, db: Session | None = None) -> int:
    """Embed and store one document's chunks. Returns the number of chunks indexed (0 when embedding failed)."""
    own = db is None
    db = db or SessionLocal()
    try:
        doc = db.get(Document, doc_id)
        if doc is None:
            return 0
        chunks = db.scalars(select(Chunk).where(Chunk.document_id == doc_id).order_by(Chunk.idx)).all()
        if not chunks:
            return 0
        embedder = router.embedder_for(doc.classification)
        owners, subs, texts = [], [], []
        for c in chunks:
            for j, unit in enumerate(embedding_units(doc, c, embedder)):
                owners.append(c)
                subs.append(j)
                texts.append(unit)
        try:
            vectors = embedder.embed_documents(texts)
        except EmbeddingError as exc:
            log.warning("indexing document %s skipped (%s); keyword search still covers it", doc_id, exc)
            return 0
        # a document lives in exactly one collection: drop it from others (e.g. after its classification changed)
        for other in router.all_embedders():
            if other.key != embedder.key:
                store.delete_chunks(other, [c.id for c in chunks])
        # drop previous child passages first: a re-chunked or re-embedded chunk may now have fewer of them
        store.delete_chunks(embedder, [c.id for c in chunks])
        store.upsert(embedder, [c.id for c in owners], vectors, [store.chunk_metadata(doc, c) for c in owners], subs)
        return len(chunks)
    finally:
        if own:
            db.close()


def index_document_safe(doc_id: int) -> None:
    """Background-task wrapper: never raises."""
    try:
        index_document(doc_id)
    except Exception:  # noqa: BLE001
        log.exception("background indexing failed for document %s", doc_id)


def remove_document_safe(doc_id: int) -> None:
    try:
        store.delete_document(doc_id)
    except Exception:  # noqa: BLE001
        log.exception("vector cleanup failed for document %s", doc_id)


def reindex_all(*, rebuild: bool = False, only_missing: bool = False, progress: Callable[[int, int], None] | None = None) -> dict:
    """(Re)build the vector index for every document. `rebuild` drops all collections first."""
    if rebuild:
        store.drop_all()
    with SessionLocal() as db:
        ids = list(db.scalars(select(Document.id).order_by(Document.id)))
        present: dict[str, set[int]] = {e.key: store.stored_ids(e) for e in router.all_embedders()} if only_missing else {}
        done = skipped = failed = 0
        for n, doc_id in enumerate(ids, 1):
            if only_missing:
                doc = db.get(Document, doc_id)
                emb = router.embedder_for(doc.classification)
                chunk_ids = set(db.scalars(select(Chunk.id).where(Chunk.document_id == doc_id)))
                if chunk_ids and chunk_ids <= present.get(emb.key, set()):
                    skipped += 1
                    continue
            if index_document(doc_id, db):
                done += 1
            else:
                failed += 1
            if progress:
                progress(n, len(ids))
    return {"documents": len(ids), "indexed": done, "skipped": skipped, "failed": failed}


def status(db: Session) -> dict:
    total_chunks = db.scalar(select(func.count()).select_from(Chunk)) or 0
    return {
        "embedders": [e.describe() for e in router.all_embedders()],
        "collections": store.collections_info(),
        "chunks_in_database": total_chunks,
    }
