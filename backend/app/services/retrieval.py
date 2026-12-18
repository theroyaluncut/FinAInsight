"""Hybrid retrieval over document chunks: BM25 keyword ranking + dense-vector ranking (ChromaDB), fused with reciprocal-rank fusion.

* Keyword side: an in-memory BM25 index over the SQLite chunks (rebuilt lazily after ingestion/deletion). Great for exact figures,
  names and jargon ("INR 330 crores", "ECLGS 5.0", "Kaizad").
* Semantic side: cosine nearest neighbours from ChromaDB (see app.vector). Great for paraphrase ("artificial intelligence" ~ "GenAI",
  "who replaces the director" ~ "appointment of the whole-time director").
* Fusion: RRF (k=60) of the two rankings, after the sector/date/document filters, the company-mention boost and a mild recency boost.
* Safety: filters are applied in the vector query AND re-checked against the database index, so access control never depends on Chroma.
* Degrades gracefully: with no vectors (or an embedding failure) it is plain BM25, exactly as before.
"""
from __future__ import annotations

import logging
import math
import re
import threading
from collections import Counter
from dataclasses import dataclass
from datetime import date

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import Chunk, Document
from app.db.session import SessionLocal
from app.ingest.entities import extract_entities

log = logging.getLogger("finainsight.retrieval")

_STOP = set(
    """a an the and or of to in on for with by at from as is are was were be been being it its this that these those what which who whom
    how when where why did do does done have has had will would should could can may might about into over under than then so such
    their there they them we our us you your i me my he she his her not no yes tell show give say said says please company companies
    quarter""".split()
)
_TOK = re.compile(r"[a-z0-9$%.]+")


def stem(t: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(t) > len(suf) + 3 and t.endswith(suf):
            return t[: -len(suf)]
    return t


def tokenize(text: str) -> list[str]:
    return [stem(t.strip(".")) for t in _TOK.findall(text.lower()) if t.strip(".")]


def query_terms(q: str) -> list[str]:
    return [t for t in tokenize(q) if t not in _STOP and len(t) > 1]


@dataclass
class Hit:
    chunk_id: int
    doc_id: int
    title: str
    company: str | None
    ticker: str | None
    sector: str | None
    published: date | None
    section: str | None
    text: str
    score: float
    coverage: float
    attrs: dict | None = None
    similarity: float | None = None  # best cosine similarity among the semantic candidate lists
    sim_threshold: float | None = None  # relevance floor of the embedder that produced `similarity`
    keyword_rank: int | None = None
    semantic_rank: int | None = None
    matched_terms: int = 0  # topic words of the question found in this passage
    topic_terms: int = 0

    @property
    def speaker(self) -> str | None:
        return (self.attrs or {}).get("speaker")

    @property
    def page(self) -> int | None:
        return (self.attrs or {}).get("page_start")

class BM25:
    """Okapi BM25 with a non-negative (Lucene-style) IDF and an inverted index, so tiny corpora still rank sensibly."""

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b, self.n = k1, b, len(corpus)
        self.dl = np.array([len(d) for d in corpus], dtype=float)
        self.avgdl = float(self.dl.mean()) if self.n else 1.0
        post: dict[str, list[tuple[int, int]]] = {}
        for i, doc in enumerate(corpus):
            for term, tf in Counter(doc).items():
                post.setdefault(term, []).append((i, tf))
        self.idx = {t: (np.array([p[0] for p in v]), np.array([p[1] for p in v], dtype=float)) for t, v in post.items()}
        self.idf = {t: math.log(1 + (self.n - len(v) + 0.5) / (len(v) + 0.5)) for t, v in post.items()}

    def get_scores(self, terms: list[str]) -> np.ndarray:
        scores = np.zeros(self.n)
        for t in set(terms):
            if t not in self.idx:
                continue
            docs, tf = self.idx[t]
            norm = tf + self.k1 * (1 - self.b + self.b * self.dl[docs] / self.avgdl)
            scores[docs] += self.idf[t] * tf * (self.k1 + 1) / norm
        return scores


class _Index:
    def __init__(self) -> None:
        self.meta: list[dict] = []
        self.token_sets: list[set[str]] = []
        self.bm25: BM25 | None = None
        self.sectors: np.ndarray = np.array([])
        self.dates: np.ndarray = np.array([])
        self.doc_ids: np.ndarray = np.array([])
        self.tickers: np.ndarray = np.array([])
        self.pos: dict[int, int] = {}

    def build(self, db: Session) -> None:
        rows = db.execute(
            select(Chunk.id, Chunk.document_id, Chunk.section, Chunk.text, Chunk.attrs, Document.title, Document.company, Document.ticker,
                   Document.sector, Document.published_date)
            .join(Document, Document.id == Chunk.document_id)
        ).all()
        corpus, self.meta, self.token_sets = [], [], []
        for r in rows:
            a = r.attrs or {}
            head = f"{r.title} {r.company or ''} {r.ticker or ''} {r.section or ''} {a.get('context', '')} {' '.join(a.get('speakers', []))}"
            toks = tokenize(f"{head} {r.text}")
            corpus.append(toks)
            self.token_sets.append(set(toks))
            self.meta.append(
                dict(chunk_id=r.id, doc_id=r.document_id, section=r.section, text=r.text, title=r.title, company=r.company,
                     ticker=r.ticker, sector=r.sector, published=r.published_date, attrs=r.attrs)
            )
        self.bm25 = BM25(corpus) if corpus else None
        self.sectors = np.array([m["sector"] or "" for m in self.meta], dtype=object)
        self.dates = np.array([m["published"].toordinal() if m["published"] else 0 for m in self.meta])
        self.doc_ids = np.array([m["doc_id"] for m in self.meta])
        self.tickers = np.array([m["ticker"] or "" for m in self.meta], dtype=object)
        self.pos = {m["chunk_id"]: i for i, m in enumerate(self.meta)}


_lock = threading.Lock()
_index: _Index | None = None


def invalidate() -> None:
    global _index
    with _lock:
        _index = None


def _get_index() -> _Index:
    global _index
    idx = _index
    if idx is not None:
        return idx
    with _lock:
        if _index is None:
            new = _Index()
            with SessionLocal() as db:
                new.build(db)
            _index = new
        return _index


_qcache: dict[tuple[str, str], np.ndarray] = {}
_qcache_lock = threading.Lock()


def _embed_query(embedder, query: str) -> np.ndarray:
    key = (embedder.key, query)
    with _qcache_lock:
        if key in _qcache:
            return _qcache[key]
    vec = embedder.embed_query(query)
    with _qcache_lock:
        if len(_qcache) >= 256:
            _qcache.pop(next(iter(_qcache)))
        _qcache[key] = vec
    return vec


@dataclass
class SearchInfo:
    mode: str  # what was asked for
    used: list[str]  # which rankers contributed: "keyword", "semantic:<embedder key>"
    semantic_error: bool = False


def _semantic_lists(query: str, idx: _Index, mask: np.ndarray, where: dict | None, n: int, info: SearchInfo):
    from app.embeddings import router
    from app.vector import store

    out = []
    for emb in router.all_embedders():
        try:
            if store.count(emb) == 0:
                continue
            vec = _embed_query(emb, query)
            rows = store.query(emb, vec, n, where)
        except Exception as exc:  # noqa: BLE001 - embedding outage, missing collection, chroma error: fall back to keyword
            log.warning("semantic search with %s unavailable: %s", emb.key, type(exc).__name__)
            info.semantic_error = True
            continue
        cand = []
        for chunk_id, sim in rows:
            pos = idx.pos.get(chunk_id)
            if pos is not None and mask[pos]:  # re-check against the database index: stale or foreign vectors are ignored
                cand.append((pos, sim))
        out.append((emb, cand))
        info.used.append(f"semantic:{emb.key}")
    return out


def search_detailed(
    query: str,
    *,
    sectors: list[str] | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
    doc_ids: list[int] | None = None,
    k: int = 6,
    mode: str = "hybrid",
) -> tuple[list[Hit], SearchInfo]:
    """mode: hybrid | keyword | semantic."""
    s = get_settings()
    if not s.hybrid_enabled and mode != "semantic":
        mode = "keyword"
    info = SearchInfo(mode=mode, used=[])
    idx = _get_index()
    terms = query_terms(query)
    if not idx.meta:
        return [], info

    mentioned = {c["ticker"] for c in extract_entities(query).get("companies", [])}
    # company words must not count toward lexical coverage - they identify the subject, not the topic
    name_tokens = {t for c in extract_entities(query).get("companies", []) for t in tokenize(c["name"])} | {m.lower() for m in mentioned}
    topic_terms = [t for t in terms if t not in name_tokens] or terms

    n = len(idx.meta)
    mask = np.ones(n, dtype=bool)
    if sectors is not None:
        mask &= np.isin(idx.sectors, sectors)
    if date_from:
        mask &= idx.dates >= date_from.toordinal()
    if date_to:
        mask &= idx.dates <= date_to.toordinal()
    if doc_ids:
        mask &= np.isin(idx.doc_ids, doc_ids)
    if not mask.any():
        return [], info

    boost = np.ones(n)
    if mentioned:
        boost *= np.where(np.isin(idx.tickers, list(mentioned)), 1.8, 1.0)
    d = idx.dates.astype(float)
    if d[mask].max() > d[mask].min():
        lo, hi = d[mask].min(), d[mask].max()
        boost *= 1.0 + 0.12 * np.clip((d - lo) / (hi - lo), 0, 1)

    N, rrf_k = s.hybrid_candidates, s.hybrid_rrf_k
    fused = np.zeros(n)
    kw_rank: dict[int, int] = {}
    sem_rank: dict[int, int] = {}
    sim: dict[int, float] = {}
    sim_floor: dict[int, float] = {}

    weighted = s.hybrid_fusion == "weighted" and mode == "hybrid"
    wk = s.hybrid_keyword_share if weighted else s.hybrid_keyword_weight
    ws = (1.0 - s.hybrid_keyword_share) if weighted else s.hybrid_semantic_weight

    if mode in ("hybrid", "keyword") and idx.bm25 is not None and terms:
        lex = np.array(idx.bm25.get_scores(terms), dtype=float)
        lex[~mask] = 0.0
        lex *= boost
        top = np.argsort(-lex)[:N]
        best = float(lex[top[0]]) if len(top) else 0.0
        for r, i in enumerate(top, 1):
            if lex[i] <= 0:
                break
            fused[i] += wk * (lex[i] / best) if weighted else wk / (rrf_k + r)
            kw_rank[int(i)] = r
        info.used.append("keyword")

    if mode in ("hybrid", "semantic"):
        where = None
        try:
            from app.vector import store

            where = store.build_where(sectors=sectors, date_from=date_from, date_to=date_to, doc_ids=doc_ids)
        except Exception:  # noqa: BLE001
            info.semantic_error = True
        if sectors == []:
            pass
        elif not info.semantic_error:
            for emb, cand in _semantic_lists(query, idx, mask, where, N, info):
                ordered = sorted(cand, key=lambda c: -c[1] * boost[c[0]])
                top_sim = max((c[1] for c in ordered), default=0.0)
                for r, (pos, sm) in enumerate(ordered, 1):
                    fused[pos] += ws * (max(sm, 0.0) / top_sim) if (weighted and top_sim > 0) else ws / (rrf_k + r)
                    if pos not in sem_rank or r < sem_rank[pos]:
                        sem_rank[pos] = r
                    if sm > sim.get(pos, -1.0):
                        sim[pos], sim_floor[pos] = sm, emb.min_similarity

    order = np.argsort(-fused)[: k * 5]
    tset = set(topic_terms)
    pool_docs = {int(idx.doc_ids[i]) for i in order if fused[i] > 0}
    cap = k if len(pool_docs) <= 2 else 2  # a question about one transcript may need several passages from it
    hits: list[Hit] = []
    per_doc: dict[int, int] = {}
    for i in order:
        if fused[i] <= 0:
            break
        i = int(i)
        m = idx.meta[i]
        if per_doc.get(m["doc_id"], 0) >= cap:
            continue
        per_doc[m["doc_id"]] = per_doc.get(m["doc_id"], 0) + 1
        matched = len(tset & idx.token_sets[i])
        n_terms = len(tset)
        if mentioned:  # naming the passage's company is evidence of relevance, counted as one more topic word
            n_terms += 1
            matched += int(idx.tickers[i] in mentioned)
        cov = matched / n_terms if n_terms else 0.0
        hits.append(Hit(score=float(fused[i]), coverage=cov, similarity=sim.get(i), sim_threshold=sim_floor.get(i),
                        keyword_rank=kw_rank.get(i), semantic_rank=sem_rank.get(i), matched_terms=matched, topic_terms=n_terms, **m))
        if len(hits) >= k:
            break
    return hits, info


def search(query: str, *, sectors: list[str] | None = None, date_from: date | None = None, date_to: date | None = None,
           doc_ids: list[int] | None = None, k: int = 6, mode: str = "hybrid") -> list[Hit]:
    return search_detailed(query, sectors=sectors, date_from=date_from, date_to=date_to, doc_ids=doc_ids, k=k, mode=mode)[0]


def relevant(hits: list[Hit], min_coverage: float = 0.5) -> list[Hit]:
    """Keep passages that either share enough of the question's topic words or are semantically close enough.

    Dropping everything else lets the assistant decline cleanly instead of answering from loosely related text.
    """
    def lexical(h: Hit) -> bool:  # at least half of the topic words, and never a single stray word when the question has several
        return h.coverage >= min_coverage and h.matched_terms >= min(2, h.topic_terms)

    def semantic(h: Hit) -> bool:
        return h.similarity is not None and h.sim_threshold is not None and h.similarity >= h.sim_threshold

    return [h for h in hits if lexical(h) or semantic(h)]
