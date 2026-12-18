"""Summarization + metric extraction pipeline with live progress events.

Runs in a worker thread. Progress is published to an in-memory bus that the SSE endpoint streams, so the
UI shows each stage (provider chosen -> summary -> metrics -> sentiment -> done) as it completes.
Results are cached by content hash + provider + prompt version.
"""
from __future__ import annotations

import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.core.audit import audit
from app.core.policy import resolve_provider
from app.db.models import Chunk, Document, Metric, SentimentScore, Summary
from app.db.session import SessionLocal
from app.ingest import sentiment as lex
from app.llm.base import PROMPT_VERSION, DocMeta, LLMProvider, MetricOut, ProviderError, SummaryOut
from app.llm.extractive import detect_period
from app.llm.registry import offline_provider

log = logging.getLogger("finainsight.summarizer")


class ProgressBus:
    def __init__(self) -> None:
        self._events: dict[int, list[dict]] = {}
        self._lock = threading.Lock()

    def reset(self, doc_id: int) -> None:
        with self._lock:
            self._events[doc_id] = []

    def publish(self, doc_id: int, event: str, **data) -> None:
        with self._lock:
            self._events.setdefault(doc_id, []).append({"event": event, **data})

    def read(self, doc_id: int, since: int) -> tuple[list[dict], int]:
        with self._lock:
            evs = self._events.get(doc_id, [])
            return evs[since:], len(evs)


bus = ProgressBus()
_running: set[int] = set()
_running_lock = threading.Lock()


def summary_to_dict(s: Summary, include_corrections: bool = True) -> dict:
    return {
        "id": s.id, "document_id": s.document_id, "headline": s.headline, "key_points": s.key_points, "risks": s.risks,
        "guidance": s.guidance, "sentiment_label": s.sentiment_label, "sentiment_score": s.sentiment_score,
        "provider": s.provider, "model": s.model, "prompt_version": s.prompt_version, "created_at": s.created_at.isoformat(),
        "metrics": [metric_to_dict(m) for m in sorted(s.metrics, key=lambda m: m.id)],
    }


def metric_to_dict(m: Metric) -> dict:
    return {
        "id": m.id, "name": m.name, "value": m.corrected_value if m.corrected and m.corrected_value is not None else m.value,
        "model_value": m.value, "unit": m.unit, "period": m.corrected_period or m.period, "source_span": m.source_span,
        "corrected": m.corrected,
    }


def latest_summary(db: Session, doc_id: int) -> Summary | None:
    return db.scalars(select(Summary).where(Summary.document_id == doc_id).order_by(Summary.id.desc())).first()


def _doc_meta(doc: Document) -> DocMeta:
    return DocMeta(
        title=doc.title, doc_type=doc.doc_type, company=doc.company, ticker=doc.ticker, sector=doc.sector,
        period=detect_period(doc.text), published=doc.published_date.isoformat() if doc.published_date else None,
    )


def _segments(text: str, limit: int) -> list[str]:
    if len(text) <= limit:
        return [text]
    parts, buf = [], ""
    for para in re.split(r"\n\s*\n", text):
        if buf and len(buf) + len(para) > limit:
            parts.append(buf)
            buf = para
        else:
            buf = f"{buf}\n\n{para}" if buf else para
    if buf:
        parts.append(buf)
    return parts


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def _ground(metrics: list[MetricOut], text: str) -> list[MetricOut]:
    """Keep the model's source span only if it really occurs in the document."""
    nt = _norm(text)
    for m in metrics:
        if m.source_span and _norm(m.source_span)[:80] not in nt:
            m.source_span = None
    return metrics


def _generate(provider: LLMProvider, doc: Document, publish) -> tuple[SummaryOut, list[MetricOut]]:
    meta = _doc_meta(doc)
    limit = get_settings().summary_segment_chars
    segs = _segments(doc.text, limit)
    if len(segs) == 1:
        summary = provider.summarize(segs[0], meta)
    else:
        publish("stage", stage="summarizing", detail=f"long document: {len(segs)} sections")
        with ThreadPoolExecutor(max_workers=min(4, len(segs))) as ex:
            parts = list(ex.map(lambda s: provider.summarize(s, meta), segs))
        summary = provider.merge_summaries(parts, meta)
    publish("summary", summary=asdict(summary))
    publish("stage", stage="metrics")
    metrics = _ground(provider.extract_metrics(doc.text if len(doc.text) <= limit * 3 else doc.text[: limit * 3], meta), doc.text)
    publish("metrics", metrics=[asdict(m) for m in metrics])
    return summary, metrics


def run_summary(doc_id: int, *, force: bool = False, user_id: int | None = None) -> None:
    with _running_lock:
        if doc_id in _running:
            return
        _running.add(doc_id)
    try:
        _run(doc_id, force=force, user_id=user_id)
    finally:
        with _running_lock:
            _running.discard(doc_id)


def _run(doc_id: int, *, force: bool, user_id: int | None) -> None:
    db = SessionLocal()
    publish = lambda event, **d: bus.publish(doc_id, event, **d)  # noqa: E731
    try:
        doc = db.get(Document, doc_id)
        if doc is None:
            return
        bus.reset(doc_id)
        doc.summary_status, doc.summary_error = "running", None
        db.commit()
        publish("stage", stage="started")

        decision = resolve_provider(doc.classification)
        provider = decision.provider
        publish("provider", provider=provider.name, model=provider.summary_model, downgraded=decision.downgraded, reason=decision.reason)

        if not force:
            cached = db.scalars(
                select(Summary).where(
                    Summary.content_hash == doc.content_hash, Summary.provider == provider.name,
                    Summary.prompt_version == PROMPT_VERSION,
                ).order_by(Summary.id.desc())
            ).first()
            if cached is not None:
                if cached.document_id != doc.id:
                    cached = _clone_summary(db, cached, doc.id)
                doc.summary_status = "done"
                db.commit()
                publish("done", summary=summary_to_dict(cached), cached=True)
                return

        fallback_reason = None
        try:
            summary, metrics = _generate(provider, doc, publish)
        except ProviderError as exc:
            fallback_reason = str(exc)[:200]
            log.warning("provider %s failed for doc %s (%s); falling back to offline", provider.name, doc_id, fallback_reason)
            publish("stage", stage="fallback", detail="External model unavailable; using offline extractive mode")
            provider = offline_provider()
            summary, metrics = _generate(provider, doc, publish)

        publish("stage", stage="sentiment")
        _refine_sentiment(db, doc, provider, summary)

        row = Summary(
            document_id=doc.id, content_hash=doc.content_hash, headline=summary.headline, key_points=summary.key_points,
            risks=summary.risks, guidance=summary.guidance, sentiment_label=summary.sentiment_label,
            sentiment_score=summary.sentiment_score, provider=provider.name, model=provider.summary_model,
            prompt_version=PROMPT_VERSION, input_tokens=summary.input_tokens, output_tokens=summary.output_tokens,
        )
        db.add(row)
        db.flush()
        for m in metrics:
            db.add(Metric(summary_id=row.id, document_id=doc.id, name=m.name, value=m.value, unit=m.unit, period=m.period, source_span=m.source_span))
        doc.summary_status = "done"
        db.commit()
        db.refresh(row)
        audit(
            db, user_id, "llm.summarize", f"document:{doc.id}", provider=provider.name, model=provider.summary_model,
            input_tokens=summary.input_tokens, output_tokens=summary.output_tokens, downgraded=decision.downgraded,
            fallback=fallback_reason is not None,
        )
        publish("done", summary=summary_to_dict(row), cached=False, fallback=fallback_reason is not None)
    except Exception as exc:  # noqa: BLE001
        log.exception("summary failed for doc %s", doc_id)
        db.rollback()
        d = db.get(Document, doc_id)
        if d is not None:
            d.summary_status, d.summary_error = "failed", f"{exc.__class__.__name__}"
            db.commit()
        publish("error", message="Summary generation failed. Please retry.")
    finally:
        db.close()


def _clone_summary(db: Session, src: Summary, doc_id: int) -> Summary:
    row = Summary(
        document_id=doc_id, content_hash=src.content_hash, headline=src.headline, key_points=src.key_points, risks=src.risks,
        guidance=src.guidance, sentiment_label=src.sentiment_label, sentiment_score=src.sentiment_score, provider=src.provider,
        model=src.model, prompt_version=src.prompt_version,
    )
    db.add(row)
    db.flush()
    for m in src.metrics:
        db.add(Metric(summary_id=row.id, document_id=doc_id, name=m.name, value=m.value, unit=m.unit, period=m.period, source_span=m.source_span))
    db.commit()
    db.refresh(row)
    return row


def _refine_sentiment(db: Session, doc: Document, provider: LLMProvider, summary: SummaryOut) -> None:
    """Document sentiment follows the summary; with an LLM provider, chunk-level tags are refined too."""
    doc.sentiment_label, doc.sentiment_score = summary.sentiment_label, summary.sentiment_score
    db.add(SentimentScore(document_id=doc.id, scope="document", label=summary.sentiment_label, score=summary.sentiment_score,
                          method=provider.name, model=provider.summary_model))
    if provider.is_external:
        chunks = db.scalars(select(Chunk).where(Chunk.document_id == doc.id).order_by(Chunk.idx).limit(40)).all()
        try:
            results = provider.classify_sentiment([c.text for c in chunks])
        except ProviderError:
            results = []
        for c, (label, score) in zip(chunks, results):
            c.sentiment_score = score
            db.add(SentimentScore(document_id=doc.id, chunk_id=c.id, scope="chunk", label=label, score=score,
                                  method=provider.name, model=provider.sentiment_model))
    db.commit()


def start_async(doc_id: int, *, force: bool = False, user_id: int | None = None) -> None:
    threading.Thread(target=run_summary, kwargs={"doc_id": doc_id, "force": force, "user_id": user_id}, daemon=True).start()


def summarize_sync(db: Session, doc: Document, provider: LLMProvider) -> tuple[SummaryOut, list[MetricOut]]:
    """In-process helper for the evaluation harness (no persistence)."""
    return _generate(provider, doc, lambda *a, **k: None)
