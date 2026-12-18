import asyncio
import json
from datetime import date

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import StreamingResponse
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.core.audit import audit
from app.core.security import get_current_user, get_visible_document, require_role
from app.db.models import CLASSIFICATIONS, DOC_TYPES, Chunk, Document, User
from app.db.session import get_db
from app.deps import DocFilters, effective_sectors
from app.ingest.parsers import UnsupportedFormat
from app.ingest.pipeline import ingest_upload, parse_iso_date
from app.services import retrieval
from app.services.enrichment import enrich_document
from app.services.summarizer import bus, latest_summary, start_async, summary_to_dict
from app.vector.indexer import index_document_safe, remove_document_safe

router = APIRouter(prefix="/documents", tags=["documents"])


def doc_out(d: Document, with_text: bool = False) -> dict:
    out = {
        "id": d.id, "title": d.title, "doc_type": d.doc_type, "sector": d.sector, "company": d.company, "ticker": d.ticker,
        "published_date": d.published_date.isoformat() if d.published_date else None, "classification": d.classification,
        "sentiment_label": d.sentiment_label, "sentiment_score": d.sentiment_score, "summary_status": d.summary_status,
        "source_filename": d.source_filename, "created_at": d.created_at.isoformat(), "entities": d.entities,
    }
    if with_text:
        out["text"] = d.text
    return out


def _filtered(user: User, f: DocFilters):
    stmt = select(Document)
    sectors = effective_sectors(user, f.sector)
    if sectors is not None:
        stmt = stmt.where(Document.sector.in_(sectors))
    if f.date_from:
        stmt = stmt.where(Document.published_date >= f.date_from)
    if f.date_to:
        stmt = stmt.where(Document.published_date <= f.date_to)
    if f.doc_type:
        stmt = stmt.where(Document.doc_type.in_(f.doc_type))
    if f.ticker:
        stmt = stmt.where(Document.ticker == f.ticker.upper())
    if f.q:
        like = f"%{f.q.strip()}%"
        stmt = stmt.where(or_(Document.title.ilike(like), Document.company.ilike(like), Document.ticker.ilike(like)))
    return stmt


@router.get("")
def list_documents(
    f: DocFilters = Depends(), limit: int = 50, offset: int = 0,
    user: User = Depends(get_current_user), db: Session = Depends(get_db),
):
    limit = max(1, min(limit, 200))
    base = _filtered(user, f)
    total = db.scalar(select(func.count()).select_from(base.subquery()))
    rows = db.scalars(base.order_by(Document.published_date.desc(), Document.id.desc()).limit(limit).offset(offset)).all()
    return {"total": total, "items": [doc_out(d) for d in rows]}


@router.post("", status_code=status.HTTP_201_CREATED)
def upload_document(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    title: str | None = Form(None),
    doc_type: str | None = Form(None),
    sector: str | None = Form(None),
    company: str | None = Form(None),
    ticker: str | None = Form(None),
    published_date: str | None = Form(None),
    classification: str = Form("confidential"),
    summarize: bool = Form(True),
    user: User = Depends(require_role("analyst", "admin")),
    db: Session = Depends(get_db),
):
    settings = get_settings()
    if classification not in CLASSIFICATIONS:
        raise HTTPException(422, f"classification must be one of {CLASSIFICATIONS}")
    if doc_type and doc_type not in DOC_TYPES:
        raise HTTPException(422, f"doc_type must be one of {DOC_TYPES}")
    try:
        pub = parse_iso_date(published_date)
    except ValueError:
        raise HTTPException(422, "published_date must be YYYY-MM-DD") from None
    data = file.file.read(settings.max_upload_mb * 1024 * 1024 + 1)
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"File exceeds {settings.max_upload_mb} MB")
    if not data:
        raise HTTPException(422, "File is empty")
    try:
        result = ingest_upload(
            db, filename=file.filename or "upload.txt", data=data, user_id=user.id, title=title,
            doc_type=doc_type, sector=sector, company=company, ticker=ticker, published_date=pub, classification=classification,
        )
    except UnsupportedFormat as exc:
        raise HTTPException(415, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

    doc = result.document
    entitled = effective_sectors(user, None)
    if entitled is not None and doc.sector not in entitled and not result.duplicate:
        db.delete(doc)
        db.commit()
        retrieval.invalidate()
        raise HTTPException(403, "You are not entitled to upload documents for this sector")
    if not result.duplicate:
        bus.reset(doc.id)  # ids can be reused after deletes; never replay another document's events
        audit(db, user, "document.upload", f"document:{doc.id}", doc_type=doc.doc_type, classification=doc.classification, sector=doc.sector)
        if summarize:
            doc.summary_status = "pending"
            db.commit()
            bus.reset(doc.id)
            background.add_task(start_async, doc.id, user_id=user.id)
        background.add_task(index_document_safe, doc.id)  # vectors for hybrid search; keyword search works immediately
    return {"document": doc_out(doc), "duplicate": result.duplicate}


@router.get("/{doc_id}")
def get_document(doc_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    doc = get_visible_document(db, user, doc_id)
    n = db.scalar(select(func.count()).select_from(Chunk).where(Chunk.document_id == doc.id))
    return {**doc_out(doc, with_text=True), "chunk_count": n}


@router.delete("/{doc_id}", status_code=204)
def delete_document(doc_id: int, background: BackgroundTasks, user: User = Depends(require_role("analyst", "admin")),
                    db: Session = Depends(get_db)):
    doc = get_visible_document(db, user, doc_id)
    if user.role != "admin" and doc.uploaded_by != user.id:
        raise HTTPException(403, "Only the uploader or an admin can delete this document")
    audit(db, user, "document.delete", f"document:{doc.id}")
    bus.reset(doc.id)
    db.delete(doc)
    db.commit()
    retrieval.invalidate()
    background.add_task(remove_document_safe, doc_id)


@router.get("/{doc_id}/summary")
def get_summary(doc_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    doc = get_visible_document(db, user, doc_id)
    s = latest_summary(db, doc.id)
    return {"status": doc.summary_status, "error": doc.summary_error, "summary": summary_to_dict(s) if s else None}


@router.post("/{doc_id}/summarize", status_code=202)
def summarize(
    doc_id: int, background: BackgroundTasks, force: bool = False,
    user: User = Depends(require_role("analyst", "admin")), db: Session = Depends(get_db),
):
    doc = get_visible_document(db, user, doc_id)
    if doc.summary_status in ("pending", "running"):
        return {"status": doc.summary_status}
    doc.summary_status = "pending"
    db.commit()
    bus.reset(doc.id)
    background.add_task(start_async, doc.id, force=force, user_id=user.id)
    return {"status": "pending"}


@router.get("/{doc_id}/events")
async def summary_events(doc_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Server-sent events with live summarization progress. Replays history so late joiners see every stage."""
    doc = get_visible_document(db, user, doc_id)
    start_status = doc.summary_status

    async def gen():
        cursor, idle = 0, 0.0
        if start_status in ("none", "failed") and not bus.read(doc_id, 0)[0]:
            yield f"event: error\ndata: {json.dumps({'message': 'No summary is running for this document'})}\n\n"
            return
        if start_status == "done":
            from app.db.session import SessionLocal

            with SessionLocal() as s_db:
                s = latest_summary(s_db, doc_id)
                if s and not bus.read(doc_id, 0)[0]:
                    yield f"event: done\ndata: {json.dumps({'summary': summary_to_dict(s), 'cached': True})}\n\n"
                    return
        while idle < 180:
            events, cursor_next = bus.read(doc_id, cursor)
            for ev in events:
                name = ev.get("event", "message")
                yield f"event: {name}\ndata: {json.dumps({k: v for k, v in ev.items() if k != 'event'})}\n\n"
                if name in ("done", "error"):
                    return
            cursor = cursor_next
            idle = 0.0 if events else idle + 0.3
            await asyncio.sleep(0.3)
        yield f"event: error\ndata: {json.dumps({'message': 'Timed out waiting for summary'})}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.get("/{doc_id}/enrichment")
def enrichment(doc_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    doc = get_visible_document(db, user, doc_id)
    return enrich_document(db, doc)
