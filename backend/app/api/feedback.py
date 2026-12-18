"""User feedback on AI-generated output (summaries, metrics, sentiment tags, chat answers).

One record per (user, target); resubmitting updates it. A metric correction by an analyst overrides the
model's value for display and is exported later as a gold case for the evaluation harness.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.audit import audit
from app.core.security import get_current_user, get_visible_document
from app.db.models import (
    FEEDBACK_TAGS,
    FEEDBACK_TARGETS,
    ChatMessage,
    Document,
    Feedback,
    Metric,
    SentimentScore,
    Summary,
    User,
)
from app.db.session import get_db

router = APIRouter(prefix="/feedback", tags=["feedback"])

SENTIMENT_LABELS = {"positive", "neutral", "negative"}


class CorrectionIn(BaseModel):
    value: float | None = None
    period: str | None = Field(None, max_length=20)
    label: str | None = None


class FeedbackIn(BaseModel):
    target_type: str
    target_id: int
    thumbs: int | None = None
    rating: int | None = Field(None, ge=1, le=5)
    tags: list[str] = Field(default_factory=list)
    comment: str | None = Field(None, max_length=2000)
    correction: CorrectionIn | None = None
    clear_correction: bool = False

    @field_validator("target_type")
    @classmethod
    def _tt(cls, v: str) -> str:
        if v not in FEEDBACK_TARGETS:
            raise ValueError(f"target_type must be one of {FEEDBACK_TARGETS}")
        return v

    @field_validator("thumbs")
    @classmethod
    def _th(cls, v: int | None) -> int | None:
        if v not in (None, -1, 1):
            raise ValueError("thumbs must be 1 (up) or -1 (down)")
        return v

    @field_validator("tags")
    @classmethod
    def _tags(cls, v: list[str]) -> list[str]:
        bad = [t for t in v if t not in FEEDBACK_TAGS]
        if bad:
            raise ValueError(f"unknown tags: {bad}")
        return sorted(set(v))


def feedback_out(f: Feedback) -> dict:
    return {
        "id": f.id, "target_type": f.target_type, "target_id": f.target_id, "thumbs": f.thumbs, "rating": f.rating,
        "tags": f.tags, "comment": f.comment, "correction": f.correction, "updated_at": f.updated_at.isoformat(),
    }


class _Target:
    def __init__(self, doc: Document | None, provider: str | None, model: str | None, prompt: str | None, obj=None):
        self.doc, self.provider, self.model, self.prompt, self.obj = doc, provider, model, prompt, obj


def resolve_target(db: Session, user: User, target_type: str, target_id: int) -> _Target:
    not_found = HTTPException(404, "Target not found")
    if target_type == "summary":
        s = db.get(Summary, target_id)
        if s is None:
            raise not_found
        return _Target(get_visible_document(db, user, s.document_id), s.provider, s.model, s.prompt_version, s)
    if target_type == "metric":
        m = db.get(Metric, target_id)
        if m is None:
            raise not_found
        s = db.get(Summary, m.summary_id)
        return _Target(get_visible_document(db, user, m.document_id), s.provider, s.model, s.prompt_version, m)
    if target_type == "sentiment":
        doc = get_visible_document(db, user, target_id)
        sc = db.scalars(
            select(SentimentScore).where(SentimentScore.document_id == doc.id, SentimentScore.scope == "document")
            .order_by(SentimentScore.id.desc())
        ).first()
        return _Target(doc, sc.method if sc else None, sc.model if sc else None, None, doc)
    msg = db.get(ChatMessage, target_id)
    if msg is None or msg.role != "assistant" or (msg.session.user_id != user.id and user.role != "admin"):
        raise not_found
    return _Target(None, msg.provider, msg.model, msg.prompt_version, msg)


@router.post("")
def submit(body: FeedbackIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if not any([body.thumbs, body.rating, body.tags, body.comment and body.comment.strip(), body.correction]):
        raise HTTPException(422, "Provide a rating, thumbs, tag, comment or correction")
    tgt = resolve_target(db, user, body.target_type, body.target_id)

    correction_payload: dict | None = None
    if body.correction is not None:
        if user.role not in ("analyst", "admin"):
            raise HTTPException(403, "Only analysts and admins can submit corrections")
        if body.target_type == "metric":
            if body.correction.value is None:
                raise HTTPException(422, "A metric correction needs a value")
            correction_payload = {"value": body.correction.value, "period": body.correction.period}
        elif body.target_type == "sentiment":
            if body.correction.label not in SENTIMENT_LABELS:
                raise HTTPException(422, f"label must be one of {sorted(SENTIMENT_LABELS)}")
            correction_payload = {"label": body.correction.label}
        else:
            raise HTTPException(422, "Corrections are supported for metrics and sentiment tags only")

    fb = db.scalars(
        select(Feedback).where(Feedback.user_id == user.id, Feedback.target_type == body.target_type, Feedback.target_id == body.target_id)
    ).first()
    created = fb is None
    if fb is None:
        fb = Feedback(user_id=user.id, target_type=body.target_type, target_id=body.target_id)
        db.add(fb)
    fb.thumbs, fb.rating, fb.tags = body.thumbs, body.rating, body.tags
    fb.comment = (body.comment or "").strip() or None
    if correction_payload is not None:
        fb.correction = correction_payload
    elif body.clear_correction:
        fb.correction = None
    fb.document_id = tgt.doc.id if tgt.doc else None
    fb.sector = tgt.doc.sector if tgt.doc else None
    fb.provider, fb.model, fb.prompt_version = tgt.provider, tgt.model, tgt.prompt

    if body.target_type == "metric":
        m: Metric = tgt.obj
        if correction_payload is not None:
            m.corrected, m.corrected_value = True, correction_payload["value"]
            m.corrected_period, m.corrected_by = correction_payload["period"], user.id
            audit(db, user, "metric.correct", f"metric:{m.id}", name=m.name, old=m.value, new=correction_payload["value"])
        elif body.clear_correction and m.corrected:
            m.corrected, m.corrected_value, m.corrected_period, m.corrected_by = False, None, None, None
            audit(db, user, "metric.correction_cleared", f"metric:{m.id}")
    db.commit()
    db.refresh(fb)
    audit(db, user, "feedback.create" if created else "feedback.update", f"{body.target_type}:{body.target_id}", thumbs=fb.thumbs, rating=fb.rating)
    return feedback_out(fb)


@router.get("/mine")
def mine(
    target_type: str,
    target_ids: str = Query("", description="comma-separated ids"),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if target_type not in FEEDBACK_TARGETS:
        raise HTTPException(422, "Unknown target_type")
    try:
        ids = [int(x) for x in target_ids.split(",") if x.strip()]
    except ValueError:
        raise HTTPException(422, "target_ids must be integers") from None
    rows = db.scalars(
        select(Feedback).where(Feedback.user_id == user.id, Feedback.target_type == target_type, Feedback.target_id.in_(ids))
    ).all() if ids else []
    return {str(f.target_id): feedback_out(f) for f in rows}
