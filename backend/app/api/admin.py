from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.auth import EMAIL_PATTERN, user_out
from app.core.audit import audit
from app.core.security import hash_password, require_role, validate_password_strength
from app.db.models import ROLES, AuditLog, Document, Feedback, Metric, Summary, User
from app.db.session import get_db

router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(require_role("admin"))])


class UserCreate(BaseModel):
    email: str = Field(pattern=EMAIL_PATTERN, max_length=255)
    name: str = Field(min_length=1, max_length=120)
    password: str = Field(max_length=256)
    role: str = "analyst"
    sectors: list[str] = Field(default_factory=list)

    @field_validator("role")
    @classmethod
    def _role(cls, v: str) -> str:
        if v not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")
        return v


class UserPatch(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=120)
    role: str | None = None
    sectors: list[str] | None = None
    is_active: bool | None = None
    password: str | None = Field(None, max_length=256)

    @field_validator("role")
    @classmethod
    def _role(cls, v: str | None) -> str | None:
        if v is not None and v not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")
        return v


@router.get("/users")
def list_users(db: Session = Depends(get_db)):
    return [user_out(u) for u in db.scalars(select(User).order_by(User.id)).all()]


@router.post("/users", status_code=201)
def create_user(body: UserCreate, admin: User = Depends(require_role("admin")), db: Session = Depends(get_db)):
    validate_password_strength(body.password)
    email = body.email.lower()
    if db.scalars(select(User).where(User.email == email)).first():
        raise HTTPException(409, "A user with this email already exists")
    u = User(email=email, name=body.name, password_hash=hash_password(body.password), role=body.role, sectors=body.sectors)
    db.add(u)
    db.commit()
    audit(db, admin, "user.create", f"user:{u.id}", role=u.role)
    return user_out(u)


@router.patch("/users/{user_id}")
def patch_user(user_id: int, body: UserPatch, admin: User = Depends(require_role("admin")), db: Session = Depends(get_db)):
    u = db.get(User, user_id)
    if u is None:
        raise HTTPException(404, "User not found")
    if u.id == admin.id and (body.role not in (None, "admin") or body.is_active is False):
        raise HTTPException(422, "You cannot demote or deactivate your own account")
    changed = []
    for field in ("name", "role", "sectors", "is_active"):
        v = getattr(body, field)
        if v is not None:
            setattr(u, field, v)
            changed.append(field)
    if body.password:
        validate_password_strength(body.password)
        u.password_hash = hash_password(body.password)
        changed.append("password")
    db.commit()
    audit(db, admin, "user.update", f"user:{u.id}", fields=changed)
    return user_out(u)


@router.get("/audit")
def audit_log(action: str | None = None, limit: int = Query(100, ge=1, le=500), db: Session = Depends(get_db)):
    stmt = select(AuditLog).order_by(AuditLog.id.desc()).limit(limit)
    if action:
        stmt = stmt.where(AuditLog.action.like(f"{action}%"))
    emails = {u.id: u.email for u in db.scalars(select(User)).all()}
    return [
        {"id": a.id, "at": a.created_at.isoformat(), "user": emails.get(a.user_id), "action": a.action, "resource": a.resource, "detail": a.detail}
        for a in db.scalars(stmt).all()
    ]


# ------------------------------------------------------------- feedback inbox ---
def _fb_query(target_type, sector, model, tag, thumbs, date_from, date_to):
    stmt = select(Feedback)
    if target_type:
        stmt = stmt.where(Feedback.target_type == target_type)
    if sector:
        stmt = stmt.where(Feedback.sector == sector)
    if model:
        stmt = stmt.where(Feedback.model == model)
    if thumbs is not None:
        stmt = stmt.where(Feedback.thumbs == thumbs)
    if date_from:
        stmt = stmt.where(Feedback.created_at >= datetime.combine(date_from, datetime.min.time(), tzinfo=timezone.utc))
    if date_to:
        stmt = stmt.where(Feedback.created_at < datetime.combine(date_to + timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc))
    return stmt, tag


@router.get("/feedback")
def feedback_list(
    target_type: str | None = None, sector: str | None = None, model: str | None = None, tag: str | None = None,
    thumbs: int | None = None, date_from: date | None = None, date_to: date | None = None,
    limit: int = Query(50, ge=1, le=200), offset: int = 0, db: Session = Depends(get_db),
):
    stmt, tag = _fb_query(target_type, sector, model, tag, thumbs, date_from, date_to)
    rows = db.scalars(stmt.order_by(Feedback.id.desc())).all()
    if tag:
        rows = [r for r in rows if tag in (r.tags or [])]
    total = len(rows)
    rows = rows[offset : offset + limit]
    emails = {u.id: u.email for u in db.scalars(select(User)).all()}
    titles = {d.id: d.title for d in db.scalars(select(Document).where(Document.id.in_({r.document_id for r in rows if r.document_id}))).all()} if rows else {}
    return {
        "total": total,
        "items": [
            {
                "id": r.id, "user": emails.get(r.user_id), "target_type": r.target_type, "target_id": r.target_id,
                "document_id": r.document_id, "document_title": titles.get(r.document_id), "sector": r.sector,
                "thumbs": r.thumbs, "rating": r.rating, "tags": r.tags, "comment": r.comment, "correction": r.correction,
                "provider": r.provider, "model": r.model, "prompt_version": r.prompt_version, "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ],
    }


def _rate(rows: list[Feedback]) -> dict:
    voted = [r for r in rows if r.thumbs]
    ratings = [r.rating for r in rows if r.rating]
    return {
        "n": len(rows),
        "positive_rate": round(sum(1 for r in voted if r.thumbs == 1) / len(voted), 4) if voted else None,
        "votes": len(voted),
        "avg_rating": round(sum(ratings) / len(ratings), 2) if ratings else None,
    }


@router.get("/feedback/stats")
def feedback_stats(date_from: date | None = None, date_to: date | None = None, db: Session = Depends(get_db)):
    stmt, _ = _fb_query(None, None, None, None, None, date_from, date_to)
    rows = db.scalars(stmt).all()
    groups: dict[str, dict[str, list[Feedback]]] = {"target": defaultdict(list), "sector": defaultdict(list), "model": defaultdict(list), "week": defaultdict(list)}
    tags: Counter = Counter()
    for r in rows:
        groups["target"][r.target_type].append(r)
        groups["sector"][r.sector or "n/a"].append(r)
        groups["model"][f"{r.provider or '?'}:{r.model or '?'}"].append(r)
        w = (r.created_at - timedelta(days=r.created_at.weekday())).date().isoformat()
        groups["week"][w].append(r)
        tags.update(r.tags or [])
    corrections = sum(1 for r in rows if r.correction)
    return {
        "overall": _rate(rows) | {"corrections": corrections, "with_comment": sum(1 for r in rows if r.comment)},
        "by_target": {k: _rate(v) for k, v in sorted(groups["target"].items())},
        "by_sector": {k: _rate(v) for k, v in sorted(groups["sector"].items())},
        "by_model": {k: _rate(v) for k, v in sorted(groups["model"].items())},
        "weekly": [{"week": k} | _rate(v) for k, v in sorted(groups["week"].items())],
        "top_tags": [{"tag": t, "count": c} for t, c in tags.most_common()],
    }


@router.get("/feedback/export")
def feedback_export(db: Session = Depends(get_db)):
    """Gold-case export for eval/run_eval.py. Contains identifiers and corrected values, never document text."""
    cases = []
    for f in db.scalars(select(Feedback)).all():
        if not f.correction:
            continue
        if f.target_type == "metric":
            m = db.get(Metric, f.target_id)
            if m is None:
                continue
            doc = db.get(Document, m.document_id)
            cases.append({
                "kind": "metric", "document_id": m.document_id, "content_hash": doc.content_hash if doc else None, "name": m.name,
                "value": f.correction["value"], "unit": m.unit, "period": f.correction.get("period") or m.period,
                "model_value": m.value, "source": "analyst_correction", "feedback_id": f.id,
            })
        elif f.target_type == "sentiment":
            doc = db.get(Document, f.target_id)
            if doc:
                cases.append({"kind": "sentiment", "document_id": doc.id, "content_hash": doc.content_hash,
                              "label": f.correction["label"], "source": "analyst_correction", "feedback_id": f.id})
    for f in db.scalars(select(Feedback).where(Feedback.thumbs == -1, Feedback.target_type == "summary")).all():
        s = db.get(Summary, f.target_id)
        if s:
            doc = db.get(Document, s.document_id)
            cases.append({"kind": "summary_issue", "document_id": s.document_id, "content_hash": doc.content_hash if doc else None,
                          "tags": f.tags, "comment": f.comment, "source": "thumbs_down", "feedback_id": f.id})
    return {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "count": len(cases), "cases": cases}


@router.get("/search/status")
def search_status(db: Session = Depends(get_db)):
    """Which embedders are active and how many chunks each Chroma collection holds (compare with chunks_in_database)."""
    from app.vector import indexer

    return indexer.status(db)


@router.post("/search/reindex", status_code=202)
def search_reindex(background: BackgroundTasks, rebuild: bool = False, user: User = Depends(require_role("admin")), db: Session = Depends(get_db)):
    from app.vector import indexer

    audit(db, user, "search.reindex", "vector-index", rebuild=rebuild)
    background.add_task(indexer.reindex_all, rebuild=rebuild, only_missing=not rebuild)
    return {"started": True, "rebuild": rebuild}


@router.get("/stats")
def system_stats(db: Session = Depends(get_db)):
    return {
        "users": db.scalar(select(func.count()).select_from(User)),
        "documents": db.scalar(select(func.count()).select_from(Document)),
        "summaries": db.scalar(select(func.count()).select_from(Summary)),
        "feedback": db.scalar(select(func.count()).select_from(Feedback)),
    }
