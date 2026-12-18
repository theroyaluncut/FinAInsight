from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.core.security import get_current_user
from app.db.models import CLASSIFICATIONS, DOC_TYPES, FEEDBACK_TAGS, Document, User
from app.db.session import get_db
from app.deps import effective_sectors
from app.ingest.entities import SECTORS
from app.llm.registry import claude_available, primary_provider
from app.market.service import get_market_service

router = APIRouter(tags=["meta"])


@router.get("/meta/filters")
def filters(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    sectors = effective_sectors(user, None)
    base = select(Document)
    if sectors is not None:
        base = base.where(Document.sector.in_(sectors))
    sub = base.subquery()
    lo, hi = db.execute(select(func.min(sub.c.published_date), func.max(sub.c.published_date))).one()
    companies = db.execute(
        select(sub.c.company, sub.c.ticker, sub.c.sector).where(sub.c.company.is_not(None)).group_by(sub.c.company, sub.c.ticker, sub.c.sector)
        .order_by(sub.c.company)
    ).all()
    return {
        "sectors": sectors if sectors is not None else SECTORS,
        "doc_types": list(DOC_TYPES),
        "classifications": list(CLASSIFICATIONS),
        "feedback_tags": list(FEEDBACK_TAGS),
        "date_min": lo.isoformat() if lo else None,
        "date_max": hi.isoformat() if hi else None,
        "companies": [{"company": c.company, "ticker": c.ticker, "sector": c.sector} for c in companies],
    }


@router.get("/meta/system")
def system_info(user: User = Depends(get_current_user)):
    s = get_settings()
    p = primary_provider()
    svc = get_market_service()
    return {
        "llm_provider": p.name, "llm_external": p.is_external, "summary_model": p.summary_model, "chat_model": p.chat_model,
        "claude_configured": claude_available(), "allow_external_confidential": s.allow_external_confidential,
        "market_provider": svc.real.name if svc.real else "simulated",
        "search": _search_info(),
    }


def _search_info() -> dict:
    from app.embeddings import router

    s = get_settings()
    try:
        embedders = [e.describe() for e in router.all_embedders()]
    except Exception:  # noqa: BLE001
        embedders = []
    return {"hybrid": s.hybrid_enabled, "embedders": embedders}


@router.get("/health")
def health():
    return {"status": "ok"}
