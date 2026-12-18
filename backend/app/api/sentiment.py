from collections import defaultdict
from datetime import date, timedelta

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.security import get_current_user
from app.db.models import Document, User
from app.db.session import get_db
from app.deps import DocFilters, effective_sectors
from app.ingest.sentiment import label_for

router = APIRouter(prefix="/sentiment", tags=["sentiment"])


def _avg(xs: list[float]) -> float:
    return round(sum(xs) / len(xs), 4) if xs else 0.0


def _dist(labels: list[str]) -> dict:
    n = len(labels) or 1
    c = {"positive": 0, "neutral": 0, "negative": 0}
    for lab in labels:
        c[lab if lab in c else "neutral"] += 1
    return {k: round(v / n, 4) for k, v in c.items()} | {"counts": c}


def _week_start(d: date) -> date:
    return d - timedelta(days=d.weekday())


@router.get("/overview")
def overview(f: DocFilters = Depends(), user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    stmt = select(
        Document.id, Document.sector, Document.company, Document.ticker, Document.published_date, Document.sentiment_score,
        Document.title, Document.doc_type, Document.sentiment_label,
    ).where(Document.sentiment_score.is_not(None))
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
    rows = db.execute(stmt).all()

    scores = [r.sentiment_score for r in rows]
    kpis = {"documents": len(rows), "average": _avg(scores), "label": label_for(_avg(scores)), **_dist([r.sentiment_label for r in rows])}

    by_sector: dict[str, list[float]] = defaultdict(list)
    labels_by_sector: dict[str, list[str]] = defaultdict(list)
    by_company: dict[tuple, list] = defaultdict(list)
    trend: dict[date, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        sec = r.sector or "Unclassified"
        by_sector[sec].append(r.sentiment_score)
        labels_by_sector[sec].append(r.sentiment_label)
        if r.company:
            by_company[(r.company, r.ticker, sec)].append((r.published_date, r.sentiment_score, r.id, r.title))
        if r.published_date:
            w = _week_start(r.published_date)
            trend[w][sec].append(r.sentiment_score)
            trend[w]["All"].append(r.sentiment_score)

    sector_rows = [
        {"sector": s, "average": _avg(v), "documents": len(v), **_dist(labels_by_sector[s])} for s, v in sorted(by_sector.items())
    ]
    trend_rows = []
    for w in sorted(trend):
        point = {"week": w.isoformat()} | {k: _avg(v) for k, v in trend[w].items()} | {"documents": len(trend[w]["All"])}
        trend_rows.append(point)

    companies = []
    for (name, ticker, sec), items in by_company.items():
        items.sort(key=lambda x: x[0] or date.min)
        sc = [x[1] for x in items]
        companies.append({
            "company": name, "ticker": ticker, "sector": sec, "average": _avg(sc), "documents": len(sc),
            "latest_date": items[-1][0].isoformat() if items[-1][0] else None, "latest_score": items[-1][1],
            "latest_label": label_for(items[-1][1]), "series": [round(x, 3) for x in sc[-8:]],
        })
    companies.sort(key=lambda c: -c["average"])

    ranked = sorted(rows, key=lambda r: r.sentiment_score)
    pick = lambda r: {"id": r.id, "title": r.title, "company": r.company, "sector": r.sector, "score": r.sentiment_score,  # noqa: E731
                      "date": r.published_date.isoformat() if r.published_date else None, "doc_type": r.doc_type}
    return {
        "kpis": kpis, "by_sector": sector_rows, "trend": trend_rows, "companies": companies,
        "most_negative": [pick(r) for r in ranked[:5] if r.sentiment_score < 0],
        "most_positive": [pick(r) for r in reversed(ranked[-5:]) if r.sentiment_score > 0],
    }
