"""Hybrid search over document passages (keyword BM25 + semantic vectors), respecting sector entitlements and filters."""
from datetime import date

from fastapi import APIRouter, Depends, Query

from app.core.security import get_current_user
from app.db.models import User
from app.deps import effective_sectors
from app.services import retrieval

router = APIRouter(tags=["search"])


@router.get("/search")
def search(
    q: str = Query(min_length=2, max_length=500),
    mode: str = Query("hybrid", pattern="^(hybrid|keyword|semantic)$"),
    sector: list[str] | None = Query(None),
    date_from: date | None = None,
    date_to: date | None = None,
    doc_id: list[int] | None = Query(None),
    limit: int = Query(8, ge=1, le=25),
    user: User = Depends(get_current_user),
):
    sectors = effective_sectors(user, sector)
    hits, info = retrieval.search_detailed(q, sectors=sectors, date_from=date_from, date_to=date_to, doc_ids=doc_id, k=limit, mode=mode)
    return {
        "query": q, "mode": mode, "used": info.used, "semantic_error": info.semantic_error,
        "hits": [
            {
                "chunk_id": h.chunk_id, "doc_id": h.doc_id, "title": h.title, "company": h.company, "ticker": h.ticker, "sector": h.sector,
                "date": h.published.isoformat() if h.published else None, "section": h.section, "speaker": h.speaker,
                "analyst": (h.attrs or {}).get("analyst"), "firm": (h.attrs or {}).get("firm"),
                "page_start": (h.attrs or {}).get("page_start"), "page_end": (h.attrs or {}).get("page_end"),
                "text": h.text, "score": round(h.score, 5), "similarity": None if h.similarity is None else round(h.similarity, 3),
                "keyword_rank": h.keyword_rank, "semantic_rank": h.semantic_rank, "coverage": round(h.coverage, 2),
                "relevant": bool(retrieval.relevant([h])),
            }
            for h in hits
        ],
    }
