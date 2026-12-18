from datetime import date

from fastapi import Query

from app.core.security import allowed_sectors
from app.db.models import User


def effective_sectors(user: User, requested: list[str] | None) -> list[str] | None:
    """Intersect requested sector filter with the user's entitlements. None = unrestricted."""
    entitled = allowed_sectors(user)
    if entitled is None:
        return requested or None
    if not requested:
        return entitled
    return [s for s in requested if s in entitled] or ["__none__"]


class DocFilters:
    def __init__(
        self,
        sector: list[str] | None = Query(None),
        date_from: date | None = None,
        date_to: date | None = None,
        doc_type: list[str] | None = Query(None),
        ticker: str | None = None,
        q: str | None = None,
    ):
        self.sector, self.date_from, self.date_to = sector, date_from, date_to
        self.doc_type, self.ticker, self.q = doc_type, ticker, q
