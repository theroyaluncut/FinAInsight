"""Live data enrichment: compare what a document reported with current market data."""
from __future__ import annotations

from app.db.models import Document
from app.market.base import MarketDataError
from app.market.service import get_market_service
from app.services.summarizer import latest_summary


def market_note_for(tickers: list[str]) -> str | None:
    svc = get_market_service()
    lines = []
    for t in tickers[:2]:
        try:
            q = svc.quote(t)
        except (MarketDataError, ValueError):
            continue
        tag = " (simulated feed)" if q.simulated else f" ({q.source})"
        lines.append(f"{t}: {q.price:.2f} {q.currency}, {q.change_pct:+.2f}% on the day, as of {q.as_of}{tag}")
    return "\n".join(lines) or None


def enrich_document(db, doc: Document) -> dict:
    if not doc.ticker:
        return {"ticker": None, "available": False, "reason": "No ticker identified for this document"}
    svc = get_market_service()
    try:
        quote = svc.quote(doc.ticker)
        fund = svc.fundamentals(doc.ticker)
    except (MarketDataError, ValueError) as exc:
        return {"ticker": doc.ticker, "available": False, "reason": str(exc)}

    comparisons = []
    s = latest_summary(db, doc.id)
    by = {m.name: m for m in (s.metrics if s else [])}

    def val(name):
        m = by.get(name)
        return None if m is None else (m.corrected_value if m.corrected and m.corrected_value is not None else m.value)

    eps = val("eps")
    if eps and eps > 0 and doc.doc_type in ("transcript", "statement", "news"):
        implied = quote.price / (eps * 4)
        comparisons.append({
            "label": "P/E implied by reported quarterly EPS (x4)", "reported": round(implied, 1), "live": fund.pe_ttm,
            "note": "Quarterly EPS annualised against the live price; compare with the provider's trailing P/E.",
        })
    rev = val("revenue")
    if rev and fund.market_cap_m:
        comparisons.append({
            "label": "Market cap / annualised reported revenue (x)", "reported": round(fund.market_cap_m / (rev * 4), 2), "live": None,
            "note": "Rough price-to-sales using the document's quarterly revenue x4.",
        })
    comparisons.append({
        "label": "Price vs 52-week range", "reported": None,
        "live": (
            f"{(quote.price - fund.week52_low) / (fund.week52_high - fund.week52_low) * 100:.0f}% of range"
            if fund.week52_high and fund.week52_low and fund.week52_high > fund.week52_low else None
        ),
        "note": "Position of the live price between the 52-week low and high.",
    })
    return {
        "ticker": doc.ticker, "available": True, "quote": quote.to_dict(), "fundamentals": fund.to_dict(),
        "comparisons": comparisons, "simulated": quote.simulated,
    }
