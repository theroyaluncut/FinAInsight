"""Rule-based entity recognition: companies/tickers (gazetteer), people, money, percentages, dates.

A gazetteer + regex approach keeps ingestion fast, deterministic and offline. The
gazetteer holds the synthetic universe plus a few well-known real issuers so uploaded
public documents get live-market enrichment.
"""
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from app.config import ROOT

SECTORS = ["Technology", "Healthcare", "Financials", "Energy", "Consumer", "Industrials"]

# ticker -> (name, sector). Real issuers are used only for lookup of public identifiers.
REAL_ISSUERS = {
    "AAPL": ("Apple", "Technology"), "MSFT": ("Microsoft", "Technology"), "NVDA": ("NVIDIA", "Technology"),
    "GOOGL": ("Alphabet", "Technology"), "AMZN": ("Amazon", "Consumer"), "META": ("Meta Platforms", "Technology"),
    "TSLA": ("Tesla", "Consumer"), "JPM": ("JPMorgan Chase", "Financials"), "BAC": ("Bank of America", "Financials"),
    "GS": ("Goldman Sachs", "Financials"), "XOM": ("Exxon Mobil", "Energy"), "CVX": ("Chevron", "Energy"),
    "JNJ": ("Johnson & Johnson", "Healthcare"), "PFE": ("Pfizer", "Healthcare"), "UNH": ("UnitedHealth", "Healthcare"),
    "WMT": ("Walmart", "Consumer"), "KO": ("Coca-Cola", "Consumer"), "PG": ("Procter & Gamble", "Consumer"),
    "BA": ("Boeing", "Industrials"), "CAT": ("Caterpillar", "Industrials"), "GE": ("General Electric", "Industrials"),
}

SECTOR_KEYWORDS = {
    "Technology": ["software", "cloud", "semiconductor", "chip", "saas", "ai ", "data center", "cyber"],
    "Healthcare": ["clinical", "fda", "drug", "patient", "pharma", "biotech", "hospital", "medical"],
    "Financials": ["bank", "net interest", "loan", "insurance", "asset management", "deposit", "premiums"],
    "Energy": ["oil", "gas", "renewable", "solar", "wind", "utility", "refining", "barrel"],
    "Consumer": ["retail", "same-store", "consumer", "brand", "grocery", "apparel", "footwear"],
    "Industrials": ["aerospace", "logistics", "freight", "manufacturing", "backlog", "industrial", "defense"],
}


@lru_cache
def synthetic_companies() -> list[dict]:
    for p in (ROOT / "data" / "synthetic" / "companies.json", Path("data/synthetic/companies.json")):
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return []


@lru_cache
def synthetic_tickers() -> frozenset[str]:
    return frozenset(c["ticker"] for c in synthetic_companies())


@lru_cache
def _gazetteer() -> list[tuple[str, str, str, re.Pattern]]:
    """(name, ticker, sector, regex) for every known issuer."""
    entries: list[tuple[str, str, str]] = [(c["name"], c["ticker"], c["sector"]) for c in synthetic_companies()]
    entries += [(n, t, s) for t, (n, s) in REAL_ISSUERS.items()]
    out = []
    for name, ticker, sector in entries:
        pat = re.compile(rf"\b{re.escape(name)}\b|\b(?:NYSE|NASDAQ|Nasdaq|ticker)\s*:?\s*{ticker}\b|\${ticker}\b|\({ticker}\)")
        out.append((name, ticker, sector, pat))
    return out


_MONEY = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?\s?(?:billion|million|thousand|bn|mm|[BMK])?\b", re.I)
_PERCENT = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?\s?%")
_DATE = re.compile(
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?"
    r"|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+\d{1,2}(?:,\s*\d{4})?\b|\bQ[1-4]\s*(?:FY)?\s*'?\d{2,4}\b"
)
_SPEAKER = re.compile(
    r"^(?P<name>(?:Dr\.\s)?[A-Z][\w.'-]+(?:\s[A-Z][\w.'-]+){1,2})(?:,\s*(?P<title>[A-Z][^:\n]{2,70}))?:\s", re.M
)


def _top(counter: Counter, n: int) -> list[str]:
    return [k for k, _ in counter.most_common(n)]


def extract_entities(text: str) -> dict:
    """Returns {companies:[{name,ticker,sector,mentions}], people:[...], money:[...], percents:[...], dates:[...]}."""
    companies = []
    for name, ticker, sector, pat in _gazetteer():
        n = len(pat.findall(text))
        if n:
            companies.append({"name": name, "ticker": ticker, "sector": sector, "mentions": n})
    companies.sort(key=lambda c: -c["mentions"])

    people: Counter = Counter()
    for m in _SPEAKER.finditer(text):
        nm = m.group("name")
        if nm.split()[0] not in {"Question", "Operator", "Prepared", "Participants"}:
            people[nm if not m.group("title") else f"{nm} ({m.group('title').strip()})"] += 1

    return {
        "companies": companies[:8],
        "people": _top(people, 12),
        "money": _top(Counter(m.group(0).strip() for m in _MONEY.finditer(text)), 15),
        "percents": _top(Counter(m.group(0).replace(" ", "") for m in _PERCENT.finditer(text)), 15),
        "dates": _top(Counter(m.group(0) for m in _DATE.finditer(text)), 8),
    }


def infer_primary_company(entities: dict, title: str = "") -> dict | None:
    """The most-mentioned company, with a bonus when it appears in the title."""
    best, best_score = None, 0.0
    for c in entities.get("companies", []):
        score = c["mentions"] + (5 if c["name"].lower() in title.lower() else 0)
        if score > best_score:
            best, best_score = c, score
    return best


def infer_sector(text: str, primary: dict | None) -> str | None:
    if primary:
        return primary["sector"]
    low = text.lower()
    scores = {s: sum(low.count(k) for k in kws) for s, kws in SECTOR_KEYWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] >= 2 else None
