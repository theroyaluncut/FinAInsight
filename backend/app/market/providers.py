"""Free-tier real market-data adapters (development stand-ins for licensed Bloomberg/Refinitiv feeds)."""
from __future__ import annotations

from datetime import datetime, timezone

import httpx

from app.market.base import Bar, Fundamentals, History, MarketDataError, MarketDataProvider, Quote

_UA = {"User-Agent": "Mozilla/5.0 (compatible; FinAInsight/1.0)"}
_TIMEOUT = httpx.Timeout(5.0, connect=3.0)


def _get_json(url: str, params: dict | None = None, headers: dict | None = None) -> dict:
    try:
        r = httpx.get(url, params=params, headers=headers or _UA, timeout=_TIMEOUT, follow_redirects=True)
    except httpx.HTTPError as exc:
        raise MarketDataError(f"network error: {exc.__class__.__name__}") from exc
    if r.status_code == 429:
        raise MarketDataError("rate limited")
    if r.status_code >= 400:
        raise MarketDataError(f"HTTP {r.status_code}")
    try:
        return r.json()
    except ValueError as exc:
        raise MarketDataError("invalid JSON from provider") from exc


class YahooProvider(MarketDataProvider):
    """Keyless. Unofficial public chart endpoint: for development only."""

    name = "yahoo"
    BASE = "https://query1.finance.yahoo.com/v8/finance/chart/"

    def _chart(self, symbol: str, rng: str, interval: str = "1d") -> dict:
        data = _get_json(self.BASE + symbol, {"range": rng, "interval": interval})
        res = (data.get("chart") or {}).get("result")
        if not res:
            raise MarketDataError(f"unknown symbol {symbol}")
        return res[0]

    def get_quote(self, symbol: str) -> Quote:
        meta = self._chart(symbol, "5d")["meta"]
        price = meta.get("regularMarketPrice")
        prev = meta.get("chartPreviousClose") or meta.get("previousClose")
        if price is None or not prev:
            raise MarketDataError("incomplete quote")
        return Quote(
            symbol=symbol, price=round(price, 2), change=round(price - prev, 2), change_pct=round((price / prev - 1) * 100, 2),
            open=None, high=meta.get("regularMarketDayHigh"), low=meta.get("regularMarketDayLow"), prev_close=round(prev, 2),
            currency=meta.get("currency", "USD"),
            as_of=datetime.fromtimestamp(meta.get("regularMarketTime", 0), timezone.utc).isoformat(timespec="seconds"),
            source=self.name,
        )

    def get_fundamentals(self, symbol: str) -> Fundamentals:
        meta = self._chart(symbol, "1y")["meta"]
        return Fundamentals(
            symbol=symbol, name=meta.get("longName") or meta.get("shortName"),
            week52_high=meta.get("fiftyTwoWeekHigh"), week52_low=meta.get("fiftyTwoWeekLow"), source=self.name,
        )

    def get_history(self, symbol: str, days: int = 90) -> History:
        rng = "1mo" if days <= 30 else "3mo" if days <= 90 else "6mo" if days <= 180 else "1y"
        res = self._chart(symbol, rng)
        ts = res.get("timestamp") or []
        closes = ((res.get("indicators") or {}).get("quote") or [{}])[0].get("close") or []
        bars = [
            Bar(datetime.fromtimestamp(t, timezone.utc).date().isoformat(), round(c, 2))
            for t, c in zip(ts, closes) if c is not None
        ]
        if not bars:
            raise MarketDataError("no history")
        return History(symbol, bars[-days:], source=self.name)


class FinnhubProvider(MarketDataProvider):
    """Free tier (60 calls/min). Quotes + fundamentals; history is delegated to Yahoo (candles are a paid endpoint)."""

    name = "finnhub"
    BASE = "https://finnhub.io/api/v1"

    def __init__(self, api_key: str, history_provider: MarketDataProvider | None = None) -> None:
        self.key = api_key
        self._hist = history_provider or YahooProvider()

    def _call(self, path: str, **params) -> dict:
        return _get_json(f"{self.BASE}{path}", {**params, "token": self.key}, headers={})

    def get_quote(self, symbol: str) -> Quote:
        d = self._call("/quote", symbol=symbol)
        if not d.get("c"):
            raise MarketDataError(f"no quote for {symbol}")
        return Quote(
            symbol=symbol, price=d["c"], change=d.get("d") or 0.0, change_pct=d.get("dp") or 0.0, open=d.get("o"),
            high=d.get("h"), low=d.get("l"), prev_close=d.get("pc"), currency="USD",
            as_of=datetime.fromtimestamp(d.get("t") or 0, timezone.utc).isoformat(timespec="seconds"), source=self.name,
        )

    def get_fundamentals(self, symbol: str) -> Fundamentals:
        m = self._call("/stock/metric", symbol=symbol, metric="all").get("metric") or {}
        try:
            name = self._call("/stock/profile2", symbol=symbol).get("name")
        except MarketDataError:
            name = None
        return Fundamentals(
            symbol=symbol, name=name, market_cap_m=m.get("marketCapitalization"),
            pe_ttm=m.get("peBasicExclExtraTTM") or m.get("peTTM"), eps_ttm=m.get("epsTTM"), beta=m.get("beta"),
            week52_high=m.get("52WeekHigh"), week52_low=m.get("52WeekLow"), source=self.name,
        )

    def get_history(self, symbol: str, days: int = 90) -> History:
        return self._hist.get_history(symbol, days)
