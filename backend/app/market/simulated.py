"""Deterministic simulated market feed.

Used for the fictional tickers in the synthetic corpus (they have no real market) and as the
last-resort fallback when a real provider is unreachable. Always flagged `simulated=True`.
"""
from __future__ import annotations

import hashlib
import math
import random
import time
from datetime import date, datetime, timedelta, timezone

from app.market.base import Bar, Fundamentals, History, MarketDataProvider, Quote


def _seed(*parts: object) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


class SimulatedProvider(MarketDataProvider):
    name = "simulated"

    def _base_price(self, symbol: str) -> float:
        return 20 + (_seed(symbol, "base") % 38000) / 100.0

    def _closes(self, symbol: str, days: int) -> list[tuple[date, float]]:
        end = date.today()
        rng = random.Random(_seed(symbol, "walk"))
        vol = 0.012 + (_seed(symbol, "vol") % 100) / 10000.0
        drift = ((_seed(symbol, "drift") % 200) - 100) / 100000.0
        # walk a fixed 400 days back from a fixed anchor so values don't change day to day
        anchor = date(2026, 1, 1)
        p = self._base_price(symbol)
        series: dict[date, float] = {}
        d = anchor - timedelta(days=400)
        while d <= max(end, anchor):
            if d.weekday() < 5:
                p *= math.exp(drift + vol * rng.gauss(0, 1))
                series[d] = p
            d += timedelta(days=1)
        days_sorted = sorted(k for k in series if k <= end)[-days:]
        return [(k, series[k]) for k in days_sorted]

    def get_history(self, symbol: str, days: int = 90) -> History:
        bars = [Bar(d.isoformat(), round(c, 2)) for d, c in self._closes(symbol, days)]
        return History(symbol, bars, source=self.name, simulated=True)

    def get_quote(self, symbol: str) -> Quote:
        closes = self._closes(symbol, 3)
        prev = closes[-2][1] if len(closes) >= 2 else closes[-1][1]
        base = closes[-1][1]
        bucket = int(time.time() // 15)
        r = random.Random(_seed(symbol, bucket))
        price = base * (1 + r.gauss(0, 0.002))
        high = max(price, base) * (1 + abs(r.gauss(0, 0.002)))
        low = min(price, base) * (1 - abs(r.gauss(0, 0.002)))
        return Quote(
            symbol=symbol, price=round(price, 2), change=round(price - prev, 2),
            change_pct=round((price / prev - 1) * 100, 2), open=round(base, 2), high=round(high, 2), low=round(low, 2),
            prev_close=round(prev, 2), currency="USD", as_of=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            source=self.name, simulated=True,
        )

    def get_fundamentals(self, symbol: str) -> Fundamentals:
        closes = [c for _, c in self._closes(symbol, 252)]
        price = closes[-1]
        eps = round(price / (12 + (_seed(symbol, "pe") % 2400) / 100.0), 2)
        return Fundamentals(
            symbol=symbol, name=None, market_cap_m=round(price * (80 + _seed(symbol, "sh") % 1800), 0),
            pe_ttm=round(price / eps, 1) if eps else None, eps_ttm=eps, beta=round(0.6 + (_seed(symbol, "b") % 100) / 100, 2),
            week52_high=round(max(closes), 2), week52_low=round(min(closes), 2), source=self.name, simulated=True,
        )
