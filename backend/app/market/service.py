"""Cached market-data facade used by the API and chat.

Routing: fictional (synthetic) tickers always use the simulated feed. Real tickers use the configured
free provider; if it fails the response falls back to the simulated feed, clearly flagged `simulated`.
Only ticker symbols are ever sent to a market-data provider - never document text.
"""
from __future__ import annotations

import logging
import re

from app.config import get_settings
from app.ingest.entities import synthetic_tickers
from app.market.base import Fundamentals, History, MarketDataError, MarketDataProvider, Quote, TTLCache
from app.market.providers import FinnhubProvider, YahooProvider
from app.market.simulated import SimulatedProvider

log = logging.getLogger("finainsight.market")
_SYMBOL = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")


class MarketService:
    def __init__(self, real: MarketDataProvider | None, simulated: MarketDataProvider | None = None):
        self.real = real
        self.sim = simulated or SimulatedProvider()
        self.cache = TTLCache()

    @staticmethod
    def normalize(symbol: str) -> str:
        s = symbol.strip().upper()
        if not _SYMBOL.match(s):
            raise ValueError("Invalid ticker symbol")
        return s

    def _provider_for(self, symbol: str) -> MarketDataProvider | None:
        if symbol in synthetic_tickers():
            return self.sim
        return self.real

    def _call(self, kind: str, symbol: str, ttl: float, method: str, *args):
        symbol = self.normalize(symbol)

        def fetch():
            prov = self._provider_for(symbol) or self.sim
            try:
                return getattr(prov, method)(symbol, *args)
            except MarketDataError as exc:
                log.warning("%s %s failed on %s: %s; using simulated feed", kind, symbol, prov.name, exc)
                return getattr(self.sim, method)(symbol, *args)

        return self.cache.get_or_set(f"{kind}:{symbol}:{args}", ttl, fetch)

    def quote(self, symbol: str) -> Quote:
        return self._call("quote", symbol, get_settings().quote_ttl_seconds, "get_quote")

    def fundamentals(self, symbol: str) -> Fundamentals:
        return self._call("fund", symbol, get_settings().history_ttl_seconds, "get_fundamentals")

    def history(self, symbol: str, days: int = 90) -> History:
        return self._call("hist", symbol, get_settings().history_ttl_seconds, "get_history", days)


_service: MarketService | None = None


def build_service() -> MarketService:
    s = get_settings()
    kind = s.market_provider.lower()
    real: MarketDataProvider | None
    if kind == "simulated":
        real = None
    elif kind == "yahoo":
        real = YahooProvider()
    elif kind == "finnhub" or (kind == "auto" and s.finnhub_api_key):
        real = FinnhubProvider(s.finnhub_api_key) if s.finnhub_api_key else YahooProvider()
    else:
        real = YahooProvider()
    return MarketService(real)


def get_market_service() -> MarketService:
    global _service
    if _service is None:
        _service = build_service()
    return _service


def set_market_service(svc: MarketService | None) -> None:
    global _service
    _service = svc
