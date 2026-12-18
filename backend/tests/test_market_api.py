import time

import pytest

from app.config import get_settings
from app.market.base import Fundamentals, History, MarketDataError, MarketDataProvider, Quote, TTLCache
from app.market.service import MarketService, set_market_service
from app.market.simulated import SimulatedProvider
from tests.conftest import upload, wait_summary


class CountingProvider(MarketDataProvider):
    name = "counting"

    def __init__(self, fail: bool = False):
        self.calls = 0
        self.fail = fail

    def get_quote(self, symbol):
        self.calls += 1
        if self.fail:
            raise MarketDataError("boom")
        return Quote(symbol, 100.0, 1.0, 1.0, 99, 101, 98, 99.0, "USD", "2026-12-18T00:00:00+00:00", self.name)

    def get_fundamentals(self, symbol):
        return Fundamentals(symbol, name="Real Co", pe_ttm=20.0, week52_high=120, week52_low=80, market_cap_m=1e5, source=self.name)

    def get_history(self, symbol, days=90):
        return History(symbol, [], source=self.name)


def test_quotes_are_cached(monkeypatch):
    p = CountingProvider()
    svc = MarketService(real=p)
    for _ in range(5):
        assert svc.quote("AAPL").price == 100.0
    assert p.calls == 1


def test_ttl_expiry():
    cache, calls = TTLCache(), []
    for _ in range(2):
        cache.get_or_set("k", 0.05, lambda: calls.append(1) or 1)
    time.sleep(0.08)
    cache.get_or_set("k", 0.05, lambda: calls.append(1) or 1)
    assert len(calls) == 2


def test_synthetic_tickers_use_simulated_feed_only():
    p = CountingProvider()
    q = MarketService(real=p).quote("NMBZ")  # fictional ticker: must never hit a real provider
    assert p.calls == 0 and q.simulated is True and q.source == "simulated"


def test_failing_real_provider_falls_back_flagged_simulated():
    q = MarketService(real=CountingProvider(fail=True)).quote("AAPL")
    assert q.simulated is True


def test_invalid_symbols_rejected(client, auth):
    h = auth("pm")
    for bad in ["../etc", "A B", "WAYTOOLONGSYMBOL1", "$$", "a;b"]:
        assert client.get(f"/api/market/{bad}/quote", headers=h).status_code in (404, 422), bad
    assert client.get("/api/market/aapl/quote", headers=h).status_code == 200  # normalised


def test_simulated_feed_is_deterministic_and_sane():
    sim = SimulatedProvider()
    h1, h2 = sim.get_history("NMBZ", 60), sim.get_history("NMBZ", 60)
    assert h1.bars == h2.bars and len(h1.bars) == 60 and all(b.close > 0 for b in h1.bars)
    q = sim.get_quote("NMBZ")
    assert q.price > 0 and q.simulated


def test_market_endpoints(client, auth):
    h = auth("analyst")
    q = client.get("/api/market/NMBZ/quote", headers=h).json()
    assert q["symbol"] == "NMBZ" and q["simulated"] is True
    assert client.get("/api/market/NMBZ/fundamentals", headers=h).json()["pe_ttm"] > 0
    hist = client.get("/api/market/NMBZ/history", headers=h, params={"days": 30}).json()
    assert len(hist["bars"]) == 30
    assert client.get("/api/market/NMBZ/history", headers=h, params={"days": 9999}).status_code == 422


def test_document_enrichment_compares_reported_to_live(client, auth):
    set_market_service(MarketService(real=CountingProvider()))
    h = auth("analyst")
    d = upload(client, h, ticker="ACMZ", sector="Technology").json()["document"]
    wait_summary(client, h, d["id"])
    e = client.get(f"/api/documents/{d['id']}/enrichment", headers=h).json()
    assert e["available"] and e["quote"]["price"] == 100.0
    implied = next(c for c in e["comparisons"] if c["label"].startswith("P/E implied"))
    assert implied["reported"] == pytest.approx(100.0 / (1.15 * 4), abs=0.1) and implied["live"] == 20.0
    # a document with no ticker degrades gracefully
    d2 = upload(client, h, name="n.txt", text="Some company update with no known issuer. Revenue was $5.0 million.\n" * 3, sector="Technology").json()["document"]
    assert client.get(f"/api/documents/{d2['id']}/enrichment", headers=h).json()["available"] is False


def test_sentiment_overview_respects_filters_and_entitlements(client, auth):
    h = auth("analyst")
    upload(client, h, sector="Technology", published_date="2026-10-01")
    upload(client, h, name="h.txt", text="Weak results and declining demand; mounting pressure and a restructuring charge.\n" * 4, sector="Healthcare", published_date="2026-11-01")
    ov = client.get("/api/sentiment/overview", headers=h).json()
    assert ov["kpis"]["documents"] == 2 and {s["sector"] for s in ov["by_sector"]} == {"Technology", "Healthcare"}
    assert ov["trend"] and ov["companies"] is not None
    only = client.get("/api/sentiment/overview", headers=h, params={"sector": "Healthcare"}).json()
    assert only["kpis"]["documents"] == 1 and only["kpis"]["negative"] == 1.0
    dated = client.get("/api/sentiment/overview", headers=h, params={"date_from": "2026-10-15"}).json()
    assert dated["kpis"]["documents"] == 1
    restricted = client.get("/api/sentiment/overview", headers=auth("tech")).json()
    assert {s["sector"] for s in restricted["by_sector"]} == {"Technology"}
    assert get_settings().max_upload_mb > 0
