from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any


class MarketDataError(RuntimeError):
    pass


@dataclass
class Quote:
    symbol: str
    price: float
    change: float
    change_pct: float
    open: float | None
    high: float | None
    low: float | None
    prev_close: float | None
    currency: str
    as_of: str
    source: str
    simulated: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Fundamentals:
    symbol: str
    name: str | None = None
    market_cap_m: float | None = None
    pe_ttm: float | None = None
    eps_ttm: float | None = None
    beta: float | None = None
    week52_high: float | None = None
    week52_low: float | None = None
    source: str = ""
    simulated: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Bar:
    date: str
    close: float


@dataclass
class History:
    symbol: str
    bars: list[Bar] = field(default_factory=list)
    source: str = ""
    simulated: bool = False

    def to_dict(self) -> dict:
        return {"symbol": self.symbol, "source": self.source, "simulated": self.simulated, "bars": [asdict(b) for b in self.bars]}


class MarketDataProvider(ABC):
    """Swap point for licensed feeds (Bloomberg B-PIPE / Refinitiv RDP): implement these three methods."""

    name: str

    @abstractmethod
    def get_quote(self, symbol: str) -> Quote: ...

    @abstractmethod
    def get_fundamentals(self, symbol: str) -> Fundamentals: ...

    @abstractmethod
    def get_history(self, symbol: str, days: int = 90) -> History: ...


class TTLCache:
    """Thread-safe TTL cache with per-key locks so concurrent misses trigger one upstream call."""

    def __init__(self, max_items: int = 2048) -> None:
        self._data: dict[str, tuple[float, Any]] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()
        self._max = max_items

    def get_or_set(self, key: str, ttl: float, fn: Callable[[], Any]) -> Any:
        now = time.monotonic()
        hit = self._data.get(key)
        if hit and hit[0] > now:
            return hit[1]
        with self._guard:
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:
            hit = self._data.get(key)
            if hit and hit[0] > time.monotonic():
                return hit[1]
            value = fn()
            with self._guard:
                if len(self._data) >= self._max:
                    for k in sorted(self._data, key=lambda k: self._data[k][0])[: self._max // 4]:
                        self._data.pop(k, None)
                self._data[key] = (time.monotonic() + ttl, value)
            return value

    def clear(self) -> None:
        with self._guard:
            self._data.clear()
