from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

PROMPT_VERSION = "v1"

# canonical metric name -> (display label, unit)
METRIC_CATALOG: dict[str, tuple[str, str]] = {
    "revenue": ("Revenue", "USD_m"),
    "net_income": ("Net income", "USD_m"),
    "eps": ("Diluted EPS", "USD"),
    "gross_margin": ("Gross margin", "pct"),
    "operating_margin": ("Operating margin", "pct"),
    "revenue_growth_yoy": ("Revenue growth (YoY)", "pct"),
    "free_cash_flow": ("Free cash flow", "USD_m"),
    "guidance_revenue_low": ("Guided revenue (low)", "USD_m"),
    "guidance_revenue_high": ("Guided revenue (high)", "USD_m"),
}


class ProviderError(RuntimeError):
    """The provider could not produce a usable result (callers fall back to the offline provider)."""


class ProviderRefusal(ProviderError):
    pass


@dataclass
class MetricOut:
    name: str
    value: float
    unit: str
    period: str | None = None
    source_span: str | None = None


@dataclass
class SummaryOut:
    headline: str
    key_points: list[str]
    risks: list[str] = field(default_factory=list)
    guidance: list[str] = field(default_factory=list)
    sentiment_label: str = "neutral"
    sentiment_score: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class DocMeta:
    title: str = ""
    doc_type: str = "other"
    company: str | None = None
    ticker: str | None = None
    sector: str | None = None
    period: str | None = None
    published: str | None = None


@dataclass
class ChatContext:
    ref: int
    doc_id: int
    title: str
    company: str | None
    date: str | None
    section: str | None
    text: str


class AnswerStream:
    """Iterable of text chunks; `usage` is filled when iteration finishes."""

    def __init__(self, factory: Callable[[AnswerStream], Iterator[str]]):
        self.usage = {"input_tokens": 0, "output_tokens": 0}
        self._it = factory(self)

    def __iter__(self) -> Iterator[str]:
        return self._it


class LLMProvider(ABC):
    name: str
    is_external: bool = False
    summary_model: str = ""
    chat_model: str = ""
    sentiment_model: str = ""

    @abstractmethod
    def summarize(self, text: str, meta: DocMeta) -> SummaryOut: ...

    @abstractmethod
    def merge_summaries(self, parts: list[SummaryOut], meta: DocMeta) -> SummaryOut: ...

    @abstractmethod
    def extract_metrics(self, text: str, meta: DocMeta) -> list[MetricOut]: ...

    @abstractmethod
    def classify_sentiment(self, texts: list[str]) -> list[tuple[str, float]]: ...

    @abstractmethod
    def answer(
        self,
        question: str,
        contexts: list[ChatContext],
        history: list[tuple[str, str]],
        market_note: str | None,
    ) -> AnswerStream: ...
