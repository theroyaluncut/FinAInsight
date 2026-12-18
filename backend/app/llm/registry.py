from __future__ import annotations

from functools import lru_cache

from app.config import get_settings
from app.llm.base import LLMProvider
from app.llm.extractive import ExtractiveProvider

_override: LLMProvider | None = None


def set_provider_override(p: LLMProvider | None) -> None:
    """Tests/eval can force a specific provider."""
    global _override
    _override = p


@lru_cache
def offline_provider() -> ExtractiveProvider:
    return ExtractiveProvider()


@lru_cache
def _openai() -> LLMProvider:
    from app.llm.openai_provider import OpenAIProvider

    s = get_settings()
    return OpenAIProvider(s.llm_api_key or None, s.summary_model, s.chat_model, s.sentiment_model, s.openai_chat_base_url or None)


def openai_available() -> bool:
    s = get_settings()
    return bool(s.llm_api_key)


def primary_provider() -> LLMProvider:
    if _override is not None:
        return _override
    s = get_settings()
    kind = s.llm_provider.lower()
    if kind == "extractive":
        return offline_provider()
    if kind == "openai" or (kind == "auto" and openai_available()):
        return _openai()
    return offline_provider()


def provider_by_name(name: str) -> LLMProvider:
    if name == "openai":
        return _openai()
    return offline_provider()
