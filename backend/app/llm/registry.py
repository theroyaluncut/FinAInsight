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
def _claude() -> LLMProvider:
    from app.llm.claude import ClaudeProvider

    s = get_settings()
    return ClaudeProvider(s.anthropic_api_key or None, s.summary_model, s.chat_model, s.sentiment_model, s.anthropic_base_url or None)


def claude_available() -> bool:
    import os

    s = get_settings()
    return bool(s.anthropic_api_key or os.environ.get("ANTHROPIC_API_KEY"))


def primary_provider() -> LLMProvider:
    if _override is not None:
        return _override
    s = get_settings()
    kind = s.llm_provider.lower()
    if kind == "extractive":
        return offline_provider()
    if kind == "claude" or (kind == "auto" and claude_available()):
        return _claude()
    return offline_provider()


def provider_by_name(name: str) -> LLMProvider:
    if name == "claude":
        return _claude()
    return offline_provider()
