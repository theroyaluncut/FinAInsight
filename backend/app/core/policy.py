"""Data-handling policy gate.

Proprietary ("confidential") content must not leave the firm's boundary. Before any LLM call the
document classification is checked: external providers are replaced by the in-process offline
provider unless the deployment has explicitly opted in (ALLOW_EXTERNAL_CONFIDENTIAL=true, e.g.
under an enterprise zero-retention agreement).
"""
from dataclasses import dataclass

from app.config import get_settings
from app.llm.base import LLMProvider
from app.llm.registry import offline_provider, primary_provider


@dataclass
class ProviderDecision:
    provider: LLMProvider
    downgraded: bool
    reason: str | None = None


def resolve_provider(classification: str | None) -> ProviderDecision:
    p = primary_provider()
    if p.is_external and classification == "confidential" and not get_settings().allow_external_confidential:
        return ProviderDecision(offline_provider(), True, "confidential content is not sent to external providers")
    return ProviderDecision(p, False)


def resolve_provider_for_many(classifications: list[str | None]) -> ProviderDecision:
    """Strictest classification wins (used by chat, which mixes several documents)."""
    if any(c == "confidential" for c in classifications):
        return resolve_provider("confidential")
    return resolve_provider(classifications[0] if classifications else None)
