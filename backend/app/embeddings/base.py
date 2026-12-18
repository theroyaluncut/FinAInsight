"""Embedding providers. Every provider returns L2-normalised float32 vectors so cosine similarity is a dot product."""
from __future__ import annotations

import re
from abc import ABC, abstractmethod

import numpy as np


class EmbeddingError(RuntimeError):
    """The provider failed (network, quota, bad response). Callers degrade to keyword search."""


class EmbeddingUnavailable(EmbeddingError):
    """The provider cannot be used at all in this environment (no key, model files missing)."""


def l2_normalize(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.clip(n, 1e-12, None)


class Embedder(ABC):
    name: str = "base"  # provider family: openai | local | hash
    model: str = ""
    external: bool = False  # True when text leaves this machine
    min_similarity: float = 0.3  # cosine below which a purely-semantic hit is not treated as relevant
    degraded: bool = False  # True for stand-ins used when the intended provider is unavailable
    max_chars: int | None = None  # text budget per vector; longer chunks are embedded as several child passages (None = no limit)

    @property
    def dim(self) -> int | None:
        return None

    @property
    def key(self) -> str:
        """Identifies the embedding space. Vectors from different keys are never mixed in one Chroma collection."""
        raw = f"{self.name}-{self.model}" + (f"-{self.dim}" if self.dim else "")
        return re.sub(r"[^A-Za-z0-9._-]+", "-", raw).strip("-.")[:50]

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]

    def describe(self) -> dict:
        return {"provider": self.name, "model": self.model, "external": self.external, "dim": self.dim, "degraded": self.degraded, "key": self.key}
