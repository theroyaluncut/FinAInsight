"""OpenAI-compatible embeddings (default model: text-embedding-3-small) over plain HTTPS.

Document text is sent to the provider, so the router only uses this for documents the privacy policy allows to leave the machine.
Request bodies are never logged.
"""
from __future__ import annotations

import logging
import time

import httpx
import numpy as np

from app.embeddings.base import Embedder, EmbeddingError, EmbeddingUnavailable, l2_normalize

log = logging.getLogger("finainsight.embeddings")

BATCH = 64
MAX_CHARS_PER_INPUT = 8000  # ~2k tokens; chunks are far smaller, this only guards pathological input


class OpenAICompatEmbedder(Embedder):
    name = "openai"
    external = True
    min_similarity = 0.30

    def __init__(self, api_key: str, model: str = "text-embedding-3-small", base_url: str = "https://api.openai.com/v1",
                 dimensions: int = 0, timeout: float = 20.0, client: httpx.Client | None = None, max_retries: int = 3) -> None:
        if not api_key:
            raise EmbeddingUnavailable("OPENAI_API_KEY is not set")
        self.model = model
        self._dimensions = dimensions or None
        self._url = base_url.rstrip("/") + "/embeddings"
        self._key = api_key
        self._client = client or httpx.Client(timeout=timeout)
        self._retries = max_retries
        self._dim: int | None = dimensions or (1536 if "3-small" in model or "ada" in model else 3072 if "3-large" in model else None)

    @property
    def dim(self) -> int | None:
        return self._dim

    def _post(self, batch: list[str]) -> list[list[float]]:
        payload: dict = {"model": self.model, "input": batch}
        if self._dimensions:
            payload["dimensions"] = self._dimensions
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"}
        delay = 1.0
        for attempt in range(self._retries + 1):
            try:
                r = self._client.post(self._url, json=payload, headers=headers)
            except httpx.HTTPError as exc:
                if attempt == self._retries:
                    raise EmbeddingError(f"embedding request failed: {type(exc).__name__}") from exc
                time.sleep(delay)
                delay *= 2
                continue
            if r.status_code == 200:
                data = r.json().get("data") or []
                if len(data) != len(batch):
                    raise EmbeddingError("embedding response had an unexpected number of vectors")
                return [d["embedding"] for d in sorted(data, key=lambda d: d["index"])]
            if r.status_code in (429, 500, 502, 503, 504) and attempt < self._retries:
                wait = float(r.headers.get("retry-after", delay)) if r.headers.get("retry-after", "").replace(".", "").isdigit() else delay
                time.sleep(min(wait, 20))
                delay *= 2
                continue
            # Never echo the body: it can contain request text. The error type/code is enough to act on.
            code = ""
            try:
                code = (r.json().get("error") or {}).get("code") or ""
            except ValueError:
                pass
            raise EmbeddingError(f"embedding provider returned HTTP {r.status_code} {code}".strip())
        raise EmbeddingError("embedding request failed")

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim or 0), dtype=np.float32)
        out: list[list[float]] = []
        for i in range(0, len(texts), BATCH):
            out.extend(self._post([t[:MAX_CHARS_PER_INPUT] or " " for t in texts[i : i + BATCH]]))
        arr = l2_normalize(np.array(out, dtype=np.float32))
        self._dim = arr.shape[1]
        return arr
