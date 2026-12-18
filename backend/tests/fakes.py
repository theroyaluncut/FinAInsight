"""Test doubles for embeddings."""
import re

import numpy as np

from app.embeddings.base import Embedder, l2_normalize

CONCEPTS = [
    {"ai", "genai", "artificial", "intelligence", "machine", "automation"},
    {"director", "directors", "appointment", "appoint", "chairman", "board"},
    {"margin", "margins", "spread", "profitability"},
    {"deposit", "deposits", "casa", "savings"},
    {"branch", "branches", "distribution", "network"},
    {"fraud", "fraudsters", "mule", "mules", "scam"},
]


class ConceptEmbedder(Embedder):
    """Maps words to a handful of concept dimensions, so paraphrases ('artificial intelligence' ~ 'GenAI') are close."""

    name = "local"
    model = "concept-test"
    external = False
    min_similarity = 0.5

    @property
    def dim(self) -> int:
        return len(CONCEPTS) + 1

    def embed_documents(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for r, t in enumerate(texts):
            for w in re.findall(r"[a-z]+", t.lower()):
                for c, group in enumerate(CONCEPTS):
                    if w in group:
                        out[r, c] += 1.0
            out[r, -1] = 0.05  # keeps vectors non-zero for unrelated text
        return l2_normalize(out)


class FakeExternal(ConceptEmbedder):
    name = "openai"
    model = "fake-external"
    external = True
