"""Local embeddings that never leave the machine.

* `MiniLMEmbedder` runs all-MiniLM-L6-v2 (384-d) with onnxruntime, using the model files Chroma caches
  (`~/.cache/chroma/onnx_models/all-MiniLM-L6-v2/onnx`). `python -m app.embeddings.fetch` downloads them.
* `HashEmbedder` is a deterministic feature-hashing stand-in (lexical, no model). It keeps the app and tests working with no
  download, but it is NOT semantic and is flagged `degraded` when it substitutes for a real model.
"""
from __future__ import annotations

import logging
import re
import threading
import zlib
from pathlib import Path

import numpy as np

from app.embeddings.base import Embedder, EmbeddingUnavailable, l2_normalize

log = logging.getLogger("finainsight.embeddings")
MODEL_SUBDIR = Path.home() / ".cache" / "chroma" / "onnx_models" / "all-MiniLM-L6-v2" / "onnx"


class MiniLMEmbedder(Embedder):
    name = "local"
    model = "all-MiniLM-L6-v2"
    external = False
    min_similarity = 0.40  # chosen on the dev questions: keeps the in-scope ones, rejects most off-topic ones (see eval/retrieval_eval.py)
    MAX_TOKENS = 256
    max_chars = 600  # ~140 tokens of passage + ~80 tokens of context line stay inside the 256-token window; longer text is split
    BATCH = 32

    def __init__(self, model_dir: str | Path | None = None) -> None:
        self._dir = Path(model_dir) if model_dir else MODEL_SUBDIR
        self._lock = threading.Lock()
        self._sess = None
        self._tok = None

    @property
    def dim(self) -> int:
        return 384

    def _load(self) -> None:
        if self._sess is not None:
            return
        with self._lock:
            if self._sess is not None:
                return
            model, tok = self._dir / "model.onnx", self._dir / "tokenizer.json"
            if not model.exists() or not tok.exists():
                raise EmbeddingUnavailable(f"local embedding model not found in {self._dir} (run: python -m app.embeddings.fetch)")
            try:
                import onnxruntime as ort
                from tokenizers import Tokenizer
            except ImportError as exc:  # pragma: no cover - dependency problem
                raise EmbeddingUnavailable(f"onnxruntime/tokenizers not installed: {exc}") from exc
            t = Tokenizer.from_file(str(tok))
            t.no_padding()
            t.enable_truncation(max_length=self.MAX_TOKENS)
            so = ort.SessionOptions()
            so.log_severity_level = 3
            self._tok = t
            self._sess = ort.InferenceSession(str(model), sess_options=so, providers=["CPUExecutionProvider"])

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        self._load()
        out = []
        for i in range(0, len(texts), self.BATCH):
            enc = self._tok.encode_batch(texts[i : i + self.BATCH])
            width = max(len(e.ids) for e in enc)
            ids = np.zeros((len(enc), width), dtype=np.int64)
            mask = np.zeros_like(ids)
            for r, e in enumerate(enc):
                ids[r, : len(e.ids)] = e.ids
                mask[r, : len(e.ids)] = 1
            hidden = self._sess.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)})[0]
            m = mask[..., None].astype(np.float32)
            out.append((hidden * m).sum(1) / np.clip(m.sum(1), 1e-9, None))
        return l2_normalize(np.vstack(out))


_TOKEN = re.compile(r"[a-z0-9]+")


class HashEmbedder(Embedder):
    """Signed feature hashing of unigrams + bigrams (sublinear tf). Deterministic across runs and platforms (crc32)."""

    name = "hash"
    model = "feature-hash-v1"
    external = False
    min_similarity = 0.35

    def __init__(self, dim: int = 512, degraded: bool = False) -> None:
        self._dim = dim
        self.degraded = degraded

    @property
    def dim(self) -> int:
        return self._dim

    def _vec(self, text: str) -> np.ndarray:
        toks = _TOKEN.findall(text.lower())
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        v = np.zeros(self._dim, dtype=np.float32)
        counts: dict[str, int] = {}
        for f in feats:
            counts[f] = counts.get(f, 0) + 1
        for f, c in counts.items():
            h = zlib.crc32(f.encode("utf-8"))
            v[h % self._dim] += (1.0 if (h >> 31) & 1 else -1.0) * (1.0 + np.log(c))
        return v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return l2_normalize(np.vstack([self._vec(t) for t in texts]))
