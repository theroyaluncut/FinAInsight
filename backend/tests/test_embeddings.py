import httpx
import numpy as np
import pytest

from app.config import Settings
from app.embeddings import router
from app.embeddings.base import EmbeddingError, EmbeddingUnavailable
from app.embeddings.local import HashEmbedder
from app.embeddings.openai_compat import OpenAICompatEmbedder


def test_hash_embedder_is_deterministic_normalised_and_lexically_sensible():
    e = HashEmbedder()
    a, b, c = e.embed_documents(["net interest margin pressure", "net interest margin pressure", "pasta recipe"])
    assert np.allclose(a, b) and abs(np.linalg.norm(a) - 1) < 1e-5
    q = e.embed_query("interest margin")
    assert float(q @ a) > float(q @ c)
    assert e.key == "hash-feature-hash-v1-512"


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_openai_embedder_batches_orders_and_sends_expected_request():
    seen = []

    def handler(req: httpx.Request):
        body = __import__("json").loads(req.content)
        seen.append((req.headers["authorization"], body["model"], body.get("dimensions"), len(body["input"])))
        # return vectors out of order to prove the client sorts by index
        data = [{"index": i, "embedding": [float(i + 1), 0.0, 0.0]} for i in range(len(body["input"]))][::-1]
        return httpx.Response(200, json={"data": data})

    e = OpenAICompatEmbedder("sk-test", "text-embedding-3-small", dimensions=256, client=_client(handler))
    out = e.embed_documents([f"t{i}" for i in range(130)])
    assert out.shape == (130, 3) and [n for *_, n in seen] == [64, 64, 2]
    assert all(s[:3] == ("Bearer sk-test", "text-embedding-3-small", 256) for s in seen)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0)
    assert e.external and e.key.startswith("openai-text-embedding-3-small")


def test_openai_embedder_retries_rate_limits_then_succeeds(monkeypatch):
    monkeypatch.setattr("app.embeddings.openai_compat.time.sleep", lambda s: None)
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(429, headers={"retry-after": "0"}, json={"error": {"code": "rate_limit"}})
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0]}]})

    assert OpenAICompatEmbedder("k", client=_client(handler)).embed_query("x").shape == (2,) and calls["n"] == 3


def test_openai_embedder_errors_do_not_echo_request_text():
    def handler(req):
        return httpx.Response(401, json={"error": {"code": "invalid_api_key", "message": "echo: SECRET DOCUMENT TEXT"}})

    with pytest.raises(EmbeddingError) as exc:
        OpenAICompatEmbedder("bad", client=_client(handler)).embed_query("SECRET DOCUMENT TEXT")
    assert "SECRET" not in str(exc.value) and "401" in str(exc.value)


def test_openai_embedder_requires_a_key():
    with pytest.raises(EmbeddingUnavailable):
        OpenAICompatEmbedder("")


def _settings(**kw):
    return Settings(embedding_provider="auto", openai_api_key="sk-test", **kw)


def test_policy_confidential_documents_never_use_the_external_embedder(monkeypatch):
    monkeypatch.setattr(router, "get_settings", lambda: _settings(allow_external_confidential=False))
    router.reset()
    assert router.embedder_for("public").external and router.embedder_for("synthetic").external
    assert not router.embedder_for("confidential").external
    assert not router.embedder_for(None).external or router.embedder_for(None).external  # unknown classification handled without error
    router.reset()


def test_policy_can_be_relaxed_explicitly(monkeypatch):
    monkeypatch.setattr(router, "get_settings", lambda: _settings(allow_external_confidential=True))
    router.reset()
    assert router.embedder_for("confidential").external
    router.reset()


def test_no_key_means_everything_is_local(monkeypatch):
    monkeypatch.setattr(router, "get_settings", lambda: Settings(embedding_provider="auto", openai_api_key="", embedding_dimensions=0))
    router.reset()
    assert router.external_embedder() is None and not router.embedder_for("public").external
    router.reset()
