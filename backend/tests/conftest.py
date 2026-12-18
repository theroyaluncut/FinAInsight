import os
import sys
import tempfile
from pathlib import Path

_tmp = tempfile.mkdtemp(prefix="finainsight-test-")
os.environ.update(
    DATABASE_URL=f"sqlite:///{Path(_tmp, 'test.db').as_posix()}",
    SECRET_KEY="test-secret-key-that-is-long-enough-for-hs256-0123456789",
    LLM_PROVIDER="extractive",
    MARKET_PROVIDER="simulated",
    ANTHROPIC_API_KEY="",
    ALLOW_EXTERNAL_CONFIDENTIAL="false",
    EMBEDDING_PROVIDER="hash",  # deterministic, no model download, no network
    OPENAI_API_KEY="",
    CHROMA_PATH=Path(_tmp, "chroma").as_posix(),
)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "synthetic"))

import time  # noqa: E402

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.core.security import hash_password, login_throttle  # noqa: E402
from app.db import models  # noqa: E402
from app.db.session import Base, SessionLocal, engine  # noqa: E402
from app.llm import registry  # noqa: E402
from app.main import app  # noqa: E402
from app.market.service import MarketService, set_market_service  # noqa: E402
from app.services import retrieval  # noqa: E402

PASSWORDS = {"admin": "Admin!pass2026", "analyst": "Analyst!pass2026", "pm": "Pm!pass2026", "tech": "Tech!pass2026"}


@pytest.fixture(autouse=True)
def fresh_db():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        for key, email, role, sectors in [
            ("admin", "admin@t.local", "admin", []),
            ("analyst", "analyst@t.local", "analyst", []),
            ("pm", "pm@t.local", "pm", []),
            ("tech", "tech@t.local", "analyst", ["Technology"]),
        ]:
            db.add(models.User(email=email, name=key, role=role, sectors=sectors, password_hash=hash_password(PASSWORDS[key])))
        db.commit()
    login_throttle._fails.clear()
    from app.services.summarizer import bus

    bus._events.clear()
    retrieval.invalidate()
    from app.embeddings import router as embedding_router
    from app.vector import store as vector_store

    embedding_router.reset()
    vector_store.drop_all()  # chunk ids restart with every test database
    registry.set_provider_override(None)
    set_market_service(MarketService(real=None))
    yield


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def auth(client):
    cache: dict[str, dict] = {}

    def headers(who: str) -> dict:
        if who not in cache:
            email = {"admin": "admin@t.local", "analyst": "analyst@t.local", "pm": "pm@t.local", "tech": "tech@t.local"}[who]
            r = client.post("/api/auth/login", json={"email": email, "password": PASSWORDS[who]})
            assert r.status_code == 200, r.text
            cache[who] = {"Authorization": f"Bearer {r.json()['access_token']}"}
        return cache[who]

    return headers


SAMPLE_TRANSCRIPT = """Acme Robotics (ACMZ) Q3 2026 Earnings Call Transcript
Date: November 10, 2026

Operator: Welcome to the Acme Robotics third quarter 2026 earnings call.
Jane Doe, Chief Executive Officer: We delivered a strong quarter with record demand. We signed a multi-year agreement worth $120 million.
John Roe, Chief Financial Officer: Revenue came in at $1.25 billion, up 14.5% compared to the same quarter a year ago. Gross margin was 41.2% for the quarter. Net income came in at $210.4 million and diluted EPS was $1.15. We generated free cash flow of $180.0 million.
John Roe, Chief Financial Officer: For the fourth quarter, we expect revenue between $1.30 billion and $1.36 billion.

Question-and-Answer Session

Operator: Our first question comes from Sam Lee with Fjord Capital.
Sam Lee, Fjord Capital: How is demand trending?
Jane Doe, Chief Executive Officer: Demand remains healthy across our robotics customers.
"""


def upload(client, headers, name="acme.txt", text=SAMPLE_TRANSCRIPT, **form):
    data = {"classification": "synthetic", **form}
    return client.post("/api/documents", headers=headers, files={"file": (name, text.encode(), "text/plain")}, data=data)


def wait_summary(client, headers, doc_id, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        r = client.get(f"/api/documents/{doc_id}/summary", headers=headers).json()
        if r["status"] in ("done", "failed"):
            return r
        time.sleep(0.1)
    raise AssertionError("summary did not finish")
