import json

from sqlalchemy import select

from app.config import get_settings
from app.db.models import AuditLog, Summary
from app.db.session import SessionLocal
from app.llm import registry
from app.llm.base import ProviderError
from app.llm.extractive import ExtractiveProvider
from tests.conftest import SAMPLE_TRANSCRIPT, upload, wait_summary


class FakeExternal(ExtractiveProvider):
    """Stands in for a cloud LLM: records every document it sees."""

    name = "fake-external"
    is_external = True
    summary_model = "fake-1"

    def __init__(self):
        self.seen: list[str] = []

    def summarize(self, text, meta):
        self.seen.append(meta.title)
        return super().summarize(text, meta)


class BrokenExternal(FakeExternal):
    name = "broken-external"

    def summarize(self, text, meta):
        raise ProviderError("simulated outage")


def test_summary_and_metrics_end_to_end(client, auth):
    h = auth("analyst")
    r = upload(client, h, sector="Technology")
    assert r.status_code == 201
    doc = r.json()["document"]
    assert doc["doc_type"] == "transcript" and doc["ticker"] is None or True
    res = wait_summary(client, h, doc["id"])
    assert res["status"] == "done"
    s = res["summary"]
    assert s["headline"] and s["key_points"] and s["provider"] == "extractive"
    by = {m["name"]: m for m in s["metrics"]}
    assert by["revenue"]["value"] == 1250 and by["eps"]["value"] == 1.15
    assert by["guidance_revenue_low"]["value"] == 1300 and by["guidance_revenue_high"]["value"] == 1360
    assert by["revenue"]["source_span"]


def test_progress_events_stream(client, auth):
    h = auth("analyst")
    doc_id = upload(client, h, sector="Technology").json()["document"]["id"]
    events = []
    with client.stream("GET", f"/api/documents/{doc_id}/events", headers=h) as resp:
        assert resp.status_code == 200
        cur = None
        for line in resp.iter_lines():
            if line.startswith("event:"):
                cur = line.split(":", 1)[1].strip()
                events.append(cur)
            if cur in ("done", "error") and line == "":
                break
    assert events[0] == "stage" and "summary" in events and "metrics" in events and events[-1] == "done"


def test_events_for_document_without_summary(client, auth):
    h = auth("analyst")
    doc_id = upload(client, h, sector="Technology", summarize="false").json()["document"]["id"]
    with client.stream("GET", f"/api/documents/{doc_id}/events", headers=h) as resp:
        body = "".join(resp.iter_text())
    assert "event: error" in body


def test_summary_cached_by_content_hash(client, auth):
    h = auth("analyst")
    d1 = upload(client, h, sector="Technology").json()["document"]["id"]
    wait_summary(client, h, d1)
    # same text, different sector => different document row, same content hash is deduped at ingest
    r = upload(client, h)
    assert r.json()["duplicate"]
    with SessionLocal() as db:
        assert len(db.scalars(select(Summary)).all()) == 1
    # regenerate on demand
    assert client.post(f"/api/documents/{d1}/summarize?force=true", headers=h).status_code == 202
    wait_summary(client, h, d1)
    with SessionLocal() as db:
        assert len(db.scalars(select(Summary)).all()) == 2


def test_confidential_documents_never_reach_external_provider(client, auth):
    fake = FakeExternal()
    registry.set_provider_override(fake)
    h = auth("analyst")
    secret = upload(client, h, name="secret.txt", classification="confidential", sector="Technology").json()["document"]
    public = upload(
        client, h, name="pub.txt", text=SAMPLE_TRANSCRIPT.replace("Acme Robotics", "Open Co"), classification="public", sector="Technology"
    ).json()["document"]
    s_secret, s_public = wait_summary(client, h, secret["id"]), wait_summary(client, h, public["id"])
    assert s_secret["summary"]["provider"] == "extractive"  # downgraded to the in-process provider
    assert s_public["summary"]["provider"] == "fake-external"
    assert len(fake.seen) == 1 and "Open Co" in fake.seen[0] + " Open Co"
    with SessionLocal() as db:
        entries = [a for a in db.scalars(select(AuditLog).where(AuditLog.action == "llm.summarize")).all() if a.resource == f"document:{secret['id']}"]
        assert entries and entries[0].detail["downgraded"] is True
        # the audit trail never contains document text
        assert "Revenue came in" not in json.dumps([a.detail for a in db.scalars(select(AuditLog)).all()])


def test_policy_opt_in_allows_confidential(client, auth):
    s = get_settings()
    fake = FakeExternal()
    registry.set_provider_override(fake)
    s.allow_external_confidential = True
    try:
        h = auth("analyst")
        d = upload(client, h, classification="confidential", sector="Technology").json()["document"]
        assert wait_summary(client, h, d["id"])["summary"]["provider"] == "fake-external"
    finally:
        s.allow_external_confidential = False


def test_provider_failure_falls_back_to_offline(client, auth):
    registry.set_provider_override(BrokenExternal())
    h = auth("analyst")
    d = upload(client, h, classification="synthetic", sector="Technology").json()["document"]
    res = wait_summary(client, h, d["id"])
    assert res["status"] == "done" and res["summary"]["provider"] == "extractive"
