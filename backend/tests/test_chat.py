import json

from tests.conftest import SAMPLE_TRANSCRIPT, upload, wait_summary

HEALTH = """Meridian Biotherapeutics (MRDZ) Q3 2026 update
Date: November 12, 2026

Jane Poe, Chief Executive Officer: Our lead therapy received FDA approval for the oncology indication, a milestone for patients.
Max Poe, Chief Financial Officer: Revenue was $410.0 million, up 31.0% year over year. Gross margin was 82.0%.
"""


def parse_sse(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        ev, data = None, None
        for line in block.split("\n"):
            if line.startswith("event:"):
                ev = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data = json.loads(line.split(":", 1)[1].strip())
        if ev:
            out.append((ev, data))
    return out


def ask(client, headers, session_id, question, **extra):
    r = client.post(f"/api/chat/sessions/{session_id}/messages", headers=headers, json={"question": question, **extra})
    assert r.status_code == 200, r.text
    return parse_sse(r.text)


def setup(client, auth):
    h = auth("analyst")
    upload(client, h, sector="Technology", company="Acme Robotics", published_date="2026-11-10")
    upload(client, h, name="h.txt", text=HEALTH, sector="Healthcare", published_date="2026-11-12")
    return h


def test_grounded_answer_with_citations(client, auth):
    h = setup(client, auth)
    sid = client.post("/api/chat/sessions", headers=h).json()["id"]
    events = ask(client, h, sid, "What revenue did Acme Robotics report and what is the guidance?")
    names = [e for e, _ in events]
    assert names[0] == "start" and "citations" in names and "token" in names and names[-1] == "done"
    cites = dict(events)["citations"]["citations"]
    assert cites and cites[0]["title"].startswith("Acme Robotics")
    answer = "".join(d["t"] for e, d in events if e == "token")
    assert "1.25 billion" in answer
    done = dict(events)["done"]
    assert done["declined"] is False and done["provider"] == "extractive" and done["used"]
    # persisted
    msgs = client.get(f"/api/chat/sessions/{sid}", headers=h).json()["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"] and msgs[1]["citations"]


def test_declines_when_sources_do_not_support(client, auth):
    h = setup(client, auth)
    sid = client.post("/api/chat/sessions", headers=h).json()["id"]
    events = ask(client, h, sid, "Explain the quantum chromodynamics of neutron star mergers")
    done = dict(events)["done"]
    assert done["declined"] is True and dict(events)["citations"]["citations"] == []
    assert "couldn't find" in "".join(d["t"] for e, d in events if e == "token")


def test_sector_and_date_filters_apply(client, auth):
    h = setup(client, auth)
    sid = client.post("/api/chat/sessions", headers=h).json()["id"]
    ev = ask(client, h, sid, "What was the revenue and gross margin?", sectors=["Healthcare"])
    cites = dict(ev)["citations"]["citations"]
    assert cites and all("Meridian" in c["title"] for c in cites)
    ev = ask(client, h, sid, "What was the revenue?", date_to="2026-01-01")
    assert dict(ev)["done"]["declined"] is True


def test_entitlements_enforced_in_chat(client, auth):
    setup(client, auth)
    h = auth("tech")  # entitled to Technology only
    sid = client.post("/api/chat/sessions", headers=h).json()["id"]
    ev = ask(client, h, sid, "Did the lead therapy get FDA approval for oncology?")
    assert dict(ev)["done"]["declined"] is True
    ev = ask(client, h, sid, "Did the lead therapy get FDA approval?", sectors=["Healthcare"])
    assert dict(ev)["done"]["declined"] is True


def test_sessions_are_private(client, auth):
    h = setup(client, auth)
    sid = client.post("/api/chat/sessions", headers=h).json()["id"]
    assert client.get(f"/api/chat/sessions/{sid}", headers=auth("pm")).status_code == 404
    assert client.post(f"/api/chat/sessions/{sid}/messages", headers=auth("pm"), json={"question": "revenue?"}).status_code == 404
    assert client.delete(f"/api/chat/sessions/{sid}", headers=auth("admin")).status_code == 404


def test_question_validation(client, auth):
    h = auth("pm")
    sid = client.post("/api/chat/sessions", headers=h).json()["id"]
    assert client.post(f"/api/chat/sessions/{sid}/messages", headers=h, json={"question": "x"}).status_code == 422
    assert client.post(f"/api/chat/sessions/{sid}/messages", headers=h, json={"question": "q" * 2001}).status_code == 422


def test_market_note_included_for_named_company(client, auth):
    h = auth("analyst")
    upload(client, h, sector="Technology", company="Nimbus Cloudworks", ticker="NMBZ", text=SAMPLE_TRANSCRIPT.replace("Acme Robotics (ACMZ)", "Nimbus Cloudworks (NMBZ)").replace("Acme Robotics", "Nimbus Cloudworks"))
    sid = client.post("/api/chat/sessions", headers=h).json()["id"]
    ev = ask(client, h, sid, "What revenue did Nimbus Cloudworks report?")
    assert dict(ev)["provider"]["market"] is True
    assert "Live market data" in "".join(d["t"] for e, d in ev if e == "token")


def test_chat_is_audited_without_content(client, auth):
    from sqlalchemy import select

    from app.db.models import AuditLog
    from app.db.session import SessionLocal

    h = setup(client, auth)
    sid = client.post("/api/chat/sessions", headers=h).json()["id"]
    ask(client, h, sid, "What was Acme Robotics revenue?")
    with SessionLocal() as db:
        rows = db.scalars(select(AuditLog).where(AuditLog.action.like("llm.chat%"))).all()
        assert rows and "Acme" not in json.dumps([r.detail for r in rows])
