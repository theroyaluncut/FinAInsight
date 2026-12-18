from tests.conftest import upload, wait_summary
from tests.test_chat import ask


def make_summary(client, auth, who="analyst"):
    h = auth(who)
    doc = upload(client, h, sector="Technology").json()["document"]
    s = wait_summary(client, h, doc["id"])["summary"]
    return doc, s


def metric_id(summary, name):
    return next(m["id"] for m in summary["metrics"] if m["name"] == name)


def fb(client, h, **body):
    return client.post("/api/feedback", headers=h, json=body)


def test_thumbs_rating_tags_and_update_in_place(client, auth):
    doc, s = make_summary(client, auth)
    h = auth("analyst")
    r = fb(client, h, target_type="summary", target_id=s["id"], thumbs=-1, rating=2, tags=["missing_key_point", "too_long"], comment="Missed guidance")
    assert r.status_code == 200 and r.json()["tags"] == ["missing_key_point", "too_long"]
    first_id = r.json()["id"]
    r2 = fb(client, h, target_type="summary", target_id=s["id"], thumbs=1, rating=4)
    assert r2.json()["id"] == first_id and r2.json()["thumbs"] == 1 and r2.json()["tags"] == []  # replaced, not duplicated
    mine = client.get("/api/feedback/mine", headers=h, params={"target_type": "summary", "target_ids": str(s["id"])}).json()
    assert mine[str(s["id"])]["rating"] == 4
    stats = client.get("/api/admin/feedback/stats", headers=auth("admin")).json()
    assert stats["overall"]["n"] == 1 and stats["overall"]["positive_rate"] == 1.0


def test_feedback_records_which_model_produced_the_output(client, auth):
    _, s = make_summary(client, auth)
    fb(client, auth("pm"), target_type="summary", target_id=s["id"], thumbs=1)
    row = client.get("/api/admin/feedback", headers=auth("admin")).json()["items"][0]
    assert row["provider"] == "extractive" and row["model"] == "rules-v1" and row["prompt_version"] == "v1" and row["sector"] == "Technology"


def test_validation(client, auth):
    _, s = make_summary(client, auth)
    h = auth("analyst")
    base = {"target_type": "summary", "target_id": s["id"]}
    assert fb(client, h, **base).status_code == 422  # nothing provided
    assert fb(client, h, **base, thumbs=2).status_code == 422
    assert fb(client, h, **base, rating=6).status_code == 422
    assert fb(client, h, **base, tags=["nonsense"]).status_code == 422
    assert fb(client, h, **base, comment="x" * 2001).status_code == 422
    assert fb(client, h, target_type="bogus", target_id=1, thumbs=1).status_code == 422
    assert fb(client, h, target_type="summary", target_id=99999, thumbs=1).status_code == 404


def test_metric_correction_overrides_displayed_value(client, auth):
    doc, s = make_summary(client, auth)
    h = auth("analyst")
    mid = metric_id(s, "revenue")
    r = fb(client, h, target_type="metric", target_id=mid, thumbs=-1, tags=["wrong_number"], correction={"value": 1260.0, "period": "Q3 2026"})
    assert r.status_code == 200
    shown = {m["name"]: m for m in client.get(f"/api/documents/{doc['id']}/summary", headers=h).json()["summary"]["metrics"]}["revenue"]
    assert shown["value"] == 1260.0 and shown["corrected"] is True and shown["model_value"] == 1250
    # clearing restores the model value
    fb(client, h, target_type="metric", target_id=mid, thumbs=1, clear_correction=True)
    shown = {m["name"]: m for m in client.get(f"/api/documents/{doc['id']}/summary", headers=h).json()["summary"]["metrics"]}["revenue"]
    assert shown["value"] == 1250 and shown["corrected"] is False


def test_pm_can_rate_but_not_correct(client, auth):
    _, s = make_summary(client, auth)
    h = auth("pm")
    mid = metric_id(s, "revenue")
    assert fb(client, h, target_type="metric", target_id=mid, thumbs=-1).status_code == 200
    assert fb(client, h, target_type="metric", target_id=mid, correction={"value": 1.0}).status_code == 403


def test_correction_validation(client, auth):
    _, s = make_summary(client, auth)
    h = auth("analyst")
    mid = metric_id(s, "revenue")
    assert fb(client, h, target_type="metric", target_id=mid, correction={"period": "Q3 2026"}).status_code == 422
    assert fb(client, h, target_type="summary", target_id=s["id"], correction={"value": 1}).status_code == 422


def test_feedback_respects_sector_entitlement(client, auth):
    _, s = make_summary(client, auth)  # Technology doc
    other = upload(client, auth("analyst"), name="e.txt", text="Energy Co (ENGZ) update\nDate: November 3, 2026\nRevenue was $500.0 million, up 5.0% year over year. Management expects stable demand.\n" * 2, sector="Energy").json()["document"]
    es = wait_summary(client, auth("analyst"), other["id"])["summary"]
    assert fb(client, auth("tech"), target_type="summary", target_id=es["id"], thumbs=1).status_code == 404
    assert fb(client, auth("tech"), target_type="summary", target_id=s["id"], thumbs=1).status_code == 200


def test_sentiment_feedback_and_chat_feedback_privacy(client, auth):
    doc, s = make_summary(client, auth)
    h = auth("analyst")
    assert fb(client, h, target_type="sentiment", target_id=doc["id"], thumbs=-1, tags=["wrong_sentiment"], correction={"label": "negative"}).status_code == 200
    assert fb(client, h, target_type="sentiment", target_id=doc["id"], correction={"label": "great"}).status_code == 422

    sid = client.post("/api/chat/sessions", headers=h).json()["id"]
    done = dict(ask(client, h, sid, "What was the revenue?"))["done"]
    mid = done["message_id"]
    assert fb(client, h, target_type="chat_message", target_id=mid, thumbs=1, comment="helpful").status_code == 200
    assert fb(client, auth("pm"), target_type="chat_message", target_id=mid, thumbs=-1).status_code == 404  # someone else's chat
    assert fb(client, auth("admin"), target_type="chat_message", target_id=mid, thumbs=1).status_code == 200


def test_admin_inbox_stats_and_export(client, auth):
    doc, s = make_summary(client, auth)
    h = auth("analyst")
    fb(client, h, target_type="metric", target_id=metric_id(s, "eps"), thumbs=-1, tags=["wrong_number"], correction={"value": 1.16})
    fb(client, h, target_type="summary", target_id=s["id"], thumbs=-1, tags=["hallucination"], comment="Invented a figure")
    fb(client, auth("pm"), target_type="summary", target_id=s["id"], thumbs=1, rating=5)
    admin = auth("admin")

    inbox = client.get("/api/admin/feedback", headers=admin, params={"tag": "hallucination"}).json()
    assert inbox["total"] == 1 and inbox["items"][0]["comment"] == "Invented a figure" and inbox["items"][0]["user"] == "analyst@t.local"
    assert client.get("/api/admin/feedback", headers=admin, params={"thumbs": 1}).json()["total"] == 1
    assert client.get("/api/admin/feedback", headers=admin, params={"sector": "Technology", "target_type": "metric"}).json()["total"] == 1

    st = client.get("/api/admin/feedback/stats", headers=admin).json()
    assert st["overall"]["n"] == 3 and st["overall"]["corrections"] == 1
    assert round(st["overall"]["positive_rate"], 2) == 0.33 and st["overall"]["avg_rating"] == 5.0
    assert {t["tag"] for t in st["top_tags"]} == {"wrong_number", "hallucination"}
    assert "summary" in st["by_target"] and "Technology" in st["by_sector"]

    exp = client.get("/api/admin/feedback/export", headers=admin).json()
    kinds = {c["kind"] for c in exp["cases"]}
    assert kinds == {"metric", "summary_issue"}
    metric_case = next(c for c in exp["cases"] if c["kind"] == "metric")
    assert metric_case["name"] == "eps" and metric_case["value"] == 1.16 and metric_case["model_value"] == 1.15
    assert "text" not in metric_case and "Revenue came in" not in str(exp)  # identifiers only, never document text


def test_feedback_is_audited(client, auth):
    _, s = make_summary(client, auth)
    fb(client, auth("analyst"), target_type="metric", target_id=metric_id(s, "revenue"), correction={"value": 1.0})
    actions = [a["action"] for a in client.get("/api/admin/audit", headers=auth("admin"), params={"limit": 50}).json()]
    assert "metric.correct" in actions and "feedback.create" in actions
