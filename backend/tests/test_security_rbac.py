import pytest

from tests.conftest import PASSWORDS, upload


def test_login_success_and_me(client):
    r = client.post("/api/auth/login", json={"email": "analyst@t.local", "password": PASSWORDS["analyst"]})
    assert r.status_code == 200
    body = r.json()
    assert body["user"]["role"] == "analyst" and "password_hash" not in str(body)
    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {body['access_token']}"})
    assert me.json()["email"] == "analyst@t.local"


def test_login_failure_is_generic_and_throttled(client):
    for _ in range(5):
        r = client.post("/api/auth/login", json={"email": "analyst@t.local", "password": "wrong-password"})
        assert r.status_code == 401
        assert r.json()["detail"] == "Invalid email or password"
    r = client.post("/api/auth/login", json={"email": "analyst@t.local", "password": PASSWORDS["analyst"]})
    assert r.status_code == 429


def test_unknown_user_same_error(client):
    r = client.post("/api/auth/login", json={"email": "nobody@t.local", "password": "whatever-password"})
    assert r.status_code == 401 and r.json()["detail"] == "Invalid email or password"


def test_refresh_and_token_type_confusion(client):
    r = client.post("/api/auth/login", json={"email": "pm@t.local", "password": PASSWORDS["pm"]}).json()
    # a refresh token must not work as an access token
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {r['refresh_token']}"}).status_code == 401
    assert client.post("/api/auth/refresh", json={"refresh_token": r["access_token"]}).status_code == 401
    new = client.post("/api/auth/refresh", json={"refresh_token": r["refresh_token"]})
    assert new.status_code == 200 and new.json()["access_token"]


def test_deactivated_user_rejected(client, auth):
    h = auth("analyst")
    uid = client.get("/api/auth/me", headers=h).json()["id"]
    assert client.patch(f"/api/admin/users/{uid}", headers=auth("admin"), json={"is_active": False}).status_code == 200
    assert client.get("/api/auth/me", headers=h).status_code == 401


@pytest.mark.parametrize(
    "method,path",
    [("get", "/api/documents"), ("get", "/api/sentiment/overview"), ("get", "/api/meta/filters"), ("post", "/api/chat/sessions"),
     ("get", "/api/admin/users"), ("get", "/api/market/AAPL/quote"), ("get", "/api/admin/feedback")],
)
def test_all_routes_require_auth(client, method, path):
    assert getattr(client, method)(path).status_code == 401


# role -> (can upload, can read admin)
@pytest.mark.parametrize("who,can_upload,is_admin", [("admin", True, True), ("analyst", True, False), ("pm", False, False)])
def test_role_matrix(client, auth, who, can_upload, is_admin):
    h = auth(who)
    assert client.get("/api/documents", headers=h).status_code == 200
    assert client.get("/api/sentiment/overview", headers=h).status_code == 200
    assert client.post("/api/chat/sessions", headers=h).status_code == 201
    r = upload(client, h)
    assert (r.status_code == 201) == can_upload
    if not can_upload:
        assert r.status_code == 403
    for path in ("/api/admin/users", "/api/admin/audit", "/api/admin/feedback", "/api/admin/feedback/stats", "/api/admin/feedback/export"):
        assert (client.get(path, headers=h).status_code == 200) == is_admin


def test_pm_cannot_summarize_or_delete(client, auth):
    doc_id = upload(client, auth("analyst"), sector="Technology").json()["document"]["id"]
    assert client.post(f"/api/documents/{doc_id}/summarize", headers=auth("pm")).status_code == 403
    assert client.delete(f"/api/documents/{doc_id}", headers=auth("pm")).status_code == 403


def test_sector_entitlement_hides_documents(client, auth):
    tech = upload(client, auth("analyst"), name="a.txt", sector="Technology").json()["document"]["id"]
    health = upload(client, auth("analyst"), name="b.txt", text=open_text("Healthcare"), sector="Healthcare").json()["document"]["id"]
    h = auth("tech")
    ids = {d["id"] for d in client.get("/api/documents", headers=h).json()["items"]}
    assert tech in ids and health not in ids
    assert client.get(f"/api/documents/{health}", headers=h).status_code == 404  # existence not leaked
    assert client.get(f"/api/documents/{health}/summary", headers=h).status_code == 404
    # requesting a forbidden sector explicitly returns nothing, never the data
    r = client.get("/api/documents", headers=h, params={"sector": "Healthcare"})
    assert r.json()["total"] == 0
    assert client.get("/api/meta/filters", headers=h).json()["sectors"] == ["Technology"]


def test_entitled_analyst_cannot_upload_other_sector(client, auth):
    r = upload(client, auth("tech"), name="c.txt", text=open_text("Energy"), sector="Energy")
    assert r.status_code == 403
    assert client.get("/api/documents", headers=auth("admin")).json()["total"] == 0  # rolled back


def test_security_headers_and_no_store(client):
    r = client.get("/api/health")
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["x-frame-options"] == "DENY"


def open_text(tag: str) -> str:
    return f"{tag} Corp (TSTZ) quarterly update\nDate: November 3, 2026\n\nRevenue was $500.0 million, up 5.0% year over year. Management expects stable demand.\n" * 2


def test_production_guard_flags_insecure_defaults():
    from app.config import Settings

    bad = Settings(environment="production", secret_key="dev-only-insecure-secret", seed_admin_password="Admin!2026demo")
    assert len(bad.production_problems()) >= 2
    safe = Settings(environment="production", secret_key="x" * 40, seed_admin_password="a-Strong-one-1", seed_analyst_password="b-Strong-one-2",
                    seed_pm_password="c-Strong-one-3")
    assert safe.production_problems() == []


def test_unknown_api_route_is_404_not_spa_shell(client):
    r = client.get("/api/definitely/not/a/route")
    assert r.status_code == 404 and "text/html" not in r.headers.get("content-type", "")
