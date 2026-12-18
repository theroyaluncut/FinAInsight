"""Load test for FinAInsight (Locust).

Typical analyst mix: browse the library, open documents, read the sentiment dashboard, ask chat questions
and occasionally upload a document and wait for its summary ("time to summary" is reported as a custom metric).

    locust -f loadtest/locustfile.py --host http://127.0.0.1:8000 --headless -u 50 -r 10 -t 60s --csv loadtest/results/run

Budgets are checked in the `quitting` hook (see P95_BUDGET_MS); the process exits non-zero when they are missed.
"""
from __future__ import annotations

import os
import random
import time
import uuid

from locust import HttpUser, between, events, task

P95_BUDGET_MS = {"GET /documents": 400, "GET /sentiment/overview": 800, "GET /documents/[id]/summary": 400,
                 "POST chat (first token)": 1500, "upload->summary ready": 5000}
USERS = [(os.getenv("LT_EMAIL", "analyst@finainsight.local"), os.getenv("LT_PASSWORD", "Analyst!2026demo"))]
QUESTIONS = [
    "What was the revenue guidance and key risks across Technology companies?",
    "Which companies reported margin expansion this quarter?",
    "Summarise the main concerns in Energy sector news.",
    "How did Healthcare companies describe demand trends?",
]
SECTORS = ["Technology", "Healthcare", "Financials", "Energy", "Consumer", "Industrials"]
TRANSCRIPT = ("Loadtest Corp (Ticker: NMBZ) Q4 2026 Earnings Call Transcript\nCFO: Revenue for the quarter was $1,250.0 million, "
              "up 8.5% year over year. Gross margin was 52.1%. Diluted EPS was $2.10.\nWe expect next quarter revenue between "
              "$1,300.0 million and $1,350.0 million. A key risk is supply chain delays.\n")


class Analyst(HttpUser):
    wait_time = between(1, 3)

    def on_start(self) -> None:
        email, pw = random.choice(USERS)
        r = self.client.post("/api/auth/login", json={"email": email, "password": pw}, name="POST /auth/login")
        r.raise_for_status()
        self.client.headers["Authorization"] = f"Bearer {r.json()['access_token']}"
        self.doc_ids = [d["id"] for d in self.client.get("/api/documents?page_size=40", name="GET /documents").json()["items"]]
        self.session_id = self.client.post("/api/chat/sessions", name="POST /chat/sessions").json()["id"]

    @task(5)
    def library(self) -> None:
        params = {"page_size": 25}
        if random.random() < 0.5:
            params["sectors"] = random.choice(SECTORS)
        self.client.get("/api/documents", params=params, name="GET /documents")

    @task(4)
    def open_document(self) -> None:
        doc_id = random.choice(self.doc_ids)
        # 404 is expected when another virtual user has just deleted its temporary upload.
        for path, name in ((f"/api/documents/{doc_id}", "GET /documents/[id]"), (f"/api/documents/{doc_id}/summary", "GET /documents/[id]/summary")):
            with self.client.get(path, name=name, catch_response=True) as r:
                if r.status_code in (200, 404):
                    r.success()

    @task(3)
    def dashboard(self) -> None:
        params = {"sectors": random.choice(SECTORS)} if random.random() < 0.5 else {}
        self.client.get("/api/sentiment/overview", params=params, name="GET /sentiment/overview")

    @task(2)
    def chat(self) -> None:
        start = time.perf_counter()
        first = None
        with self.client.post(f"/api/chat/sessions/{self.session_id}/messages", json={"question": random.choice(QUESTIONS)},
                              stream=True, name="POST /chat/messages (total)", catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"HTTP {r.status_code}")
                return
            for chunk in r.iter_content(chunk_size=None):
                if chunk and first is None:
                    first = (time.perf_counter() - start) * 1000
            r.success()
        if first is not None:
            events.request.fire(request_type="POST", name="POST chat (first token)", response_time=first, response_length=0, exception=None, context={})

    @task(1)
    def upload_and_wait(self) -> None:
        body = TRANSCRIPT + f"Run {uuid.uuid4()}\n"
        start = time.perf_counter()
        r = self.client.post("/api/documents", files={"file": ("lt.txt", body.encode(), "text/plain")},
                             data={"classification": "synthetic"}, name="POST /documents (upload)")
        if r.status_code != 201:
            return
        doc_id = r.json()["document"]["id"]
        ok = False
        for _ in range(40):
            time.sleep(0.25)
            st = self.client.get(f"/api/documents/{doc_id}/summary", name="GET summary (poll)").json()["status"]
            if st in ("done", "failed"):
                ok = st == "done"
                break
        events.request.fire(request_type="UPLOAD", name="upload->summary ready", response_time=(time.perf_counter() - start) * 1000,
                            response_length=0, exception=None if ok else RuntimeError("summary not ready"), context={})
        self.client.delete(f"/api/documents/{doc_id}", name="DELETE /documents/[id]")


@events.quitting.add_listener
def _check_budgets(environment, **_):
    stats = environment.stats
    failed = False
    for key, budget in P95_BUDGET_MS.items():
        for (name, _method), entry in stats.entries.items():
            if name == key or f"{_method} {name}" == key:
                p95 = entry.get_response_time_percentile(0.95)
                ok = p95 <= budget
                print(f"[budget] {key}: p95={p95:.0f} ms (budget {budget} ms) {'OK' if ok else 'MISS'}")
                failed |= not ok
    if stats.total.fail_ratio > 0.01:
        print(f"[budget] failure ratio {stats.total.fail_ratio:.2%} > 1%")
        failed = True
    environment.process_exit_code = 1 if failed else 0
