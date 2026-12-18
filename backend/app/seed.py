"""Seed demo users and load the synthetic corpus.

    python -m app.seed [--no-corpus] [--summarize] [--use-llm] [--reset]

Summaries are generated with the offline provider by default so seeding is fast and free;
pass --use-llm to use the configured provider (e.g. OpenAI).
"""
import argparse
import json
import subprocess
import sys
from datetime import date

from sqlalchemy import select

from app.config import ROOT, get_settings
from app.core.security import hash_password
from app.db.models import User
from app.db.session import Base, SessionLocal, engine, init_db
from app.ingest.pipeline import ingest_upload
from app.llm.registry import offline_provider, set_provider_override

OUTPUT = ROOT / "data" / "synthetic" / "output"


def seed_users(db) -> list[tuple[str, str, str]]:
    s = get_settings()
    users = [
        ("admin@finainsight.local", "Ada Admin", "admin", [], s.seed_admin_password),
        ("analyst@finainsight.local", "Alex Analyst", "analyst", [], s.seed_analyst_password),
        ("tech.analyst@finainsight.local", "Tess Tech (Technology + Healthcare only)", "analyst", ["Technology", "Healthcare"], s.seed_analyst_password),
        ("pm@finainsight.local", "Pat Portfolio", "pm", [], s.seed_pm_password),
    ]
    out = []
    for email, name, role, sectors, pw in users:
        if db.scalars(select(User).where(User.email == email)).first():
            continue
        db.add(User(email=email, name=name, role=role, sectors=sectors, password_hash=hash_password(pw)))
        out.append((email, role, pw))
    db.commit()
    return out


def load_corpus(db, limit: int | None = None) -> int:
    if not (OUTPUT / "manifest.json").exists():
        subprocess.run([sys.executable, str(ROOT / "data" / "synthetic" / "generate.py")], check=True)
    manifest = json.loads((OUTPUT / "manifest.json").read_text(encoding="utf-8"))["documents"]
    admin = db.scalars(select(User).where(User.role == "admin")).first()
    n = 0
    for item in manifest[:limit]:
        path = OUTPUT / item["file"]
        res = ingest_upload(
            db, filename=path.name, data=path.read_bytes(), user_id=admin.id if admin else None, title=item["title"],
            doc_type=item["doc_type"], sector=item["sector"], company=item["company"], ticker=item["ticker"],
            published_date=date.fromisoformat(item["date"]), classification=item["classification"],
        )
        n += 0 if res.duplicate else 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-corpus", action="store_true")
    ap.add_argument("--summarize", action="store_true", help="generate summaries for every document")
    ap.add_argument("--use-llm", action="store_true", help="use the configured LLM provider for --summarize")
    ap.add_argument("--reset", action="store_true", help="drop and recreate all tables first")
    ap.add_argument("--index", action="store_true", help="build the ChromaDB vector index for hybrid search after loading")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    if a.reset:
        from app.db import models  # noqa: F401

        Base.metadata.drop_all(bind=engine)
        from app.vector import store

        store.drop_all()  # chunk ids restart after a reset, so old vectors would point at the wrong text
    init_db()
    with SessionLocal() as db:
        created = seed_users(db)
        for email, role, pw in created:
            print(f"created {role:8s} {email}  (password from env/defaults: {pw})")
        if not a.no_corpus:
            print(f"ingested {load_corpus(db, a.limit)} documents")
        if a.summarize:
            from app.db.models import Document
            from app.services.summarizer import run_summary

            if not a.use_llm:
                set_provider_override(offline_provider())
            ids = db.scalars(select(Document.id).where(Document.summary_status != "done")).all()
            for i, doc_id in enumerate(ids, 1):
                run_summary(doc_id)
                if i % 25 == 0:
                    print(f"  summarized {i}/{len(ids)}")
            print(f"summarized {len(ids)} documents")
        if a.index:
            from app.vector import indexer

            print("indexing vectors ...", indexer.reindex_all(only_missing=True))


if __name__ == "__main__":
    main()
