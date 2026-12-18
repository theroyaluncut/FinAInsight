"""Retrieval evaluation on a real earnings-call PDF: keyword vs semantic vs hybrid.

    python eval/retrieval_eval.py --embedder local        # MiniLM (run `python -m app.embeddings.fetch` once)
    python eval/retrieval_eval.py --embedder hash         # no model; checks plumbing only (not semantic)
    OPENAI_API_KEY=... python eval/retrieval_eval.py --embedder openai   # text-embedding-3-small (sends the PDF text to the provider!)

Each question has a substring that the answering passage must contain. A question is a hit@k if any of the top-k passages contains it.
Off-topic questions must produce no *relevant* passage (this is what lets the assistant decline).
Uses a throw-away database and Chroma folder; it never touches your data.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics as st
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "data" / "samples" / "hdfc-bank-q1fy27-earnings-call.pdf"

# (question, substring the right passage contains, kind)
GOLD = [
    ("How many basis points can the cost of funds improve?", "40, 50 basis points", "exact"),
    ("What is the borrowing mix as a share of the balance sheet?", "We still remain at about 11%", "exact"),
    ("What are deposits per branch in crores?", "INR 330 crores per branch", "exact"),
    ("How much was disbursed under ECLGS 5.0 by June 30?", "close to INR14,000 crores", "exact"),
    ("How fast did business banking in MSME grow?", "22.3%", "exact"),
    ("What was adjusted profit growth after one-time items?", "9.8% profit growth", "exact"),
    ("How many customer relationships does the bank have?", "100 million", "exact"),
    ("What was the CASA ratio around the time of the merger?", "were 38", "exact"),
    ("What is the retail share of the loan book today?", "52% retail mix", "exact"),
    ("What share of customers hold time deposits with the bank?", "only 14% of our customers", "exact"),
    ("How has provision coverage changed since 2019?", "it was 71, now it is 66", "exact"),
    ("How many branches does the bank operate?", "9,700 branches", "exact"),
    ("What is the stage 2 provisioning floor under ECL?", "stage 2 is 5%", "exact"),
    ("How is the bank planning to use artificial intelligence?", "GenAI technologies", "paraphrase"),
    ("When will a new executive director be appointed to the board?", "Whole-Time Directors", "paraphrase"),
    ("Why do banks announce results on weekends?", "regulatory transgressions", "paraphrase"),
    ("Did suspicious accounts used for money laundering slow customer acquisition?", "mules", "paraphrase"),
    ("What is management's view on the CEO's contract renewal?", "reappointment of the MD", "paraphrase"),
    ("Is the lender cutting back on technology spending?", "up-fronted a fair amount of investments", "paraphrase"),
    ("What risks come from weather and geopolitics?", "El Nino", "paraphrase"),
    ("How will the new expected-credit-loss accounting affect provisions?", "ECL method", "paraphrase"),
]
# Written before any fusion/threshold tuning and used only to check the settings chosen on GOLD (held out).
HOLDOUT = [
    ("What household deposit growth is the system seeing versus what management hopes for?", "8%, 9% to a 15%", "exact"),
    ("What was the average liquidity in the banking system last quarter?", "2.08 trillion", "exact"),
    ("How fast is the credit card book growing compared with card spends?", "growth on cards is 2.3%", "exact"),
    ("How fast has retail loan growth been recently?", "range-bound at 7%, 8%", "exact"),
    ("How much did corporate and wholesale lending grow?", "about 18%", "exact"),
    ("How much did mortgage disbursements grow year on year?", "close to 14% in terms of disbursements on mortgages", "exact"),
    ("How much borrowing matures over the next couple of years?", "INR40,000 crores or INR50,000 crores", "exact"),
    ("Will the bank keep adding new branches?", "slightly muted, especially in distribution", "paraphrase"),
    ("Besides cards and loans, which retail products are helping growth?", "gold loans", "paraphrase"),
    ("Why was reported profit growth lower than the previous year?", "HDB gains", "paraphrase"),
    ("How will the bank win more business from customers it already has?", "Gain market share within our existing base", "paraphrase"),
    ("How much does the bank expect to raise from the foreign currency deposit window?", "just don't want to commit any number", "paraphrase"),
    ("Who has been named the new chairman?", "Rajiv Kumar", "paraphrase"),
]
OFF_TOPIC = [
    "What is the best pasta recipe?", "Who won the NBA finals?", "How do I train a puppy?", "What is the capital of France?",
    "Predict the bitcoin price next week", "Which smartphone has the best camera?",
]


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", choices=["local", "hash", "openai"], default="local")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--set", choices=["gold", "holdout", "all"], default="gold", help="which question set to score")
    ap.add_argument("--out", type=Path, default=ROOT / "eval" / "reports")
    a = ap.parse_args()
    if not PDF.exists():
        print(f"sample PDF not found: {PDF}", file=sys.stderr)
        return 2

    tmp = tempfile.mkdtemp(prefix="finai-retrieval-eval-")
    os.environ.update(
        DATABASE_URL=f"sqlite:///{Path(tmp, 'eval.db').as_posix()}", CHROMA_PATH=Path(tmp, "chroma").as_posix(),
        EMBEDDING_PROVIDER={"local": "local", "hash": "hash", "openai": "openai"}[a.embedder], ANONYMIZED_TELEMETRY="False",
    )
    sys.path.insert(0, str(ROOT / "backend"))
    from app.db.session import SessionLocal, init_db
    from app.embeddings import router
    from app.ingest.pipeline import ingest_upload
    from app.services import retrieval
    from app.vector import indexer

    questions = {"gold": GOLD, "holdout": HOLDOUT, "all": GOLD + HOLDOUT}[a.set]
    init_db()
    with SessionLocal() as db:
        res = ingest_upload(db, filename=PDF.name, data=PDF.read_bytes(), user_id=None, classification="public")
    emb = router.embedder_for("public")
    t = time.time()
    n = indexer.index_document(res.document.id)
    print(f"Indexed {n} chunks with {emb.describe()['key']} (external={emb.external}, degraded={emb.degraded}) in {time.time() - t:.1f}s")
    if emb.degraded:
        print("WARNING: the local model is missing, so 'semantic' below is only the hashing stand-in. Run: python -m app.embeddings.fetch")

    for q, needle, _ in GOLD + HOLDOUT:  # every gold needle must exist in some chunk, otherwise the question is unanswerable
        pool = retrieval.search(needle, k=60, mode="keyword", doc_ids=[res.document.id])
        assert any(norm(needle) in norm(h.text) for h in pool), f"gold substring not found in any chunk: {needle!r}"

    modes = ["keyword", "semantic", "hybrid"]
    report: dict = {"embedder": emb.describe(), "chunks": n, "questions": len(questions), "set": a.set, "k": a.k, "modes": {}}
    print(f"\n{'mode':9} {'hit@1':>6} {'hit@3':>6} {'hit@5':>6} {'MRR':>6}   exact(hit@3) paraphrase(hit@3)")
    for mode in modes:
        ranks, by_kind = [], {"exact": [], "paraphrase": []}
        misses = []
        for q, needle, kind in questions:
            hits = retrieval.search(q, k=a.k, mode=mode)
            rank = next((i for i, h in enumerate(hits, 1) if norm(needle) in norm(h.text)), None)
            ranks.append(rank)
            by_kind[kind].append(rank is not None and rank <= 3)
            if rank is None or rank > 3:
                misses.append((q, rank))
        at = lambda k: sum(1 for r in ranks if r is not None and r <= k) / len(ranks)  # noqa: E731
        mrr = st.mean((1 / r) if r else 0 for r in ranks)
        report["modes"][mode] = {"hit@1": at(1), "hit@3": at(3), "hit@5": at(5), "mrr": mrr,
                                 "exact@3": sum(by_kind["exact"]) / len(by_kind["exact"]),
                                 "paraphrase@3": sum(by_kind["paraphrase"]) / len(by_kind["paraphrase"]), "misses@3": misses}
        print(f"{mode:9} {at(1):6.0%} {at(3):6.0%} {at(5):6.0%} {mrr:6.2f}   {report['modes'][mode]['exact@3']:>8.0%} {report['modes'][mode]['paraphrase@3']:>16.0%}")

    # answer gating: in-scope questions should keep a relevant passage, off-topic ones should not
    kept = sum(1 for q, needle, _ in questions if retrieval.relevant(retrieval.search(q, k=6, mode="hybrid")))
    declined = sum(1 for q in OFF_TOPIC if not retrieval.relevant(retrieval.search(q, k=6, mode="hybrid")))
    report["answer_rate_in_scope"] = kept / len(questions)
    report["decline_rate_off_topic"] = declined / len(OFF_TOPIC)
    print(f"\nhybrid + relevance gate: answers {kept}/{len(questions)} in-scope questions, declines {declined}/{len(OFF_TOPIC)} off-topic questions")
    for mode in ("keyword", "semantic"):
        print(f"{mode:9} misses@3: " + ("; ".join(f"{q[:48]}… (rank {r})" for q, r in report["modes"][mode]["misses@3"]) or "none"))

    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f"retrieval_{a.embedder}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\nreport: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
