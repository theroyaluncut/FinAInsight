"""Summary-accuracy evaluation against synthetic gold labels.

    python eval/run_eval.py --provider extractive            # offline baseline
    python eval/run_eval.py --provider claude --limit 40     # needs ANTHROPIC_API_KEY (synthetic data only)
    python eval/run_eval.py --provider claude --llm-judge    # LLM judge for key-fact recall

Headline accuracy = mean of three scores over the gold set:
  metric accuracy   - gold metrics extracted with correct value (and period when both known)
  key-fact recall   - gold key facts covered by the summary (keyword coverage, or LLM judge)
  faithfulness      - summary statements whose numbers all trace back to the source text
Exits non-zero if the headline is below --min-accuracy (default 0.85).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import time
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "data" / "synthetic"))

from app.ingest.normalize import normalize_text  # noqa: E402
from app.ingest.parsers import parse_upload  # noqa: E402
from app.llm.base import MetricOut, SummaryOut  # noqa: E402
from app.services.summarizer import _generate  # noqa: E402

OUTPUT = ROOT / "data" / "synthetic" / "output"
_NUM = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")


# ------------------------------------------------------------------ scoring ---
def metric_ok(gold: dict, got: MetricOut | None) -> bool:
    if got is None:
        return False
    if gold.get("period") and got.period and gold["period"].replace(" ", "").lower() != got.period.replace(" ", "").lower():
        return False
    g, v = gold["value"], got.value
    if gold["unit"] == "USD_m":
        return abs(v - g) <= max(0.005 * abs(g), 0.06)
    if gold["unit"] == "USD":
        return abs(v - g) <= 0.011
    return abs(v - g) <= 0.11


def fact_covered(fact: dict, summary_text: str) -> bool:
    kws = fact["keywords"]
    if not kws:
        return False
    hit = sum(1 for k in kws if k.lower() in summary_text)
    return hit >= math.ceil(len(kws) / 2)


def numbers_in(text: str) -> list[float]:
    out = []
    for m in _NUM.findall(text):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def grounded(n: float, source_nums: list[float]) -> bool:
    for s in source_nums:
        for scale in (1.0, 1000.0, 0.001):
            t = s * scale
            if abs(n - t) <= max(0.006 * abs(t), 0.011):
                return True
    return False


def faithfulness(summary: SummaryOut, source: str) -> tuple[int, int, list[str]]:
    src = numbers_in(source)
    stmts = [summary.headline] + summary.key_points + summary.risks + summary.guidance
    ok, bad = 0, []
    for s in stmts:
        nums = [n for n in numbers_in(s) if n >= 10 or "." in str(n) and n != int(n)]
        if all(grounded(n, src) for n in nums):
            ok += 1
        else:
            bad.append(s[:140])
    return ok, len(stmts), bad


def summary_text(s: SummaryOut) -> str:
    return " ".join([s.headline] + s.key_points + s.risks + s.guidance).lower()


# ---------------------------------------------------------------- LLM judge ---
def llm_judge(provider, summary: SummaryOut, facts: list[dict]) -> list[bool]:
    """Ask a small model whether each gold fact is conveyed by the summary."""
    from app.llm import prompts  # noqa: F401

    schema = {
        "type": "object",
        "properties": {"covered": {"type": "array", "items": {"type": "boolean"}}},
        "required": ["covered"], "additionalProperties": False,
    }
    listing = "\n".join(f"{i + 1}. {f['text']}" for i, f in enumerate(facts))
    task = (
        "Summary:\n" + "\n".join([summary.headline] + summary.key_points + summary.risks + summary.guidance)
        + f"\n\nFor each numbered fact below, answer true if the summary conveys that fact (paraphrase is fine), else false. "
        f"Return JSON {{\"covered\": [...]}} with exactly {len(facts)} booleans in order.\n\n{listing}"
    )
    data, _ = provider._json_call(model=provider.sentiment_model, doc_text=None, task=task, schema=schema, max_tokens=500, effort="low")
    cov = list(data.get("covered", []))
    return (cov + [False] * len(facts))[: len(facts)]


# --------------------------------------------------------------------- main ---
def load_manifest(types: set[str] | None, limit: int | None, seed: int) -> list[dict]:
    if not (OUTPUT / "manifest.json").exists():
        from generate import build

        build(OUTPUT)
    docs = json.loads((OUTPUT / "manifest.json").read_text(encoding="utf-8"))["documents"]
    if types:
        docs = [d for d in docs if d["doc_type"] in types]
    if limit and limit < len(docs):
        import random

        docs = random.Random(seed).sample(docs, limit)
    return docs


def evaluate(provider, docs: list[dict], use_judge: bool) -> dict:
    per_doc, latencies = [], []
    agg = defaultdict(lambda: defaultdict(float))
    for item in docs:
        path = OUTPUT / item["file"]
        parsed = parse_upload(path.name, path.read_bytes())
        text = normalize_text(parsed.text)
        doc = SimpleNamespace(
            text=text, title=item["title"], doc_type=item["doc_type"], company=item["company"], ticker=item["ticker"],
            sector=item["sector"], published_date=date.fromisoformat(item["date"]),
        )
        t0 = time.perf_counter()
        try:
            summary, metrics = _generate(provider, doc, lambda *a, **k: None)
        except Exception as exc:  # noqa: BLE001
            per_doc.append({"id": item["id"], "error": f"{exc.__class__.__name__}: {exc}"[:200]})
            continue
        latencies.append(time.perf_counter() - t0)

        by_name = {m.name: m for m in metrics}
        gold = item["gold"]
        m_total = len(gold["metrics"])
        m_ok, m_miss = 0, []
        for g in gold["metrics"]:
            if metric_ok(g, by_name.get(g["name"])):
                m_ok += 1
            else:
                got = by_name.get(g["name"])
                m_miss.append(f"{g['name']}: gold={g['value']} got={got.value if got else None}")
        spurious = [n for n in by_name if n not in {g["name"] for g in gold["metrics"]}]

        facts = gold["key_facts"]
        if facts:
            covered = llm_judge(provider, summary, facts) if use_judge else [fact_covered(f, summary_text(summary)) for f in facts]
        else:
            covered = []
        f_ok, f_total, bad = faithfulness(summary, text)

        d = item["doc_type"]
        agg[d]["m_ok"] += m_ok
        agg[d]["m_total"] += m_total
        agg[d]["k_ok"] += sum(covered)
        agg[d]["k_total"] += len(covered)
        agg[d]["f_ok"] += f_ok
        agg[d]["f_total"] += f_total
        agg[d]["spurious"] += len(spurious)
        agg[d]["docs"] += 1
        if gold["sentiment"] and d != "statement":
            agg[d]["s_total"] += 1
            agg[d]["s_ok"] += 1 if summary.sentiment_label == gold["sentiment"] else 0
        per_doc.append({
            "id": item["id"], "type": d, "metrics": f"{m_ok}/{m_total}", "missed": m_miss, "spurious": spurious,
            "facts": f"{sum(covered)}/{len(covered)}", "faithful": f"{f_ok}/{f_total}", "unfaithful": bad,
            "sentiment": {"gold": gold["sentiment"], "got": summary.sentiment_label}, "seconds": round(latencies[-1], 3),
        })

    def ratio(a, b):
        return round(a / b, 4) if b else None

    tot = defaultdict(float)
    for d in agg.values():
        for k, v in d.items():
            tot[k] += v
    scores = {
        "metric_accuracy": ratio(tot["m_ok"], tot["m_total"]),
        "key_fact_recall": ratio(tot["k_ok"], tot["k_total"]),
        "faithfulness": ratio(tot["f_ok"], tot["f_total"]),
    }
    parts = [v for v in scores.values() if v is not None]
    return {
        "documents": len(docs), "scores": scores, "accuracy": round(sum(parts) / len(parts), 4) if parts else None,
        "sentiment_accuracy": ratio(tot["s_ok"], tot["s_total"]), "spurious_metrics_per_doc": ratio(tot["spurious"], tot["docs"]),
        "by_type": {
            d: {"docs": int(v["docs"]), "metric_accuracy": ratio(v["m_ok"], v["m_total"]), "key_fact_recall": ratio(v["k_ok"], v["k_total"]),
                "faithfulness": ratio(v["f_ok"], v["f_total"]), "sentiment_accuracy": ratio(v["s_ok"], v["s_total"])}
            for d, v in agg.items()
        },
        "latency_seconds": {
            "p50": round(statistics.median(latencies), 3) if latencies else None,
            "p95": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 3) if latencies else None,
        },
        "failures": [p for p in per_doc if p.get("error") or p.get("missed") or p.get("unfaithful")][:40],
        "errors": sum(1 for p in per_doc if p.get("error")),
    }


def feedback_section(provider) -> dict | None:
    """Real-user signal: positive-feedback rate from the app database, and regression on analyst corrections."""
    try:
        from sqlalchemy import select

        from app.db.models import Document, Feedback, Metric
        from app.db.session import SessionLocal
        from app.llm.extractive import extract_metrics_rules  # noqa: F401

        with SessionLocal() as db:
            rows = db.scalars(select(Feedback)).all()
            if not rows:
                return None
            voted = [r for r in rows if r.thumbs]
            ratings = [r.rating for r in rows if r.rating]
            out = {
                "feedback_items": len(rows), "positive_rate": round(sum(1 for r in voted if r.thumbs == 1) / len(voted), 4) if voted else None,
                "avg_rating": round(sum(ratings) / len(ratings), 2) if ratings else None,
            }
            ok = total = 0
            for r in rows:
                if r.target_type == "metric" and r.correction:
                    m = db.get(Metric, r.target_id)
                    doc = db.get(Document, m.document_id) if m else None
                    if not doc:
                        continue
                    meta = SimpleNamespace(text=doc.text, title=doc.title, doc_type=doc.doc_type, company=doc.company, ticker=doc.ticker,
                                           sector=doc.sector, published_date=doc.published_date)
                    _, mets = _generate(provider, meta, lambda *a, **k: None)
                    got = next((x for x in mets if x.name == m.name), None)
                    total += 1
                    ok += 1 if metric_ok({"value": r.correction["value"], "unit": m.unit, "period": r.correction.get("period")}, got) else 0
            out["correction_regression"] = {"cases": total, "accuracy": round(ok / total, 4) if total else None}
            return out
    except Exception as exc:  # noqa: BLE001
        return {"unavailable": f"{exc.__class__.__name__}"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["extractive", "claude"], default="extractive")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--types", default="")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--llm-judge", action="store_true")
    ap.add_argument("--min-accuracy", type=float, default=0.85)
    ap.add_argument("--out", default=str(ROOT / "eval" / "reports"))
    ap.add_argument("--no-feedback", action="store_true")
    a = ap.parse_args()

    if a.provider == "claude":
        from app.llm.registry import _claude, claude_available

        if not claude_available():
            print("ANTHROPIC_API_KEY is not set; cannot run the claude provider.", file=sys.stderr)
            return 2
        provider = _claude()
    else:
        from app.llm.registry import offline_provider

        provider = offline_provider()

    docs = load_manifest({t for t in a.types.split(",") if t} or None, a.limit, a.seed)
    print(f"Evaluating {len(docs)} synthetic documents with provider={provider.name} model={provider.summary_model} ...")
    res = evaluate(provider, docs, a.llm_judge and a.provider == "claude")
    res["provider"], res["model"], res["run_at"] = provider.name, provider.summary_model, datetime.now().isoformat(timespec="seconds")
    if not a.no_feedback:
        res["user_feedback"] = feedback_section(provider)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"eval_{provider.name}_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    print("\n=== Results ===")
    for k, v in res["scores"].items():
        print(f"  {k:18s} {v if v is None else f'{v:.1%}'}")
    print(f"  {'HEADLINE ACCURACY':18s} {res['accuracy']:.1%}   (target >= {a.min_accuracy:.0%})")
    print(f"  sentiment accuracy {res['sentiment_accuracy']:.1%}   spurious metrics/doc {res['spurious_metrics_per_doc']}")
    print(f"  latency p50/p95    {res['latency_seconds']['p50']}s / {res['latency_seconds']['p95']}s per document")
    for d, v in res["by_type"].items():
        print(f"  [{d:10s}] docs={v['docs']:3d} metrics={v['metric_accuracy']} facts={v['key_fact_recall']} faithful={v['faithfulness']} sentiment={v['sentiment_accuracy']}")
    if res.get("user_feedback"):
        print(f"  user feedback: {res['user_feedback']}")
    print(f"\nReport written to {path}")
    return 0 if (res["accuracy"] or 0) >= a.min_accuracy and not res["errors"] else 1


if __name__ == "__main__":
    sys.exit(main())
