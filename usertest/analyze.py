"""Analyse the user-testing study: time reduction (paired, bootstrap CI), quality, SUS and in-product feedback.

    python usertest/analyze.py --timings results/timings.csv --sus results/sus.csv --db ../backend/finainsight.db
    python usertest/analyze.py --demo      # FAKE data, only to demonstrate the report format
    python usertest/analyze.py --assign 10 # counterbalanced assignment table for 10 participants

Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sqlite3
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).parent


def assign(n: int) -> None:
    print("participant,first_condition,manual_set,tool_set")
    for i in range(n):
        manual_first = i % 2 == 0
        set_manual, set_tool = ("A", "B") if (i // 2) % 2 == 0 else ("B", "A")
        print(f"P{i + 1:02d},{'manual' if manual_first else 'tool'},{set_manual},{set_tool}")


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def paired(rows: list[dict]) -> list[tuple[str, float, float, float | None, float | None, bool]]:
    by: dict[str, dict[str, dict]] = {}
    for r in rows:
        by.setdefault(r["participant"], {})[r["condition"].strip().lower()] = r
    out = []
    for p, d in sorted(by.items()):
        if "manual" in d and "tool" in d and float(d["manual"]["seconds"]) > 0 and float(d["tool"]["seconds"]) > 0:
            m, t = d["manual"], d["tool"]
            out.append((p, float(m["seconds"]), float(t["seconds"]), _f(m.get("quality_pct")), _f(t.get("quality_pct")),
                        m.get("completed", "1") == "1" and t.get("completed", "1") == "1"))
    return out


def _f(v) -> float | None:
    try:
        return float(v) if v not in (None, "") else None
    except ValueError:
        return None


def bootstrap_ci(values: list[float], stat, n: int = 5000, seed: int = 1) -> tuple[float, float]:
    rnd = random.Random(seed)
    samples = sorted(stat([rnd.choice(values) for _ in values]) for _ in range(n))
    return samples[int(0.025 * n)], samples[int(0.975 * n) - 1]


def sus_score(row: dict) -> float:
    q = [int(row[f"q{i}"]) for i in range(1, 11)]
    return sum((x - 1) if i % 2 == 0 else (5 - x) for i, x in enumerate(q)) * 2.5  # i=0 is Q1 (odd item)


def feedback_summary(db: Path) -> dict | None:
    if not db.exists():
        return None
    con = sqlite3.connect(db)
    try:
        rows = con.execute("select target_type, thumbs, rating, correction from feedback").fetchall()
    except sqlite3.Error:
        return None
    finally:
        con.close()
    votes = [r[1] for r in rows if r[1] in (1, -1)]
    ratings = [r[2] for r in rows if r[2]]
    by_type: dict[str, list[int]] = {}
    for t, v, *_ in rows:
        if v in (1, -1):
            by_type.setdefault(t, []).append(v)
    return {
        "items": len(rows), "votes": len(votes),
        "positive_rate": (sum(1 for v in votes if v == 1) / len(votes)) if votes else None,
        "avg_rating": (sum(ratings) / len(ratings)) if ratings else None,
        "corrections": sum(1 for r in rows if r[3] and r[3] != "null"),
        "positive_by_type": {k: sum(1 for x in v if x == 1) / len(v) for k, v in by_type.items()},
    }


def demo_rows() -> tuple[list[dict], list[dict]]:
    rnd = random.Random(0)
    timings, sus = [], []
    for i in range(10):
        manual = rnd.gauss(2400, 300)
        tool = manual * rnd.uniform(0.35, 0.7)
        timings.append({"participant": f"D{i + 1:02d}", "condition": "manual", "seconds": manual, "completed": "1", "quality_pct": rnd.gauss(88, 4)})
        timings.append({"participant": f"D{i + 1:02d}", "condition": "tool", "seconds": tool, "completed": "1", "quality_pct": rnd.gauss(87, 4)})
        sus.append({"participant": f"D{i + 1:02d}", **{f"q{j}": rnd.choice([4, 5] if j % 2 else [1, 2]) for j in range(1, 11)}})
    return timings, sus


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timings", type=Path, default=HERE / "results" / "timings.csv")
    ap.add_argument("--sus", type=Path, default=HERE / "results" / "sus.csv")
    ap.add_argument("--db", type=Path, default=HERE.parent / "backend" / "finainsight.db")
    ap.add_argument("--target", type=float, default=40.0, help="required mean time reduction, percent")
    ap.add_argument("--max-quality-drop", type=float, default=5.0)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--assign", type=int)
    ap.add_argument("--out", type=Path, default=HERE / "results" / "report.md")
    a = ap.parse_args()
    if a.assign:
        assign(a.assign)
        return 0

    if a.demo:
        t_rows, s_rows = demo_rows()
    else:
        if not a.timings.exists():
            print(f"No timings file at {a.timings}. Copy usertest/templates/timings.csv to usertest/results/ and fill it in.", file=sys.stderr)
            return 2
        t_rows = read_csv(a.timings)
        s_rows = read_csv(a.sus) if a.sus.exists() else []

    pairs = paired(t_rows)
    lines = ["# User-testing report", ""]
    if a.demo:
        lines += ["> **DEMO DATA. These numbers are generated for illustration and are NOT study results.**", ""]
    if len(pairs) < 2:
        print("Need at least 2 participants with both conditions.", file=sys.stderr)
        return 2
    red = [100 * (m - t) / m for _, m, t, *_ in pairs]
    mean_red = st.mean(red)
    lo, hi = bootstrap_ci(red, st.mean)
    tot_manual, tot_tool = sum(p[1] for p in pairs), sum(p[2] for p in pairs)
    lines += [
        "## Time to prepare the report", "",
        f"- Participants with both conditions: **{len(pairs)}**",
        f"- Median manual: **{st.median(p[1] for p in pairs) / 60:.1f} min**; median with FinAInsight: **{st.median(p[2] for p in pairs) / 60:.1f} min**",
        f"- Mean paired reduction: **{mean_red:.1f}%** (95% bootstrap CI {lo:.1f}% to {hi:.1f}%); pooled reduction {(100 * (tot_manual - tot_tool) / tot_manual):.1f}%",
        f"- Median paired reduction: {st.median(red):.1f}%; participants at or above {a.target:.0f}%: {sum(1 for r in red if r >= a.target)}/{len(red)}",
        f"- Incomplete (time-capped) pairs: {sum(1 for p in pairs if not p[5])}", "",
    ]
    q = [(p[3], p[4]) for p in pairs if p[3] is not None and p[4] is not None]
    quality_ok = True
    if q:
        dq = [t - m for m, t in q]
        qlo, qhi = bootstrap_ci(dq, st.mean)
        quality_ok = st.mean(dq) >= -a.max_quality_drop
        lines += ["## Report quality (blind-scored)", "",
                  f"- Manual {st.mean(m for m, _ in q):.1f}% vs tool {st.mean(t for _, t in q):.1f}%; mean difference {st.mean(dq):+.1f} points (95% CI {qlo:+.1f} to {qhi:+.1f})",
                  f"- Within the allowed drop of {a.max_quality_drop:.0f} points: **{'yes' if quality_ok else 'NO'}**", ""]
    if s_rows:
        scores = [sus_score(r) for r in s_rows]
        lines += ["## Usability (SUS)", "", f"- Mean SUS **{st.mean(scores):.1f}** (n={len(scores)}; 68 is the industry average, 80+ is excellent)", ""]
    fb = None if a.demo else feedback_summary(a.db)
    if fb:
        pr = "n/a" if fb["positive_rate"] is None else f"{100 * fb['positive_rate']:.0f}%"
        ar = "n/a" if fb["avg_rating"] is None else f"{fb['avg_rating']:.2f}/5"
        lines += ["## In-product feedback", "", f"- {fb['items']} feedback items; thumbs positive rate **{pr}** ({fb['votes']} votes); average rating {ar}; {fb['corrections']} analyst corrections",
                  f"- Positive rate by output type: {json.dumps({k: round(v, 2) for k, v in fb['positive_by_type'].items()})}", ""]
    meets = lo >= a.target and quality_ok
    lines += ["## Verdict", "",
              f"- Target >= {a.target:.0f}% reduction: mean {'meets' if mean_red >= a.target else 'misses'} the target; "
              f"lower CI bound {lo:.1f}% {'>=' if lo >= a.target else '<'} {a.target:.0f}% -> **{'supported' if meets else 'not yet supported with confidence'}**"]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if meets else 1


if __name__ == "__main__":
    raise SystemExit(main())
