"""Generate a synthetic financial corpus with gold labels.

    python data/synthetic/generate.py [--out data/synthetic/output] [--seed 7] [--quarters 4]

Everything is fictional: companies, tickers, people, figures. For each company and quarter it writes an earnings
transcript, financial statements, news (HTML), and an internal research note, plus manifest.json containing
gold labels (key metrics, key facts, sentiment) used by eval/run_eval.py. Output is deterministic for a seed.
"""
from __future__ import annotations

import argparse
import html
import json
import random
from datetime import date, timedelta
from pathlib import Path

try:
    from companies import COMPANIES
except ImportError:  # imported as a package
    from data.synthetic.companies import COMPANIES  # type: ignore

QUARTERS = [("Q4", 2025, date(2026, 2, 10)), ("Q1", 2026, date(2026, 5, 12)), ("Q2", 2026, date(2026, 8, 11)), ("Q3", 2026, date(2026, 11, 10))]
ORD = {"Q1": "first", "Q2": "second", "Q3": "third", "Q4": "fourth"}
NEXT_Q = {"Q1": "Q2", "Q2": "Q3", "Q3": "Q4", "Q4": "Q1"}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]

VOCAB = {
    "Technology": dict(product="cloud platform", driver="enterprise AI adoption", headwind="longer enterprise sales cycles", customers="enterprise customers", seg="Subscription"),
    "Healthcare": dict(product="lead therapy", driver="strong prescription growth", headwind="pricing pressure from payers", customers="health systems", seg="Pharmaceuticals"),
    "Financials": dict(product="lending portfolio", driver="higher net interest income", headwind="rising credit provisions", customers="commercial clients", seg="Net interest"),
    "Energy": dict(product="renewable generation fleet", driver="higher realized prices", headwind="volatile commodity prices", customers="utility customers", seg="Upstream"),
    "Consumer": dict(product="flagship brand", driver="same-store sales momentum", headwind="softer discretionary spending", customers="shoppers", seg="Direct-to-consumer"),
    "Industrials": dict(product="aerospace backlog", driver="record order intake", headwind="supply chain disruptions", customers="airline customers", seg="Commercial"),
}
ANALYSTS = [("Rachel Whitaker", "Northgate Securities"), ("Kenji Matsuda", "Pelham Capital"), ("Olivia Brandt", "Redwood Partners"),
            ("Marcus Delgado", "Summit Ridge Research"), ("Ingrid Solheim", "Fjord Asset Management"), ("Tariq Haddad", "Crescent Bay Advisors")]
FIRMS_NEWS = ["Meridian Wire", "Capital Ledger", "The Market Courier", "Harbor Street Journal"]

POS_FACTS = [
    ("Our {product} delivered record results this quarter, driven by {driver}.", ["record", "{product0}", "{driver0}"]),
    ("We signed a multi-year agreement with a major group of {customers} worth ${x} million in total contract value.", ["multi-year", "agreement", "contract"]),
    ("Given this momentum we raised our full-year outlook on the back of {driver}.", ["raised", "full-year", "outlook"]),
    ("Operating efficiency initiatives lowered costs by ${x} million, supporting margin expansion.", ["efficiency", "costs", "margin"]),
]
NEG_FACTS = [
    ("{Headwind} weighed on results and we expect it to persist into next quarter.", ["{headwind0}", "weighed", "persist"]),
    ("We recorded a restructuring charge of ${x} million as we reduce our cost base.", ["restructuring", "charge", "cost"]),
    ("Management lowered its full-year outlook, citing {headwind}.", ["lowered", "full-year", "outlook"]),
    ("Customer churn increased and demand softened in several regions.", ["churn", "demand", "softened"]),
]
NEU_FACTS = [
    ("We repurchased ${x} million of shares and maintained our quarterly dividend.", ["repurchased", "dividend", "shares"]),
    ("We completed the integration of a recent acquisition and remain on track with our plan.", ["integration", "acquisition", "track"]),
    ("Capital expenditures were ${x} million as we continued investing in capacity.", ["capital", "expenditures", "capacity"]),
]
POS_OPEN = ["We are very pleased with our strong execution this quarter.", "This was an excellent quarter with robust demand across the business.", "Momentum was strong and we exceeded our own expectations."]
NEG_OPEN = ["This was a challenging quarter and results were weaker than we planned.", "We faced significant pressure this quarter and fell short of our goals.", "Results were disappointing as demand softened and costs rose."]
NEU_OPEN = ["This quarter was in line with our expectations.", "Results were broadly consistent with our plan.", "We delivered a steady quarter."]


def money(v: float, style: str) -> str:
    if style == "B" and v >= 1000:
        return f"${v / 1000:.2f} billion"
    return f"${v:,.1f} million"


def sentiment_of(tone: float) -> str:
    return "positive" if tone > 0.25 else "negative" if tone < -0.25 else "neutral"


def fmt_date(d: date) -> str:
    return f"{MONTHS[d.month - 1]} {d.day}, {d.year}"


class Financials:
    def __init__(self, c: dict, qi: int, rng: random.Random, nq: int):
        steps_back = nq - 1 - qi
        qg = c["growth_pct"] / 400.0
        base = c["revenue_m"] / ((1 + qg) ** steps_back)
        r = base * (1 + rng.gauss(0, 0.01))
        self.tone = max(-1.0, min(1.0, c["tone"] + rng.gauss(0, 0.3)))
        r *= 1 + self.tone * 0.01
        self.revenue = round(r, -1) if r >= 1000 else round(r, 1)
        yoy = c["growth_pct"] / 100 + self.tone * 0.03 + rng.gauss(0, 0.012)
        self.revenue_py = round(self.revenue / (1 + yoy), -1) if self.revenue >= 1000 else round(self.revenue / (1 + yoy), 1)
        self.yoy = round((self.revenue / self.revenue_py - 1) * 100, 1)
        self.gm = round(min(99.0, c["gross_margin"] + self.tone * 1.5 + rng.gauss(0, 0.8)), 1) if c["gross_margin"] < 100 else 100.0
        self.om = round(c["op_margin"] + self.tone * 2.0 + rng.gauss(0, 0.8), 1)
        self.gross_profit = round(self.revenue * self.gm / 100, 1)
        self.op_income = round(self.revenue * self.om / 100, 1)
        self.net_income = round(self.op_income * 0.78, 1)
        self.shares = c["revenue_m"] / 10.0
        self.eps = round(self.net_income / self.shares, 2)
        self.fcf = round(self.net_income * rng.uniform(0.8, 1.3), 1)
        gq = qg + self.tone * 0.008
        mid = self.revenue * (1 + gq)
        w = rng.choice([0.015, 0.02, 0.025])
        lo, hi = mid * (1 - w), mid * (1 + w)
        self.g_lo = round(lo, -1) if lo >= 1000 else round(lo, 0)
        self.g_hi = round(hi, -1) if hi >= 1000 else round(hi, 0)
        if self.g_lo == self.g_hi:
            self.g_hi += 10 if self.g_hi >= 1000 else 1
        self.seg_rev = round(self.revenue * rng.uniform(0.35, 0.6), -1 if self.revenue >= 1000 else 1)
        self.net_py = round(self.net_income / (1 + rng.uniform(-0.1, 0.25)), 1)
        self.eps_py = round(self.net_py / self.shares, 2)

    def metrics(self, period: str, which: set[str]) -> list[dict]:
        full = {
            "revenue": (self.revenue, "USD_m"), "net_income": (self.net_income, "USD_m"), "eps": (self.eps, "USD"),
            "gross_margin": (self.gm, "pct"), "operating_margin": (self.om, "pct"), "revenue_growth_yoy": (self.yoy, "pct"),
            "free_cash_flow": (self.fcf, "USD_m"), "guidance_revenue_low": (self.g_lo, "USD_m"), "guidance_revenue_high": (self.g_hi, "USD_m"),
        }
        return [{"name": n, "value": v, "unit": u, "period": period} for n, (v, u) in full.items() if n in which]


def pick_facts(c: dict, f: Financials, rng: random.Random, n: int = 3) -> list[tuple[str, list[str]]]:
    v = VOCAB[c["sector"]]
    out: list[tuple[str, list[str]]] = []
    # Compose facts so a document reads coherently: strong tone -> mostly same-signed facts plus a neutral one.
    if f.tone > 0.25:
        plan = [POS_FACTS, POS_FACTS, NEU_FACTS]
    elif f.tone < -0.25:
        plan = [NEG_FACTS, NEG_FACTS, NEU_FACTS]
    else:
        plan = [NEU_FACTS, POS_FACTS, NEG_FACTS]
    rng.shuffle(plan)
    used: set[str] = set()
    for i in range(n):
        pool = plan[i % len(plan)]
        for _try in range(6):
            tmpl, kws = rng.choice(pool)
            if tmpl not in used:
                break
        used.add(tmpl)
        x = round(rng.uniform(12, 480), 0)
        text = tmpl.format(product=v["product"], driver=v["driver"], headwind=v["headwind"], Headwind=v["headwind"].capitalize(),
                           customers=v["customers"], x=f"{x:,.0f}")
        kw = [k.format(product0=v["product"].split()[0], driver0=v["driver"].split()[0], headwind0=v["headwind"].split()[0]) for k in kws]
        out.append((text, [k.lower() for k in kw]))
    return out


# ------------------------------------------------------------------ documents ---
def transcript(c: dict, f: Financials, q: str, year: int, d: date, rng: random.Random) -> tuple[str, list[dict], str]:
    v = VOCAB[c["sector"]]
    period = f"{q} {year}"
    facts = pick_facts(c, f, rng)
    style = rng.choice(["B", "M"])
    opener = rng.choice(POS_OPEN if f.tone > 0.25 else NEG_OPEN if f.tone < -0.25 else NEU_OPEN)
    analysts = rng.sample(ANALYSTS, 2)
    verb = "grew" if f.yoy >= 0 else "declined"
    rev_s = rng.choice([
        f"Total revenue for the quarter was {money(f.revenue, style)}, and revenue {verb} {abs(f.yoy):.1f}% year over year.",
        f"Revenue came in at {money(f.revenue, style)}, {'up' if f.yoy >= 0 else 'down'} {abs(f.yoy):.1f}% compared to the same quarter a year ago.",
        f"We reported revenue of {money(f.revenue, style)} in the {ORD[q]} quarter of {year}, which {verb} {abs(f.yoy):.1f}% year-over-year.",
    ])
    gm_s = rng.choice([f"Gross margin was {f.gm:.1f}% for the quarter.", f"Our gross margin came in at {f.gm:.1f}%."]) if f.gm < 100 else "Net interest and fee income formed the bulk of our top line."
    om_s = rng.choice([f"Operating margin was {f.om:.1f}%.", f"Operating margin came in at {f.om:.1f}% this quarter."])
    ni_s = rng.choice([f"Net income was {money(f.net_income, 'M')}, or ${f.eps:.2f} per diluted share.", f"Net income came in at {money(f.net_income, 'M')} and diluted EPS was ${f.eps:.2f}."])
    fcf_s = rng.choice([f"Free cash flow was {money(f.fcf, 'M')} for the quarter.", f"We generated free cash flow of {money(f.fcf, 'M')}."])
    gs = rng.choice([
        f"For the {ORD[NEXT_Q[q]]} quarter, we expect revenue between {money(f.g_lo, style)} and {money(f.g_hi, style)}.",
        f"Looking ahead, we are guiding next quarter revenue to a range of {money(f.g_lo, style)} to {money(f.g_hi, style)}.",
    ])
    seg = f"{v['seg']} revenue was {money(f.seg_rev, 'M')} in the quarter, a distinct contributor to the total."
    cost = f"Cost of revenue was {money(f.revenue - f.gross_profit, 'M')} and headcount ended the quarter at {rng.randint(2000, 40000):,} employees."
    lines = [
        f"{c['name']} ({c['ticker']}) {q} {year} Earnings Call Transcript", f"Date: {fmt_date(d)}",
        f"Participants: {c['ceo']}, Chief Executive Officer; {c['cfo']}, Chief Financial Officer", "",
        f"Operator: Good morning and welcome to the {c['name']} {ORD[q]} quarter {year} earnings conference call. This call contains forward-looking statements. I will now turn the call over to {c['ceo']}.",
        f"{c['ceo']}, Chief Executive Officer: Thank you, operator, and thanks everyone for joining. {opener} {facts[0][0]} {facts[1][0]}",
        f"{c['ceo']}, Chief Executive Officer: {facts[2][0]} I will now hand over to {c['cfo']} to walk through the financials.",
        f"{c['cfo']}, Chief Financial Officer: Thanks. {rev_s} {seg} {cost}",
        f"{c['cfo']}, Chief Financial Officer: {gm_s} {om_s} {ni_s} {fcf_s}",
        f"{c['cfo']}, Chief Financial Officer: {gs} This outlook assumes stable market conditions and no further changes in our {v['headwind']}.",
        "", "Question-and-Answer Session", "",
        f"Operator: Our first question comes from {analysts[0][0]} with {analysts[0][1]}.",
        f"{analysts[0][0]}, {analysts[0][1]}: Thanks for taking my question. Can you talk about the demand environment and how {v['driver']} is trending?",
        f"{c['ceo']}, Chief Executive Officer: Sure. We continue to see {v['driver']} as a key theme, and we are watching {v['headwind']} closely.",
        f"Operator: Our next question comes from {analysts[1][0]} with {analysts[1][1]}.",
        f"{analysts[1][0]}, {analysts[1][1]}: How should we think about margins and capital allocation from here?",
        f"{c['cfo']}, Chief Financial Officer: We remain disciplined on costs and will keep investing where returns are highest. Thank you all for joining today.",
    ]
    gold = f.metrics(period, {"revenue", "revenue_growth_yoy", "gross_margin" if f.gm < 100 else "", "operating_margin", "net_income", "eps", "free_cash_flow", "guidance_revenue_low", "guidance_revenue_high"})
    key = [{"text": t, "keywords": k} for t, k in facts]
    return "\n".join(lines), gold, json.dumps(key)


def statement(c: dict, f: Financials, q: str, year: int, d: date, rng: random.Random) -> tuple[str, list[dict]]:
    period = f"{q} {year}"
    cur, prev = f"{q} {year}", f"{q} {year - 1}"
    cogs, cogs_py = round(f.revenue - f.gross_profit, 1), round(f.revenue_py * (1 - f.gm / 100 + rng.uniform(-0.01, 0.01)), 1)
    gp_py = round(f.revenue_py - cogs_py, 1)
    opex = round(f.gross_profit - f.op_income, 1)
    opex_py = round(opex * rng.uniform(0.88, 1.02), 1)
    oi_py = round(gp_py - opex_py, 1)
    ocf = round(f.fcf + f.revenue * rng.uniform(0.02, 0.05), 1)
    capex = round(ocf - f.fcf, 1)
    fcf_py = round(f.fcf * rng.uniform(0.8, 1.1), 1)
    ocf_py = round(fcf_py + capex * rng.uniform(0.85, 1.0), 1)
    capex_py = round(ocf_py - fcf_py, 1)

    def row(label: str, a: float, b: float, d2: bool = False) -> str:
        fa = f"{a:,.2f}" if d2 else f"{a:,.1f}"
        fb = f"{b:,.2f}" if d2 else f"{b:,.1f}"
        return f"{label} | {fa} | {fb}"

    assets = round(f.revenue * rng.uniform(5, 9), 1)
    cash = round(assets * rng.uniform(0.08, 0.2), 1)
    liab = round(assets * rng.uniform(0.35, 0.6), 1)
    text = "\n".join([
        f"Condensed Financial Statements - {c['name']} ({c['ticker']}) - {cur} (unaudited)",
        "All amounts in USD millions, except per-share data.", "",
        "Income Statement", f"Line item | {cur} | {prev}",
        row("Revenue", f.revenue, f.revenue_py), row("Cost of revenue", cogs, cogs_py), row("Gross profit", f.gross_profit, gp_py),
        row("Operating expenses", opex, opex_py), row("Operating income", f.op_income, oi_py), row("Net income", f.net_income, f.net_py),
        row("Diluted EPS", f.eps, f.eps_py, True), "",
        "Balance Sheet", f"Line item | {cur} | {prev}",
        row("Cash and equivalents", cash, round(cash * rng.uniform(0.85, 1.1), 1)), row("Total assets", assets, round(assets * rng.uniform(0.9, 1.0), 1)),
        row("Total liabilities", liab, round(liab * rng.uniform(0.9, 1.05), 1)), "",
        "Cash Flow Statement", f"Line item | {cur} | {prev}",
        row("Net cash from operating activities", ocf, ocf_py), row("Capital expenditures", capex, capex_py), row("Free cash flow", f.fcf, fcf_py),
    ])
    om_disp = round(f.op_income / f.revenue * 100, 1)
    gm_disp = round(f.gross_profit / f.revenue * 100, 1)
    g_disp = round((f.revenue / f.revenue_py - 1) * 100, 1)
    gold = [
        {"name": "revenue", "value": f.revenue, "unit": "USD_m", "period": period},
        {"name": "net_income", "value": f.net_income, "unit": "USD_m", "period": period},
        {"name": "eps", "value": f.eps, "unit": "USD", "period": period},
        {"name": "free_cash_flow", "value": f.fcf, "unit": "USD_m", "period": period},
        {"name": "revenue_growth_yoy", "value": g_disp, "unit": "pct", "period": period},
        {"name": "operating_margin", "value": om_disp, "unit": "pct", "period": period},
    ]
    if f.gm < 100:
        gold.append({"name": "gross_margin", "value": gm_disp, "unit": "pct", "period": period})
    return text, gold


NEWS_HEAD_POS = ["{n} Beats Expectations as {driver} Lifts Results", "{n} Posts Strong Quarter, Raises Outlook", "{n} Shares Jump After Record Results"]
NEWS_HEAD_NEG = ["{n} Falls Short as {headwind} Hits Results", "{n} Shares Slide After Weak Quarter", "{n} Cuts Outlook Amid Mounting Pressure"]
NEWS_HEAD_NEU = ["{n} Reports In-Line Quarter", "{n} Results Meet Expectations", "{n} Posts Steady Quarterly Results"]
EVENT_POS = ["{n} Wins Major Contract, Expanding Its Lead in {sector}", "{n} Announces Breakthrough Product Launch to Strong Demand"]
EVENT_NEG = ["{n} Faces Regulatory Investigation and Customer Delays", "{n} Announces Layoffs and Warns of Further Weakness"]


def news_earnings(c: dict, f: Financials, q: str, year: int, d: date, rng: random.Random) -> tuple[str, list[dict], list[dict], str]:
    v = VOCAB[c["sector"]]
    period = f"{q} {year}"
    tone = f.tone
    heads = NEWS_HEAD_POS if tone > 0.25 else NEWS_HEAD_NEG if tone < -0.25 else NEWS_HEAD_NEU
    title = rng.choice(heads).format(n=c["name"], driver=v["driver"], headwind=v["headwind"])
    style = rng.choice(["B", "M"])
    verb = "rose" if f.yoy >= 0 else "fell"
    facts = pick_facts(c, f, rng, n=2)
    analyst = rng.choice(ANALYSTS)
    mood = ("Investors welcomed the strong results and robust demand." if tone > 0.25
            else "Investors reacted negatively to the weak results and mounting pressure." if tone < -0.25
            else "Investors had little reaction to the steady, in-line report.")
    paras = [
        f"{c['name']} ({c['ticker']}) reported {ORD[q]}-quarter {year} results on {fmt_date(d)}. Revenue was {money(f.revenue, style)}, and revenue {verb} {abs(f.yoy):.1f}% from a year ago.",
        f"Diluted earnings per share were ${f.eps:.2f}, and net income was {money(f.net_income, 'M')}. {mood}",
        f"{facts[0][0]} {facts[1][0]}",
        f"The company expects next-quarter revenue of {money(f.g_lo, style)} to {money(f.g_hi, style)}.",
        f"\"{'The picture is encouraging' if tone > 0.25 else 'We remain cautious' if tone < -0.25 else 'The report was largely as expected'},\" said {analyst[0]} of {analyst[1]}.",
    ]
    body = "".join(f"<p>{html.escape(p)}</p>\n" for p in paras)
    page = f"""<!DOCTYPE html><html><head><title>{html.escape(title)} | {rng.choice(FIRMS_NEWS)}</title>
<script>var tracking = "ignore me: revenue $999 billion";</script><style>.x{{color:red}}</style></head>
<body><nav>Home | Markets | Technology | Subscribe now</nav>
<article><h1>{html.escape(title)}</h1><div class="byline">By Staff Reporter | {fmt_date(d)}</div>
{body}</article><footer>Copyright. All rights reserved. Sign up for our newsletter.</footer></body></html>"""
    gold = f.metrics(period, {"revenue", "revenue_growth_yoy", "eps", "net_income", "guidance_revenue_low", "guidance_revenue_high"})
    return page, gold, [{"text": t, "keywords": k} for t, k in facts], title


def news_event(c: dict, tone: float, d: date, rng: random.Random) -> tuple[str, list[dict], str]:
    v = VOCAB[c["sector"]]
    pos = tone > 0
    title = rng.choice(EVENT_POS if pos else EVENT_NEG).format(n=c["name"], sector=c["sector"])
    if pos:
        paras = [
            f"{c['name']} ({c['ticker']}) said on {fmt_date(d)} that it secured a significant win, strengthening its {v['product']}.",
            f"The company described strong demand from {v['customers']} and an exceptional pipeline, and analysts called the move an impressive success.",
            f"Management said {v['driver']} remains a tailwind and that it is optimistic about growth in the coming quarters.",
        ]
        facts = [{"text": paras[0], "keywords": ["secured", "win", v["product"].split()[0]]}]
    else:
        paras = [
            f"{c['name']} ({c['ticker']}) disclosed on {fmt_date(d)} a setback that weighs on its {v['product']}.",
            f"The company warned of delays and disruption, citing {v['headwind']}, and analysts called the news disappointing and concerning.",
            "Shares came under pressure as investors weighed the risk of a prolonged slowdown and possible litigation.",
        ]
        facts = [{"text": paras[0], "keywords": ["setback", "weighs", v["product"].split()[0]]}]
    body = "".join(f"<p>{html.escape(p)}</p>\n" for p in paras)
    page = f"<!DOCTYPE html><html><head><title>{html.escape(title)}</title></head><body><nav>Menu</nav><article><h1>{html.escape(title)}</h1>\n{body}</article><footer>Ads</footer></body></html>"
    return page, facts, title


def research_note(c: dict, f: Financials, q: str, year: int, d: date, rng: random.Random) -> tuple[str, list[dict], list[dict]]:
    v = VOCAB[c["sector"]]
    period = f"{q} {year}"
    rating = "Overweight" if f.tone > 0.25 else "Underweight" if f.tone < -0.25 else "Neutral"
    analyst = rng.choice(ANALYSTS)[0]
    facts = pick_facts(c, f, rng, n=2)
    thesis = (f"We see upside as {v['driver']} compounds and execution remains strong." if f.tone > 0.25
              else f"We see downside risk as {v['headwind']} pressures weak results and the outlook is uncertain." if f.tone < -0.25
              else "We see a balanced risk-reward and keep our view unchanged.")
    est = round(f.revenue * (1 + rng.uniform(0.01, 0.04)), -1 if f.revenue >= 1000 else 1)
    text = "\n".join([
        f"INTERNAL RESEARCH NOTE - CONFIDENTIAL - {c['sector']}", f"Company: {c['name']} ({c['ticker']})", f"Analyst: {analyst}", f"Date: {fmt_date(d)}",
        f"Rating: {rating}", "", "Summary", thesis,
        f"{c['name']} reported {q} {year} revenue of {money(f.revenue, 'M')}, with revenue {'growing' if f.yoy >= 0 else 'declining'} {abs(f.yoy):.1f}% year over year. Diluted EPS was ${f.eps:.2f}.",
        "", "Key points", facts[0][0], facts[1][0], "",
        "Estimates", f"We estimate the next quarter revenue near {money(est, 'M')} and see consensus slightly below our view.", "",
        "Risks", f"The key risks are {v['headwind']} and valuation relative to peers.",
    ])
    gold = f.metrics(period, {"revenue", "revenue_growth_yoy", "eps"})
    return text, gold, [{"text": t, "keywords": k} for t, k in facts]


# ----------------------------------------------------------------------- main ---
def build(out: Path, seed: int = 7, quarters: int = 4) -> dict:
    out = Path(out)
    for sub in ("transcripts", "statements", "news", "notes"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    qs = QUARTERS[-quarters:]
    for ci, c in enumerate(COMPANIES):
        rng = random.Random(f"{seed}-{c['ticker']}")
        for qi, (q, year, base_d) in enumerate(qs):
            f = Financials(c, qi, rng, len(qs))
            d0 = base_d + timedelta(days=(ci * 3) % 10)
            period = f"{q} {year}"
            slug = f"{c['ticker']}_{q}{year}"
            sent = sentiment_of(f.tone)

            def add(path: Path, dtype: str, title: str, d: date, cls: str, gold: dict, text: str):
                path.write_text(text, encoding="utf-8")
                manifest.append({
                    "id": path.stem, "file": str(path.relative_to(out)).replace("\\", "/"), "doc_type": dtype, "title": title,
                    "company": c["name"], "ticker": c["ticker"], "sector": c["sector"], "date": d.isoformat(), "period": period,
                    "classification": cls, "gold": gold,
                })

            t_text, t_gold, t_facts = transcript(c, f, q, year, d0, rng)
            add(out / "transcripts" / f"{slug}_transcript.txt", "transcript", f"{c['name']} ({c['ticker']}) {q} {year} Earnings Call Transcript",
                d0, "synthetic", {"metrics": [m for m in t_gold if m["name"]], "key_facts": json.loads(t_facts), "sentiment": sent, "tone": round(f.tone, 3)}, t_text)

            s_text, s_gold = statement(c, f, q, year, d0, rng)
            add(out / "statements" / f"{slug}_statements.txt", "statement", f"Condensed Financial Statements - {c['name']} - {q} {year}",
                d0, "synthetic", {"metrics": s_gold, "key_facts": [], "sentiment": "neutral", "tone": 0.0}, s_text)

            n_page, n_gold, n_facts, n_title = news_earnings(c, f, q, year, d0 + timedelta(days=rng.randint(0, 2)), rng)
            nd = d0 + timedelta(days=1)
            add(out / "news" / f"{slug}_news.html", "news", n_title, nd, "synthetic",
                {"metrics": n_gold, "key_facts": n_facts, "sentiment": sent, "tone": round(f.tone, 3)}, n_page)

            if rng.random() < 0.45:
                et = max(-1.0, min(1.0, f.tone + rng.gauss(0, 0.4)))
                if abs(et) > 0.2:
                    ed = min(d0 + timedelta(days=rng.randint(10, 40)), date(2026, 12, 16))
                    e_page, e_facts, e_title = news_event(c, et, ed, rng)
                    add(out / "news" / f"{slug}_event.html", "news", e_title, ed, "synthetic",
                        {"metrics": [], "key_facts": e_facts, "sentiment": "positive" if et > 0 else "negative", "tone": round(et, 3)}, e_page)

            if rng.random() < 0.6:
                r_text, r_gold, r_facts = research_note(c, f, q, year, d0 + timedelta(days=rng.randint(3, 8)), rng)
                rd = min(d0 + timedelta(days=5), date(2026, 12, 16))
                add(out / "notes" / f"{slug}_note.txt", "note", f"Research note: {c['name']} {q} {year}", rd, "confidential",
                    {"metrics": r_gold, "key_facts": r_facts, "sentiment": sent, "tone": round(f.tone, 3)}, r_text)
    (out / "manifest.json").write_text(json.dumps({"seed": seed, "documents": manifest}, indent=2), encoding="utf-8")
    return {"documents": len(manifest), "out": str(out)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).parent / "output"))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--quarters", type=int, default=4, choices=range(1, 5))
    a = ap.parse_args()
    info = build(Path(a.out), a.seed, a.quarters)
    print(f"Generated {info['documents']} documents in {info['out']}")
