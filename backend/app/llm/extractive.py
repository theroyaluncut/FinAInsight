"""Offline, rule-based provider. No network, no API key, deterministic.

It is the fallback when no external LLM is configured or allowed (e.g. confidential documents),
and the baseline the evaluation harness compares against. Summaries are made only of sentences
copied from the source, so they cannot hallucinate; metrics come from regex patterns and table rows.
"""
from __future__ import annotations

import re
from collections.abc import Iterator

from app.ingest import sentiment as lex
from app.ingest.normalize import split_sentences
from app.llm.base import (
    METRIC_CATALOG,
    AnswerStream,
    ChatContext,
    DocMeta,
    LLMProvider,
    MetricOut,
    SummaryOut,
)

# ---------------------------------------------------------------- amounts ---
_AMT = re.compile(r"\$\s?(?P<num>\d[\d,]*(?:\.\d+)?)\s?(?P<unit>[Bb]illion|[Mm]illion|[Tt]housand|bn|mm|B|M|K)?(?![A-Za-z])")
_PCT = r"(?P<pct>\d+(?:\.\d+)?)\s?%"
_ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4}
_QTR = re.compile(r"\bQ([1-4])\s*(?:FY)?\s*'?(20\d{2})\b")
_QTR_WORD = re.compile(r"\b(first|second|third|fourth)\s+quarter(?:\s+of)?(?:\s+fiscal)?(?:\s+year)?\s*(20\d{2})?", re.I)
_GUIDE = re.compile(r"\b(expect|guid|outlook|forecast|project|anticipate|next quarter|full[- ]year|fiscal 20\d\d guidance)", re.I)
_FWD = re.compile(
    r"\b(we expect|we anticipate|expects?|expected to|anticipate[sd]?|outlook|forecast|we(?:'re| are) guiding|guiding|"
    r"guidance for|next[- ]quarter|coming quarter|going forward|for the full[- ]year|for fiscal 20\d\d|for the (?:first|second|third|fourth) quarter of (?:fiscal )?20\d\d)",
    re.I,
)
_REV_PREV_OK = {"total", "net", "consolidated", "quarterly", "our", "the", "record", "of", "a", "and", "reported", "delivered", "posted", "with", "in", "on", "overall", "company"}
_SKIP_PREFIX = re.compile(r"^(?:[A-Z][\w.'-]+(?:\s[A-Z][\w.'-]+){0,3})(?:,\s*[^:]{2,70})?:\s+")
_FILLER = re.compile(r"\b(thank you|thanks|good (morning|afternoon|evening)|next question|operator|welcome to|forward-looking statements|safe harbor|please go ahead)\b", re.I)

_EVENT = re.compile(
    r"\b(record|raised|lowered|agreement|contract|restructuring|charge|churn|integration|acquisition|efficiency|repurchased?|dividend|"
    r"launch(?:ed)?|approval|setback|secured|breakthrough|delays?|investigation|layoffs|outlook|guidance|cut|warned)", re.I)
_RISK_WORDS = re.compile(
    r"\b(risk|headwind|pressure|uncertain|challeng|declin|slowdown|competit|regulat|litigation|supply|inflation|"
    r"weak|softness|shortfall|delay|disrupt|cautious|volatil|impair|recall|tariff|churn)", re.I)
_KEY_WORDS = re.compile(
    r"\b(revenue|margin|guidance|growth|record|expect|outlook|quarter|eps|earnings|cash flow|demand|customers?|"
    r"raised|lowered|beat|missed|launch|approval|acquisition|backlog|bookings|orders|dividend|buyback|repurchase|agreement|contract|"
    r"restructuring|charge|churn|integration|efficiency|expenditures|delays?|investigation|layoffs|breakthrough|win|secured|setback)", re.I)


def to_usd_m(num: str, unit: str | None) -> float | None:
    v = float(num.replace(",", ""))
    if unit is None:
        return None
    u = unit.lower()
    if u in ("billion", "bn", "b"):
        return v * 1000.0
    if u in ("million", "mm", "m"):
        return v
    if u in ("thousand", "k"):
        return v / 1000.0
    return None


def find_amounts(sentence: str) -> list[tuple[float | None, float, str | None]]:
    """(value_in_usd_millions_or_None, raw_number, unit). A missing unit on an earlier amount inherits the next one's."""
    found = [(m.group("num"), m.group("unit"), m.start()) for m in _AMT.finditer(sentence)]
    out: list[tuple[float | None, float, str | None]] = []
    for i, (num, unit, _) in enumerate(found):
        u = unit
        if u is None:
            for _, nxt, _ in found[i + 1 :]:
                if nxt:
                    u = nxt
                    break
        out.append((to_usd_m(num, u), float(num.replace(",", "")), u))
    return out


def detect_period(text: str, hint: str | None = None) -> str | None:
    if hint:
        return hint
    m = _QTR.search(text[:4000])
    if m:
        return f"Q{m.group(1)} {m.group(2)}"
    m = _QTR_WORD.search(text[:4000])
    if m and m.group(2):
        return f"Q{_ORD[m.group(1).lower()]} {m.group(2)}"
    return None


def _strip_speaker(s: str) -> str:
    return _SKIP_PREFIX.sub("", s, count=1).strip()


def _total_rev_context(prev: str) -> bool:
    """True when the word before 'revenue' marks company-level revenue (not a segment like 'cloud revenue')."""
    return (not prev) or prev in _REV_PREV_OK or bool(re.fullmatch(r"(?:q[1-4]|fy)?'?\d{2,4}|quarter|results?|year", prev))


def _first_rev_amount(sentence: str, label_re: re.Pattern) -> float | None:
    """First dollar amount after a *total* revenue mention (segment revenue like 'cloud revenue' is skipped)."""
    for m in label_re.finditer(sentence):
        before = sentence[: m.start()].split()
        prev = before[-1].lower().strip(",.;:()") if before else ""
        if not _total_rev_context(prev):
            continue
        for val, _raw, _u in find_amounts(sentence[m.end() :]):
            if val is not None:
                return val
    return None


# ------------------------------------------------------- metric extraction ---
_RE_REV = re.compile(r"\brevenues?\b", re.I)
_RE_NI = re.compile(r"\bnet (?:income|earnings|profit)\b(?: attributable[^$]{0,40})?", re.I)
_RE_NLOSS = re.compile(r"\bnet loss\b", re.I)
_RE_FCF = re.compile(r"\bfree cash flow\b", re.I)
_RE_EPS = re.compile(r"\b(?:diluted\s+)?(?:EPS|earnings per (?:diluted )?share)\b", re.I)
_RE_EPS2 = re.compile(r"\$(?P<v>\d+\.\d{2})\s+per\s+(?:diluted\s+)?share", re.I)
_RE_GM = re.compile(r"\bgross (?:profit )?margin\b[^%\n]{0,60}?" + _PCT, re.I)
_RE_OM = re.compile(r"\b(?:operating|operating income) margin\b[^%\n]{0,60}?" + _PCT, re.I)
_RE_YOY = re.compile(r"(?:year[- ]over[- ]year|\bYoY\b|\by/y\b|from (?:(?:a|the same quarter a) )?year (?:ago|earlier)|(?:versus|compared (?:to|with)) (?:the )?(?:same quarter|prior[- ]year|a year ago|last year))", re.I)
_RE_GROWTH = re.compile(
    r"\b(?P<verb>grew|grow(?:ing)?|growth|increased?|increasing|rose|up|expanded|climbed|jumped|surged|declin(?:ed?|ing)|decreased?|decreasing|fell|down|dropped|contracted|slid)\b[^%\n$]{0,30}?" + _PCT,
    re.I,
)
_NEG_VERBS = {"declined", "decline", "declining", "decreased", "decrease", "decreasing", "fell", "down", "dropped", "contracted", "slid"}


def _clip(s: str, n: int = 260) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return s if len(s) <= n else s[: n - 1] + "…"


def _table_metrics(text: str, period: str | None) -> list[MetricOut]:
    scale = 1.0
    head = text[:1500].lower()
    if re.search(r"in (?:usd )?thousands|\(\$?\s?000s?\)|\$ in thousands", head):
        scale = 0.001
    elif re.search(r"in (?:usd )?billions|\$ in billions", head):
        scale = 1000.0
    rows: dict[str, list[float]] = {}
    spans: dict[str, str] = {}
    for line in text.split("\n"):
        if "|" not in line:
            continue
        cells = [c.strip() for c in line.split("|")]
        label = cells[0].lower()
        nums = []
        for c in cells[1:]:
            c2 = c.replace(",", "").replace("$", "").strip()
            neg = c2.startswith("(") and c2.endswith(")")
            c2 = c2.strip("()")
            try:
                v = float(c2)
                nums.append(-v if neg else v)
            except ValueError:
                continue
        if not nums:
            continue
        key = None
        if re.fullmatch(r"(total |net )?revenues?( \(net\))?", label):
            key = "revenue"
        elif re.fullmatch(r"gross profit", label):
            key = "gross_profit"
        elif re.fullmatch(r"(operating income|income from operations|operating profit)", label):
            key = "operating_income"
        elif re.fullmatch(r"net (income|earnings|profit)( \(loss\))?", label):
            key = "net_income"
        elif re.fullmatch(r"(diluted eps|diluted earnings per share|earnings per share \(diluted\)|eps \(diluted\)|diluted)", label):
            key = "eps"
        elif re.fullmatch(r"free cash flow", label):
            key = "free_cash_flow"
        if key and key not in rows:
            rows[key] = nums
            spans[key] = _clip(line)
    out: list[MetricOut] = []

    def add(name: str, value: float, span: str):
        out.append(MetricOut(name, round(value, 4), METRIC_CATALOG[name][1], period, span))

    if "revenue" in rows:
        add("revenue", rows["revenue"][0] * scale, spans["revenue"])
        if len(rows["revenue"]) >= 2 and rows["revenue"][1] > 0:
            add("revenue_growth_yoy", (rows["revenue"][0] / rows["revenue"][1] - 1) * 100, spans["revenue"])
    if "net_income" in rows:
        add("net_income", rows["net_income"][0] * scale, spans["net_income"])
    if "eps" in rows:
        add("eps", rows["eps"][0], spans["eps"])
    if "free_cash_flow" in rows:
        add("free_cash_flow", rows["free_cash_flow"][0] * scale, spans["free_cash_flow"])
    if "revenue" in rows and rows["revenue"][0] > 0:
        if "gross_profit" in rows:
            add("gross_margin", rows["gross_profit"][0] / rows["revenue"][0] * 100, f"{spans['gross_profit']} ÷ {spans['revenue']}")
        if "operating_income" in rows:
            add("operating_margin", rows["operating_income"][0] / rows["revenue"][0] * 100, f"{spans['operating_income']} ÷ {spans['revenue']}")
    return out


def extract_metrics_rules(text: str, period_hint: str | None = None) -> list[MetricOut]:
    period = detect_period(text, period_hint)
    found: dict[str, MetricOut] = {}

    def put(name: str, value: float, span: str):
        if name not in found:
            found[name] = MetricOut(name, round(value, 4), METRIC_CATALOG[name][1], period, _clip(span))

    for m in _table_metrics(text, period):
        found[m.name] = m

    for raw_sentence in split_sentences(text):
        s = _strip_speaker(raw_sentence)
        is_guide = bool(_FWD.search(s))
        has_rev = any(
            _total_rev_context((s[: mm.start()].split() or [""])[-1].lower().strip(",.;:()")) for mm in _RE_REV.finditer(s)
        )
        mentions_rev = bool(_RE_REV.search(s))

        if is_guide and mentions_rev and ("guidance_revenue_low" not in found):
            amts = [a for a in find_amounts(s) if a[0] is not None]
            if len(amts) >= 2:
                lo, hi = sorted(a[0] for a in amts[:2])
                put("guidance_revenue_low", lo, s)
                put("guidance_revenue_high", hi, s)
            continue
        if is_guide:
            continue

        if has_rev and "revenue" not in found:
            v = _first_rev_amount(s, _RE_REV)
            if v is not None:
                put("revenue", v, s)
        if has_rev and "revenue_growth_yoy" not in found and _RE_YOY.search(s):
            g = _RE_GROWTH.search(s)
            if g:
                pct = float(g.group("pct"))
                put("revenue_growth_yoy", -pct if g.group("verb").lower() in _NEG_VERBS else pct, s)
        if "net_income" not in found:
            m = _RE_NLOSS.search(s)
            if m:
                for val, _r, _u in find_amounts(s[m.end() :]):
                    if val is not None:
                        put("net_income", -val, s)
                        break
            else:
                m = _RE_NI.search(s)
                if m:
                    for val, _r, _u in find_amounts(s[m.end() :]):
                        if val is not None:
                            put("net_income", val, s)
                            break
        if "free_cash_flow" not in found:
            m = _RE_FCF.search(s)
            if m:
                for val, _r, _u in find_amounts(s[m.end() :]):
                    if val is not None:
                        neg = bool(re.search(r"negative free cash flow|free cash (?:outflow|burn)|used", s[: m.end() + 20], re.I))
                        put("free_cash_flow", -val if neg else val, s)
                        break
        if "eps" not in found:
            m = _RE_EPS2.search(s)
            loss = re.search(r"\bloss per (?:diluted )?share\b[^$]{0,20}\$(\d+\.\d+)", s, re.I)
            if loss:
                put("eps", -float(loss.group(1)), s)
            elif m:
                put("eps", float(m.group("v")), s)
            else:
                m = _RE_EPS.search(s)
                if m:
                    amt = _AMT.search(s[m.end() :])
                    if amt:
                        v = float(amt.group("num").replace(",", ""))
                        neg = bool(re.search(r"\bloss\b", s[max(0, m.start() - 20) : m.end() + 25], re.I))
                        put("eps", -v if neg else v, s)
        if "gross_margin" not in found:
            m = _RE_GM.search(s)
            if m:
                put("gross_margin", float(m.group("pct")), s)
        if "operating_margin" not in found:
            m = _RE_OM.search(s)
            if m:
                put("operating_margin", float(m.group("pct")), s)

    order = list(METRIC_CATALOG)
    return sorted(found.values(), key=lambda x: order.index(x.name))


# ----------------------------------------------------------- summarization ---
def _tokens(s: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9$%.]+", s.lower()) if len(t) > 2}


def _score_sentence(s: str, pos_frac: float, metric_spans: list[str]) -> float:
    if _FILLER.search(s) or len(s) < 35:
        return -5.0
    score = 0.0
    nums = len(re.findall(r"\d", s))
    score += min(2.0, nums / 3.0)
    score += 1.5 * min(2, len(_KEY_WORDS.findall(s)))
    if _EVENT.search(s):
        score += 3.0
    if pos_frac < 0.2:
        score += 1.0
    if len(s) > 320:
        score -= 3.0
    if "?" in s:
        score -= 4.0
    if any(sp and (sp[:60] in s or s[:60] in sp) for sp in metric_spans):
        score += 3.0
    return score


def _select(sentences: list[str], k: int, scorer, min_score: float = 0.5) -> list[str]:
    ranked = sorted(range(len(sentences)), key=lambda i: -scorer(i, sentences[i]))
    chosen: list[int] = []
    for i in ranked:
        if scorer(i, sentences[i]) < min_score or len(chosen) >= k:
            break
        t = _tokens(sentences[i])
        if any(len(t & _tokens(sentences[j])) / max(1, len(t | _tokens(sentences[j]))) > 0.6 for j in chosen):
            continue
        chosen.append(i)
    return [sentences[i] for i in sorted(chosen)]


class ExtractiveProvider(LLMProvider):
    name = "extractive"
    is_external = False
    summary_model = "rules-v1"
    chat_model = "rules-v1"
    sentiment_model = "lexicon-v1"

    def summarize(self, text: str, meta: DocMeta) -> SummaryOut:
        sentences = [_strip_speaker(s) for s in split_sentences(text) if "|" not in s]
        metrics = extract_metrics_rules(text, meta.period)
        spans = [m.source_span or "" for m in metrics]
        n = max(1, len(sentences))

        def has_metric(s: str) -> bool:
            return any(sp and (sp[:60] in s or s[:60] in sp) for sp in spans)

        # Reserve slots: up to 3 sentences that carry reported figures, plus up to 3 qualitative ones.
        fig = _select(sentences, 3, lambda i, s: _score_sentence(s, i / n, spans) if has_metric(s) else -9.0)
        rest = _select(sentences, 3, lambda i, s: _score_sentence(s, i / n, spans) if not has_metric(s) else -9.0, min_score=1.5)
        key = [s for s in sentences if s in fig or s in rest]
        if not key:  # tables / statements: surface the reported line items themselves
            key = [m.source_span for m in metrics if m.source_span and "÷" not in m.source_span][:5]
        risks = _select(
            sentences, 3,
            lambda i, s: (3.0 * len(_RISK_WORDS.findall(s)) - (3.0 if _FILLER.search(s) or "?" in s else 0.0)) if len(s) > 35 else -1,
            min_score=3.0,
        )
        guidance = _select(
            sentences, 3,
            lambda i, s: (4.0 if _GUIDE.search(s) and re.search(r"\d", s) else 0.0) + (1.0 if re.search(r"\b(guidance|outlook)\b", s, re.I) else 0.0)
            - (3.0 if "?" in s or _FILLER.search(s) else 0.0),
            min_score=4.0,
        )
        label, score = lex.tag(text)
        return SummaryOut(
            headline=self._headline(meta, metrics, label, key),
            key_points=key, risks=risks, guidance=guidance,
            sentiment_label=label, sentiment_score=score,
        )

    @staticmethod
    def _headline(meta: DocMeta, metrics: list[MetricOut], label: str, key: list[str]) -> str:
        who = meta.company or meta.title or "Document"
        by = {m.name: m for m in metrics}
        bits = []
        if "revenue" in by:
            v = by["revenue"].value
            bits.append(f"revenue ${v / 1000:.2f}B" if v >= 1000 else f"revenue ${v:,.1f}M")
        g = by.get("revenue_growth_yoy")
        if g and "|" not in (g.source_span or ""):  # skip growth computed from table columns: it is not stated in the source
            bits.append(f"{g.value:+.1f}% YoY")
        if "eps" in by:
            bits.append(f"EPS ${by['eps'].value:.2f}")
        period = f" ({by['revenue'].period})" if "revenue" in by and by["revenue"].period else ""
        if bits:
            return f"{who}{period}: {', '.join(bits)}; overall tone {label}."
        return _clip(key[0], 200) if key else f"{who}: no headline figures found; overall tone {label}."

    def merge_summaries(self, parts: list[SummaryOut], meta: DocMeta) -> SummaryOut:
        def dedupe(items: list[str], k: int) -> list[str]:
            out: list[str] = []
            for it in items:
                if it not in out:
                    out.append(it)
            return out[:k]

        score = sum(p.sentiment_score for p in parts) / max(1, len(parts))
        return SummaryOut(
            headline=parts[0].headline,
            key_points=dedupe([k for p in parts for k in p.key_points], 7),
            risks=dedupe([k for p in parts for k in p.risks], 4),
            guidance=dedupe([k for p in parts for k in p.guidance], 3),
            sentiment_label=lex.label_for(score), sentiment_score=round(score, 4),
        )

    def extract_metrics(self, text: str, meta: DocMeta) -> list[MetricOut]:
        return extract_metrics_rules(text, meta.period)

    def classify_sentiment(self, texts: list[str]) -> list[tuple[str, float]]:
        return [(lex.label_for(s := lex.score_document(t)), max(-1.0, min(1.0, s))) for t in texts]

    def answer(self, question, contexts: list[ChatContext], history, market_note) -> AnswerStream:
        q = _tokens(question)

        def run(stream_obj: AnswerStream) -> Iterator[str]:
            picks: list[tuple[float, int, str]] = []
            for c in contexts:
                for s in split_sentences(c.text):
                    s = _strip_speaker(s)
                    if len(s) < 30 or _FILLER.search(s) or "?" in s:
                        continue
                    overlap = len(q & _tokens(s))
                    if overlap:
                        picks.append((overlap + min(2, len(re.findall(r"\d", s)) / 4), c.ref, s))
            picks.sort(key=lambda p: -p[0])
            seen, lines = set(), []
            for _score, ref, s in picks:
                if s in seen:
                    continue
                seen.add(s)
                lines.append(f"- {s} [{ref}]")
                if len(lines) >= 5:
                    break
            if not lines:
                yield "The retrieved sources do not contain a direct answer to this question."
                return
            out = "Relevant passages from the sources (offline extractive mode):\n" + "\n".join(lines)
            if market_note:
                out += f"\n\nLive market data: {market_note}"
            for i in range(0, len(out), 24):
                yield out[i : i + 24]

        return AnswerStream(run)
