"""Lexicon-based financial sentiment (offline, deterministic).

A small domain lexicon in the spirit of Loughran-McDonald, with negation and
intensifier handling. Used for ingestion-time tagging and as the offline fallback;
the OpenAI provider can refine tags with an LLM.
"""
import re

from app.ingest.normalize import split_sentences

POSITIVE = set("""
beat beats beating exceeded exceeds exceeding outperform outperformed outperforming strong stronger strength
growth grew growing accelerated acceleration accelerating record robust solid improved improving improvement
expanded expansion expanding surged surge surging rose rising gain gains gained upgrade upgraded upside
momentum resilient healthy profitable profitability efficient efficiency optimistic confident confidence
raised raise raising favorable tailwind tailwinds boost boosted milestone breakthrough win wins winning
accretive recovery recovered rebound rebounded leadership leading successful success exceptional impressive
bullish opportunity opportunities demand expanding expands positive
""".split())

NEGATIVE = set("""
miss missed misses missing weak weaker weakness decline declined declining declines fell fall falling
drop dropped dropping slowdown slowing slowed decelerated deceleration headwind headwinds pressure pressured
pressures risk risks risky uncertain uncertainty volatile volatility loss losses lost impairment impaired
writedown restructuring layoffs downgrade downgraded downside lowered lower cut cuts cutting disappointing
disappointed disappointment shortfall deteriorated deterioration deteriorating weaker concern concerns concerning
litigation lawsuit investigation recall delays delayed disruption disrupted challenging challenges challenge
bearish negative warning warned default bankruptcy inflationary softness soft contraction contracted contracting
""".split())

NEGATIONS = {"not", "no", "never", "without", "neither", "nor", "hardly", "barely", "n't"}
INTENSIFIERS = {"significantly", "sharply", "substantially", "materially", "strongly", "very", "dramatically"}
_TOKEN = re.compile(r"[A-Za-z']+")

POS_T, NEG_T = 0.45, -0.45  # calibrated for the document-level scale (clipped to [-1, 1])


def label_for(score: float) -> str:
    return "positive" if score > POS_T else "negative" if score < NEG_T else "neutral"


def _counts(text: str) -> tuple[float, float]:
    toks = [t.lower() for t in _TOKEN.findall(text)]
    pos = neg = 0.0
    for i, tok in enumerate(toks):
        base = tok
        if base in POSITIVE or base in NEGATIVE:
            weight = 1.0
            window = toks[max(0, i - 3) : i]
            if any(w in INTENSIFIERS for w in window):
                weight = 1.5
            negated = any(w in NEGATIONS or w.endswith("n't") for w in window)
            is_pos = base in POSITIVE
            if negated:
                is_pos = not is_pos
                weight *= 0.8
            if is_pos:
                pos += weight
            else:
                neg += weight
    return pos, neg


def score_text(text: str) -> float:
    pos, neg = _counts(text)
    total = pos + neg
    if total == 0:
        return 0.0
    # Smoothed polarity in [-1, 1]; small hit counts are shrunk toward neutral.
    return round((pos - neg) / (total + 2.0), 4)


def score_sentences(text: str) -> list[tuple[str, float]]:
    return [(s, score_text(s)) for s in split_sentences(text)]


def score_document(text: str) -> float:
    pos, neg = _counts(text)
    total = pos + neg
    if total == 0:
        return 0.0
    return round((pos - neg) / (total + 8.0) * 2.2, 4)  # document-level: shrink less than sentences


def tag(text: str) -> tuple[str, float]:
    s = max(-1.0, min(1.0, score_document(text)))
    return label_for(s), s
