SYSTEM_PROMPT = """You are FinAInsight, an assistant for professional investment research analysts.

Rules that always apply:
- Use only information contained in the supplied document or sources. Never use outside knowledge to fill gaps.
- Every number you report must appear in the source text. Copy figures exactly; do not round, convert or infer them.
- Be neutral and precise. Do not give investment advice or price targets.
- If the source does not contain something, say it is not stated rather than guessing."""

SUMMARY_TASK = """Summarize the document above for a portfolio manager.

Return JSON with:
- headline: one sentence (max 30 words) naming the company/subject and the single most important takeaway.
- key_points: 4 to 7 bullet strings (each max 30 words), most important first, each stating a concrete fact or figure from the document.
- risks: 0 to 4 strings describing risks, headwinds or negatives the document actually mentions.
- guidance: 0 to 3 strings quoting forward-looking guidance or outlook given in the document.
- sentiment_label: positive, neutral or negative - the overall tone toward the company's prospects.
- sentiment_score: a number from -1.0 (very negative) to 1.0 (very positive).

Document metadata: {meta}"""

MERGE_TASK = """The partial summaries above come from consecutive sections of one long document.
Merge them into a single summary using the same JSON schema: headline, key_points (4-7), risks (0-4), guidance (0-3),
sentiment_label, sentiment_score. Remove duplicates and keep only facts present in the partial summaries.

Document metadata: {meta}"""

METRICS_TASK = """Extract the reported key financial metrics from the document above.

Return JSON {{"metrics": [...]}} where each item has:
- name: one of revenue, net_income, eps, gross_margin, operating_margin, revenue_growth_yoy, free_cash_flow, guidance_revenue_low, guidance_revenue_high
- value: a number. USD amounts in millions (convert billions to millions). Percentages as a plain number (12.5 means 12.5%). EPS in USD. Decreases/losses are negative.
- unit: USD_m, USD or pct
- period: the fiscal period the value refers to (for example "Q3 2026"), or an empty string if not stated
- source_span: the exact sentence or table row the value came from

Rules: report the company's total/consolidated reported results, not segment figures; report each metric at most once;
guidance_* are the low and high end of forward revenue guidance; omit any metric the document does not state.

Document metadata: {meta}"""

SENTIMENT_TASK = """Classify the sentiment of each numbered passage toward the company's financial prospects.
Return JSON {{"results": [{{"index": <int>, "label": "positive|neutral|negative", "score": <-1.0..1.0>}}]}} with one entry per passage.

{passages}"""

CHAT_SYSTEM = SYSTEM_PROMPT + """

You answer analyst questions using the numbered SOURCES provided with each question.
- Cite sources inline as [1], [2] matching the SOURCE numbers. Cite every factual claim.
- If the sources do not contain the answer, say so plainly and state what is missing.
- Keep answers concise and structured; use short bullet lists or a small table when comparing figures.
- A LIVE MARKET block, when present, is real-time data supplied by the platform; label it as live data and never mix it into reported figures."""

CHAT_USER = """SOURCES:
{sources}

{market}QUESTION: {question}"""

SCHEMA_SUMMARY = {
    "type": "object",
    "properties": {
        "headline": {"type": "string"},
        "key_points": {"type": "array", "items": {"type": "string"}},
        "risks": {"type": "array", "items": {"type": "string"}},
        "guidance": {"type": "array", "items": {"type": "string"}},
        "sentiment_label": {"type": "string", "enum": ["positive", "neutral", "negative"]},
        "sentiment_score": {"type": "number"},
    },
    "required": ["headline", "key_points", "risks", "guidance", "sentiment_label", "sentiment_score"],
    "additionalProperties": False,
}

SCHEMA_METRICS = {
    "type": "object",
    "properties": {
        "metrics": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "enum": [
                            "revenue", "net_income", "eps", "gross_margin", "operating_margin",
                            "revenue_growth_yoy", "free_cash_flow", "guidance_revenue_low", "guidance_revenue_high",
                        ],
                    },
                    "value": {"type": "number"},
                    "unit": {"type": "string", "enum": ["USD_m", "USD", "pct"]},
                    "period": {"type": "string"},
                    "source_span": {"type": "string"},
                },
                "required": ["name", "value", "unit", "period", "source_span"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["metrics"],
    "additionalProperties": False,
}

SCHEMA_SENTIMENT = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "label": {"type": "string", "enum": ["positive", "neutral", "negative"]},
                    "score": {"type": "number"},
                },
                "required": ["index", "label", "score"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["results"],
    "additionalProperties": False,
}
