"""Claude provider (Anthropic SDK).

- Structured outputs (`output_config.format`) for summaries, metrics and sentiment, so responses are schema-valid JSON.
- The document is sent as a cached prefix, so the summary and metric calls over the same document share one cache write.
- Sampling parameters and forced tool choice are not used (not accepted by current models).
"""
from __future__ import annotations

import json
import logging

import anthropic

from app.llm import prompts
from app.llm.base import (
    METRIC_CATALOG,
    AnswerStream,
    ChatContext,
    DocMeta,
    LLMProvider,
    MetricOut,
    ProviderError,
    ProviderRefusal,
    SummaryOut,
)

log = logging.getLogger("finainsight.claude")


def _meta_str(meta: DocMeta) -> str:
    parts = [
        f"title={meta.title!r}", f"type={meta.doc_type}", f"company={meta.company}",
        f"ticker={meta.ticker}", f"sector={meta.sector}", f"period={meta.period}", f"published={meta.published}",
    ]
    return ", ".join(parts)


class ClaudeProvider(LLMProvider):
    name = "claude"
    is_external = True

    def __init__(self, api_key: str | None, summary_model: str, chat_model: str, sentiment_model: str, base_url: str | None = None):
        self.client = anthropic.Anthropic(api_key=api_key or None, base_url=base_url or None, max_retries=3, timeout=120.0)
        self.summary_model = summary_model
        self.chat_model = chat_model
        self.sentiment_model = sentiment_model

    # ---- plumbing ---------------------------------------------------------
    def _json_call(self, *, model: str, doc_text: str | None, task: str, schema: dict, max_tokens: int, effort: str):
        content: list[dict] = []
        if doc_text is not None:
            content.append({"type": "text", "text": f"<document>\n{doc_text}\n</document>", "cache_control": {"type": "ephemeral"}})
        content.append({"type": "text", "text": task})
        try:
            resp = self.client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=prompts.SYSTEM_PROMPT,
                output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
                messages=[{"role": "user", "content": content}],
            )
        except anthropic.APIError as exc:
            raise ProviderError(f"Claude API error: {exc}") from exc
        if resp.stop_reason == "refusal":
            raise ProviderRefusal("Claude declined this request")
        if resp.stop_reason == "max_tokens":
            raise ProviderError("Claude response was cut off (max_tokens)")
        text = next((b.text for b in resp.content if b.type == "text"), "")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ProviderError("Claude returned invalid JSON") from exc
        return data, resp.usage

    # ---- tasks ------------------------------------------------------------
    def summarize(self, text: str, meta: DocMeta) -> SummaryOut:
        data, usage = self._json_call(
            model=self.summary_model, doc_text=text, task=prompts.SUMMARY_TASK.format(meta=_meta_str(meta)),
            schema=prompts.SCHEMA_SUMMARY, max_tokens=8000, effort="medium",
        )
        return self._to_summary(data, usage)

    def merge_summaries(self, parts: list[SummaryOut], meta: DocMeta) -> SummaryOut:
        body = "\n\n".join(
            f"PART {i + 1}\nHeadline: {p.headline}\nKey points:\n" + "\n".join(f"- {k}" for k in p.key_points)
            + "\nRisks:\n" + "\n".join(f"- {k}" for k in p.risks) + "\nGuidance:\n" + "\n".join(f"- {k}" for k in p.guidance)
            for i, p in enumerate(parts)
        )
        data, usage = self._json_call(
            model=self.summary_model, doc_text=body, task=prompts.MERGE_TASK.format(meta=_meta_str(meta)),
            schema=prompts.SCHEMA_SUMMARY, max_tokens=8000, effort="medium",
        )
        out = self._to_summary(data, usage)
        out.input_tokens += sum(p.input_tokens for p in parts)
        out.output_tokens += sum(p.output_tokens for p in parts)
        return out

    @staticmethod
    def _to_summary(data: dict, usage) -> SummaryOut:
        score = max(-1.0, min(1.0, float(data.get("sentiment_score", 0.0))))
        return SummaryOut(
            headline=str(data["headline"]).strip(),
            key_points=[str(x).strip() for x in data.get("key_points", []) if str(x).strip()],
            risks=[str(x).strip() for x in data.get("risks", []) if str(x).strip()],
            guidance=[str(x).strip() for x in data.get("guidance", []) if str(x).strip()],
            sentiment_label=data.get("sentiment_label", "neutral"),
            sentiment_score=score,
            input_tokens=usage.input_tokens + (getattr(usage, "cache_creation_input_tokens", 0) or 0)
            + (getattr(usage, "cache_read_input_tokens", 0) or 0),
            output_tokens=usage.output_tokens,
        )

    def extract_metrics(self, text: str, meta: DocMeta) -> list[MetricOut]:
        data, _ = self._json_call(
            model=self.summary_model, doc_text=text, task=prompts.METRICS_TASK.format(meta=_meta_str(meta)),
            schema=prompts.SCHEMA_METRICS, max_tokens=6000, effort="low",
        )
        seen: set[str] = set()
        out: list[MetricOut] = []
        for m in data.get("metrics", []):
            name = m.get("name")
            if name not in METRIC_CATALOG or name in seen:
                continue
            seen.add(name)
            out.append(
                MetricOut(
                    name=name, value=float(m["value"]), unit=METRIC_CATALOG[name][1],
                    period=(m.get("period") or None), source_span=(m.get("source_span") or "")[:400] or None,
                )
            )
        return out

    def classify_sentiment(self, texts: list[str]) -> list[tuple[str, float]]:
        if not texts:
            return []
        passages = "\n\n".join(f"[{i}] {t[:700]}" for i, t in enumerate(texts))
        data, _ = self._json_call(
            model=self.sentiment_model, doc_text=None, task=prompts.SENTIMENT_TASK.format(passages=passages),
            schema=prompts.SCHEMA_SENTIMENT, max_tokens=4000, effort="low",
        )
        result: dict[int, tuple[str, float]] = {
            int(r["index"]): (r["label"], max(-1.0, min(1.0, float(r["score"])))) for r in data.get("results", [])
        }
        return [result.get(i, ("neutral", 0.0)) for i in range(len(texts))]

    def answer(self, question, contexts: list[ChatContext], history, market_note) -> AnswerStream:
        sources = "\n\n".join(
            f"[{c.ref}] {c.title}" + (f" | {c.company}" if c.company else "") + (f" | {c.date}" if c.date else "")
            + (f" | {c.section}" if c.section else "") + f"\n{c.text}"
            for c in contexts
        )
        market = f"LIVE MARKET (real-time, supplied by the platform):\n{market_note}\n\n" if market_note else ""
        messages = [{"role": r, "content": t} for r, t in history[-8:]]
        messages.append({"role": "user", "content": prompts.CHAT_USER.format(sources=sources, market=market, question=question)})

        def run(stream_obj: AnswerStream):
            try:
                with self.client.messages.stream(
                    model=self.chat_model, max_tokens=4000, system=prompts.CHAT_SYSTEM,
                    output_config={"effort": "low"}, messages=messages,
                ) as stream:
                    yield from stream.text_stream
                    final = stream.get_final_message()
                stream_obj.usage = {"input_tokens": final.usage.input_tokens, "output_tokens": final.usage.output_tokens}
                if final.stop_reason == "refusal":
                    yield "\n\n_The model declined to answer this request._"
            except anthropic.APIError as exc:
                log.warning("Claude chat stream failed: %s", exc)
                raise ProviderError(str(exc)) from exc

        return AnswerStream(run)
