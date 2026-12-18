"""OpenAI provider (OpenAI SDK).

- Structured outputs (`response_format` json_schema, strict mode) for summaries, metrics and sentiment, so responses are schema-valid JSON.
- Works against any OpenAI Chat Completions-compatible endpoint (api.openai.com, Azure OpenAI, or an internal gateway) via `base_url`.
"""
from __future__ import annotations

import json
import logging

import openai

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

log = logging.getLogger("finainsight.openai")


def _meta_str(meta: DocMeta) -> str:
    parts = [
        f"title={meta.title!r}", f"type={meta.doc_type}", f"company={meta.company}",
        f"ticker={meta.ticker}", f"sector={meta.sector}", f"period={meta.period}", f"published={meta.published}",
    ]
    return ", ".join(parts)


class OpenAIProvider(LLMProvider):
    name = "openai"
    is_external = True

    def __init__(self, api_key: str | None, summary_model: str, chat_model: str, sentiment_model: str, base_url: str | None = None):
        self.client = openai.OpenAI(api_key=api_key or None, base_url=base_url or None, max_retries=3, timeout=120.0)
        self.summary_model = summary_model
        self.chat_model = chat_model
        self.sentiment_model = sentiment_model

    # ---- plumbing ---------------------------------------------------------
    def _json_call(self, *, model: str, doc_text: str | None, task: str, schema: dict, schema_name: str, max_tokens: int):
        user_content = f"<document>\n{doc_text}\n</document>\n\n{task}" if doc_text is not None else task
        try:
            resp = self.client.chat.completions.create(
                model=model,
                max_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": prompts.SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
                response_format={"type": "json_schema", "json_schema": {"name": schema_name, "schema": schema, "strict": True}},
            )
        except openai.APIError as exc:
            raise ProviderError(f"OpenAI API error: {exc}") from exc
        choice = resp.choices[0]
        if getattr(choice.message, "refusal", None):
            raise ProviderRefusal("The model declined this request")
        if choice.finish_reason == "length":
            raise ProviderError("The model's response was cut off (max_tokens)")
        text = choice.message.content or ""
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ProviderError("The model returned invalid JSON") from exc
        return data, resp.usage

    # ---- tasks ------------------------------------------------------------
    def summarize(self, text: str, meta: DocMeta) -> SummaryOut:
        data, usage = self._json_call(
            model=self.summary_model, doc_text=text, task=prompts.SUMMARY_TASK.format(meta=_meta_str(meta)),
            schema=prompts.SCHEMA_SUMMARY, schema_name="summary", max_tokens=8000,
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
            schema=prompts.SCHEMA_SUMMARY, schema_name="summary", max_tokens=8000,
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
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )

    def extract_metrics(self, text: str, meta: DocMeta) -> list[MetricOut]:
        data, _ = self._json_call(
            model=self.summary_model, doc_text=text, task=prompts.METRICS_TASK.format(meta=_meta_str(meta)),
            schema=prompts.SCHEMA_METRICS, schema_name="metrics", max_tokens=6000,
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
            schema=prompts.SCHEMA_SENTIMENT, schema_name="sentiment", max_tokens=4000,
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
        messages = [{"role": "system", "content": prompts.CHAT_SYSTEM}]
        messages.extend({"role": r, "content": t} for r, t in history[-8:])
        messages.append({"role": "user", "content": prompts.CHAT_USER.format(sources=sources, market=market, question=question)})

        def run(stream_obj: AnswerStream):
            try:
                stream = self.client.chat.completions.create(
                    model=self.chat_model, max_tokens=4000, messages=messages,
                    stream=True, stream_options={"include_usage": True},
                )
                for chunk in stream:
                    if chunk.usage is not None:
                        stream_obj.usage = {"input_tokens": chunk.usage.prompt_tokens, "output_tokens": chunk.usage.completion_tokens}
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    if choice.delta and choice.delta.content:
                        yield choice.delta.content
                    if choice.finish_reason == "content_filter":
                        yield "\n\n_The model declined to answer this request._"
            except openai.APIError as exc:
                log.warning("OpenAI chat stream failed: %s", exc)
                raise ProviderError(str(exc)) from exc

        return AnswerStream(run)
