"""Retrieval-augmented chat with citations, streaming, and a clean decline when sources don't support an answer."""
from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator
from datetime import date

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.core.audit import audit
from app.core.policy import resolve_provider_for_many
from app.core.security import allowed_sectors
from app.db.models import ChatMessage, ChatSession, Document, User
from app.ingest.entities import extract_entities
from app.llm.base import PROMPT_VERSION, ChatContext, ProviderError
from app.llm.registry import offline_provider
from app.services import retrieval
from app.services.enrichment import market_note_for

log = logging.getLogger("finainsight.chat")

DECLINE = (
    "I couldn't find anything in the documents you have access to (with the current sector and date filters) that answers this. "
    "Try widening the filters, naming a company, or uploading the relevant document."
)


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _where(hit: retrieval.Hit) -> str | None:
    """'Q&A - Kunal Shah (Citigroup) asked; Srinivasan Vaidyanathan answered, p.6' for transcripts; the plain section otherwise."""
    a = hit.attrs or {}
    parts = [hit.section] if hit.section else []
    if a.get("analyst"):
        who = a["analyst"] + (f" ({a['firm']})" if a.get("firm") else "")
        parts.append(f"question from {who}")
    answering = [sp for sp in a.get("speakers", []) if sp != a.get("analyst")]
    if answering:
        parts.append(("answered by " if a.get("analyst") else "") + ", ".join(answering))
    if a.get("page_start"):
        ps, pe = a["page_start"], a.get("page_end") or a["page_start"]
        parts.append(f"p.{ps}" if ps == pe else f"pp.{ps}-{pe}")
    return " · ".join(parts) or None


def _citation(ctx: ChatContext, hit: retrieval.Hit) -> dict:
    snippet = re.sub(r"\s+", " ", hit.text).strip()
    return {
        "ref": ctx.ref, "doc_id": ctx.doc_id, "title": ctx.title, "company": ctx.company, "date": ctx.date,
        "section": ctx.section, "snippet": snippet[:280] + ("…" if len(snippet) > 280 else ""),
        "speaker": hit.speaker, "page": hit.page,
    }


def stream_answer(
    db: Session,
    user: User,
    session: ChatSession,
    question: str,
    *,
    sectors: list[str] | None,
    date_from: date | None,
    date_to: date | None,
    doc_ids: list[int] | None,
) -> Iterator[str]:
    settings = get_settings()
    # entitlement: filter requested sectors by what the user may see
    entitled = allowed_sectors(user)
    if entitled is not None:
        sectors = entitled if not sectors else [s for s in sectors if s in entitled]
        if sectors == []:
            sectors = ["__none__"]

    history = [(m.role, m.content) for m in session.messages[-8:]]
    user_msg = ChatMessage(session_id=session.id, role="user", content=question)
    db.add(user_msg)
    if session.title == "New conversation":
        session.title = question[:80]
    db.commit()
    yield sse("start", {"user_message_id": user_msg.id})

    hits = retrieval.relevant(
        retrieval.search(question, sectors=sectors, date_from=date_from, date_to=date_to, doc_ids=doc_ids, k=settings.chat_top_k)
    )
    if not hits:
        asst = ChatMessage(session_id=session.id, role="assistant", content=DECLINE, citations=[], provider="none", model=None,
                           prompt_version=PROMPT_VERSION)
        db.add(asst)
        db.commit()
        yield sse("citations", {"citations": []})
        yield sse("token", {"t": DECLINE})
        yield sse("done", {"message_id": asst.id, "provider": "none", "model": None, "used": [], "declined": True})
        return

    contexts = [
        ChatContext(ref=i + 1, doc_id=h.doc_id, title=h.title, company=h.company, date=h.published.isoformat() if h.published else None,
                    section=_where(h), text=h.text)
        for i, h in enumerate(hits)
    ]
    citations = [_citation(c, h) for c, h in zip(contexts, hits)]
    yield sse("citations", {"citations": citations})

    classes = [d.classification for d in db.scalars(select(Document).where(Document.id.in_({h.doc_id for h in hits}))).all()]
    decision = resolve_provider_for_many(classes)
    provider = decision.provider
    mentioned = [c["ticker"] for c in extract_entities(question).get("companies", [])]
    market_note = market_note_for(mentioned) if mentioned else None
    yield sse("provider", {"provider": provider.name, "model": provider.chat_model, "downgraded": decision.downgraded,
                           "reason": decision.reason, "market": bool(market_note)})

    parts: list[str] = []
    usage = {"input_tokens": 0, "output_tokens": 0}
    try:
        stream = provider.answer(question, contexts, history, market_note)
        for piece in stream:
            parts.append(piece)
            yield sse("token", {"t": piece})
        usage = stream.usage
    except ProviderError as exc:
        log.warning("chat provider %s failed: %s", provider.name, exc)
        if parts:
            yield sse("token", {"t": "\n\n_(The model connection was interrupted; the answer above may be incomplete.)_"})
        else:
            provider = offline_provider()
            yield sse("provider", {"provider": provider.name, "model": provider.chat_model, "downgraded": True,
                                   "reason": "external model unavailable", "market": bool(market_note)})
            stream = provider.answer(question, contexts, history, market_note)
            for piece in stream:
                parts.append(piece)
                yield sse("token", {"t": piece})

    answer = "".join(parts).strip()
    used = sorted({int(n) for n in re.findall(r"\[(\d{1,2})\]", answer) if 1 <= int(n) <= len(contexts)})
    asst = ChatMessage(session_id=session.id, role="assistant", content=answer, citations=citations, provider=provider.name,
                       model=provider.chat_model, prompt_version=PROMPT_VERSION)
    db.add(asst)
    db.commit()
    audit(db, user, "llm.chat", f"session:{session.id}", provider=provider.name, model=provider.chat_model,
          input_tokens=usage.get("input_tokens", 0), output_tokens=usage.get("output_tokens", 0),
          doc_ids=sorted({h.doc_id for h in hits}), downgraded=decision.downgraded)
    yield sse("done", {"message_id": asst.id, "provider": provider.name, "model": provider.chat_model, "used": used, "declined": False})
