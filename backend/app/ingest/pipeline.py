"""Ingestion: parse -> normalize -> entities -> type/sector/date inference -> chunk -> sentiment -> persist."""
import re
from dataclasses import dataclass
from datetime import date, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import CLASSIFICATIONS, DOC_TYPES, Chunk, Document, SentimentScore
from app.ingest import sentiment as lex
from app.ingest.chunking import chunk_document
from app.ingest.entities import extract_entities, infer_primary_company, infer_sector
from app.ingest.normalize import content_hash, normalize_text, strip_page_markers
from app.ingest.parsers import parse_upload

_ISO = re.compile(r"\b(20\d{2})-(\d{2})-(\d{2})\b")
_LONG = re.compile(
    r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?"
    r"|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+(\d{1,2}),?\s+(20\d{2})\b"
)
_MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


@dataclass
class IngestResult:
    document: Document
    duplicate: bool = False


def detect_date(text: str) -> date | None:
    head = text[:3000]
    m = _ISO.search(head)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            pass
    m = _LONG.search(head)
    if m:
        try:
            return date(int(m.group(3)), _MONTHS[m.group(1)[:3].lower()], int(m.group(2)))
        except (ValueError, KeyError):
            pass
    return None


def detect_doc_type(filename: str, text: str) -> str:
    low = text.lower()
    name = filename.lower()
    speaker_lines = len(re.findall(r"^[A-Z][\w.'-]+(?:\s[A-Z][\w.'-]+){1,3}(?:,[^:\n]{2,70})?:\s", text, re.M))
    pipe_lines = sum(1 for ln in text.split("\n") if ln.count("|") >= 1)
    head = low[:800]
    if ("earnings" in head and "call" in head) or "transcript" in name or (speaker_lines >= 4 and ("operator" in low or "moderator" in low)):
        return "transcript"
    if pipe_lines >= 8 and re.search(r"income statement|balance sheet|cash flow|statement of", low):
        return "statement"
    if "research note" in low[:500] or "internal" in low[:300] or "note" in name:
        return "note"
    if "news" in name or re.search(r"\b(reuters|newswire|press release|reported on)\b", low[:800]):
        return "news"
    return "other"


def ingest_text(
    db: Session,
    *,
    text: str,
    title: str | None,
    filename: str | None,
    user_id: int | None,
    doc_type: str | None = None,
    sector: str | None = None,
    company: str | None = None,
    ticker: str | None = None,
    published_date: date | None = None,
    classification: str = "confidential",
    skip_duplicates: bool = True,
) -> IngestResult:
    if classification not in CLASSIFICATIONS:
        raise ValueError(f"classification must be one of {CLASSIFICATIONS}")
    if doc_type and doc_type not in DOC_TYPES:
        raise ValueError(f"doc_type must be one of {DOC_TYPES}")

    marked = normalize_text(text)  # may contain PDF page markers (used for chunk page numbers only)
    clean = normalize_text(strip_page_markers(marked))
    if len(clean) < 40:
        raise ValueError("Document contains too little text to analyse")
    digest = content_hash(clean)
    if skip_duplicates:
        existing = db.scalars(select(Document).where(Document.content_hash == digest)).first()
        if existing:
            return IngestResult(existing, duplicate=True)

    ents = extract_entities(clean)
    primary = infer_primary_company(ents, title or "")
    if ticker:
        ticker = ticker.strip().upper() or None
    dtype = doc_type or detect_doc_type(filename or "", clean)

    header = None
    if dtype == "transcript":  # real-world transcripts carry company and call name on the cover page
        from app.ingest.transcript import parse_header

        header = parse_header([ln for ln in clean.split("\n") if ln.strip()][:8])
    if not title and header and header.company and header.event:
        title = f"{header.company} {header.event}"
    inferred_title = title or (clean.split("\n", 1)[0][:200] if clean else "Untitled")
    doc = Document(
        title=inferred_title[:300],
        doc_type=dtype,
        source_filename=filename,
        sector=sector or infer_sector(clean, primary),
        company=company or (primary["name"] if primary else None) or (header.company if header else None),
        ticker=ticker or (primary["ticker"] if primary else None),
        published_date=published_date or detect_date(clean) or date.today(),
        classification=classification,
        content_hash=digest,
        text=clean,
        entities=ents,
        uploaded_by=user_id,
        summary_status="none",
    )
    label, score = lex.tag(clean)
    doc.sentiment_label, doc.sentiment_score = label, score
    db.add(doc)
    db.flush()

    for cd in chunk_document(marked, dtype, company=doc.company):
        ch = Chunk(document_id=doc.id, idx=cd.idx, section=cd.section, text=cd.text, attrs=cd.attrs,
                   sentiment_score=lex.score_document(cd.text))
        db.add(ch)
        db.flush()
        db.add(
            SentimentScore(
                document_id=doc.id, chunk_id=ch.id, scope="chunk",
                label=lex.label_for(ch.sentiment_score or 0.0), score=ch.sentiment_score or 0.0, method="lexicon",
            )
        )
    db.add(SentimentScore(document_id=doc.id, scope="document", label=label, score=score, method="lexicon"))
    db.commit()
    db.refresh(doc)

    from app.services import retrieval

    retrieval.invalidate()
    return IngestResult(doc)


def ingest_upload(db: Session, *, filename: str, data: bytes, user_id: int | None, **kwargs) -> IngestResult:
    parsed = parse_upload(filename, data)
    return ingest_text(db, text=parsed.text, title=kwargs.pop("title", None) or parsed.title, filename=filename, user_id=user_id, **kwargs)


def parse_iso_date(value: str | None) -> date | None:
    if not value:
        return None
    return datetime.strptime(value, "%Y-%m-%d").date()
