"""Structure-aware chunking: speaker turns (transcripts), table blocks (statements), paragraphs (news/notes)."""
import re
from dataclasses import dataclass

from app.ingest.normalize import split_sentences, strip_page_markers

MAX_CHARS = 1400
_SPEAKER = re.compile(r"^(?:Dr\.\s)?[A-Z][\w.'-]+(?:\s[A-Z][\w.'-]+){0,3}(?:,\s*[^:\n]{2,70})?:\s")
_QA_MARK = re.compile(r"^(?:question[- ]and[- ]answer|q\s*&\s*a|questions?\s+and\s+answers?)\b", re.I)
_HEADING = re.compile(r"^(?:[A-Z][A-Z0-9 &,/-]{3,60}|[A-Z][^.!?]{2,60})$")


@dataclass
class ChunkData:
    idx: int
    section: str | None
    text: str
    attrs: dict | None = None  # structure metadata (speaker, page range, context line) used by hybrid search


def _split_long(text: str, limit: int = MAX_CHARS) -> list[str]:
    if len(text) <= limit:
        return [text]
    parts, buf = [], ""
    for s in split_sentences(text):
        if buf and len(buf) + len(s) + 1 > limit:
            parts.append(buf)
            buf = s
        else:
            buf = f"{buf} {s}".strip()
    if buf:
        parts.append(buf)
    return parts or [text[:limit]]


def _pack(units: list[tuple[str | None, str]], limit: int = MAX_CHARS) -> list[tuple[str | None, str]]:
    """Greedily merge consecutive units of the same section up to `limit` characters."""
    out: list[tuple[str | None, str]] = []
    for section, text in units:
        for piece in _split_long(text, limit):
            if out and out[-1][0] == section and len(out[-1][1]) + len(piece) + 2 <= limit:
                out[-1] = (section, f"{out[-1][1]}\n\n{piece}")
            else:
                out.append((section, piece))
    return out


def _chunk_transcript(text: str) -> list[tuple[str | None, str]]:
    section = "Prepared Remarks"
    units: list[tuple[str | None, str]] = []
    turn: list[str] = []

    def flush():
        if turn:
            units.append((section, "\n".join(turn).strip()))
            turn.clear()

    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        if _QA_MARK.match(stripped) and len(stripped) < 60:
            flush()
            section = "Q&A"
            continue
        if _SPEAKER.match(stripped):
            flush()
        turn.append(stripped)
    flush()
    return _pack(units)


def _chunk_statement(text: str) -> list[tuple[str | None, str]]:
    units = []
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block:
            continue
        first = block.split("\n", 1)[0].strip()
        title = first if len(first) < 80 and "|" not in first else None
        units.append((title, block))
    return _pack(units, limit=2400)


def _chunk_prose(text: str) -> list[tuple[str | None, str]]:
    section: str | None = None
    units = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if "\n" not in para and len(para) < 70 and _HEADING.match(para) and not para.endswith((".", ",", ";")):
            section = para
            continue
        units.append((section, para))
    return _pack(units)


def chunk_document(text: str, doc_type: str, *, company: str | None = None) -> list[ChunkData]:
    """`text` may carry PDF page markers (see normalize.page_marker); they are used for page numbers and never stored."""
    if doc_type == "transcript":
        from app.ingest.transcript import chunk_transcript

        structured = chunk_transcript(text, company=company)
        if structured:
            return [ChunkData(idx=i, section=c.section, text=c.text, attrs=c.attrs) for i, c in enumerate(structured)]
    text = strip_page_markers(text)
    if doc_type == "transcript":
        units = _chunk_transcript(text)
    elif doc_type == "statement":
        units = _chunk_statement(text)
    else:
        units = _chunk_prose(text)
    if not units:
        units = [(None, p) for p in _split_long(text)]
    return [ChunkData(idx=i, section=s, text=t) for i, (s, t) in enumerate(units)]
