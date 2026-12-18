"""Structure-aware parsing and chunking of earnings-call transcripts.

Why not fixed-size windows? A transcript is a conversation. A good retrieval unit is (a) a stretch of one executive's prepared remarks or
(b) one analyst question together with the answers it received. This module:

1. finds the speakers (cover-page roster, "next question is from the line of X from Y" moderator cues) so only real speaker labels split turns;
2. drops moderator boilerplate from the index (it is still in the stored document text);
3. labels turns "Prepared Remarks" or "Q&A" and groups Q&A into question -> answer exchanges (a follow-up question starts a new exchange);
4. packs sentences into ~1,500 character chunks (about 350 tokens) with a one-sentence overlap, never splitting inside a sentence and
   repeating the speaker label when a long answer continues in the next chunk;
5. attaches a context line (company, call, section, who asked what) used for BM25 and embeddings but not shown in the chunk text;
6. records speakers, roles, analyst/firm and page range for each chunk.
"""
from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field

from app.ingest.normalize import split_sentences

MAX_CHARS = 1500
MIN_CHARS = 500
OVERLAP_SENTENCES = 1
OVERLAP_MAX_CHARS = 300
TINY_TURN = 150
GIST_CHARS = 240

_MARK = re.compile("\ue000(\\d+)\ue001")
_TITLE_SPLIT = re.compile(r"(?=\b(?:MR|MS|MRS|DR)\.\s)")
_SPEAKER = re.compile(
    r"^(?P<label>(?:(?:Mr|Ms|Mrs|Dr|Prof)\.?\s+)?[A-Z][\w.'-]*(?:\s+[A-Z][\w.'-]*){0,3})"
    r"(?:\s*\([^)]{2,40}\))?(?:,\s*(?P<desc>[^:\n]{2,70}))?:(?:\s+(?P<rest>.*))?$"
)
_ANALYST_INTRO = re.compile(r"(?:line of|comes from|is from)\s+(?P<name>[A-Z][^.,]+?)\s+(?:from|of|with|at)\s+(?P<firm>[^.]+?)\s*\.")
_QA_START = re.compile(r"question[- ]and[- ]answer|q\s*&\s*a session|begin the q|first question", re.I)
_MODERATORS = {"moderator", "operator", "host", "conference operator"}
_NOT_SPEAKERS = {"note", "notes", "source", "page", "table", "figure", "disclaimer", "management", "participants", "speakers", "agenda", "total",
                 "revenue", "income", "guidance", "q1", "q2", "q3", "q4"}
_SMALL_WORDS = {"and", "of", "the", "for", "to", "in"}


@dataclass
class Turn:
    speaker: str
    role: str  # management | analyst | moderator
    text: str = ""
    firm: str | None = None
    title: str | None = None
    spans: list[tuple[int, int]] = field(default_factory=list)  # (char offset in text, page)
    section: str = "Prepared Remarks"

    def page_at(self, offset: int) -> int:
        i = bisect.bisect_right([s[0] for s in self.spans], offset) - 1
        return self.spans[max(i, 0)][1]


@dataclass
class Item:
    speaker: str
    role: str
    sentence: str
    page: int


@dataclass
class TChunk:
    section: str
    text: str
    attrs: dict


@dataclass
class Header:
    company: str | None = None
    event: str | None = None
    period: str | None = None
    has_roster: bool = False  # the cover page lists the management team


def _title_case(s: str) -> str:
    out = []
    for i, w in enumerate(s.lower().split()):
        out.append(w if (w in _SMALL_WORDS and i) else w.capitalize())
    return " ".join(out)


def _name_key(name: str) -> str:
    return re.sub(r"[^a-z ]", "", re.sub(r"^(mr|ms|mrs|dr|prof)\.?\s+", "", name.lower().strip())).strip()


def _lines(text: str) -> list[tuple[str, int]]:
    page, out = 1, []
    for raw in text.split("\n"):
        m = _MARK.search(raw)
        if m:
            page = int(m.group(1))
            raw = _MARK.sub("", raw)
        raw = raw.strip()
        if raw:
            out.append((raw, page))
    return out


def parse_header(lines: list[str]) -> Header:
    """Company / event / period from the cover page, e.g. '"HDFC Bank Limited' / 'Q1 FY27 Earnings Conference Call"'."""
    head = [ln.strip(' "\u201c\u201d') for ln in lines[:8]]
    event_i = next((i for i, ln in enumerate(head) if re.search(r"earnings|conference call|results|investor call", ln, re.I)), None)
    h = Header()
    if event_i is None:
        return h
    h.event = head[event_i]
    pm = re.search(r"\b(Q[1-4]\s*FY\s?\d{2,4}|Q[1-4]\s*(?:CY)?\s?\d{4}|H[12]\s*FY\s?\d{2,4}|FY\s?\d{2,4})\b", h.event, re.I)
    h.period = pm.group(1).upper().replace("  ", " ") if pm else None
    if event_i > 0 and len(head[event_i - 1]) < 80:
        h.company = head[event_i - 1]
    else:  # "Acme Corp Q4 2026 Earnings Call Transcript" on one line
        before = re.split(r"\b(?:Q[1-4]|H[12]|FY)\b", h.event, maxsplit=1)[0].strip(" ,-()")
        if before and len(before) < 80:
            h.company = re.sub(r"\s*\(.*?\)\s*$", "", before) or None
    return h


def _management_roster(cover: list[str]) -> dict[str, tuple[str, str | None]]:
    """name key -> (display name, title) from a cover block such as 'MANAGEMENT: MR. A B - MANAGING DIRECTOR - COMPANY'."""
    block = " ".join(cover)
    m = re.search(r"\b(?:MANAGEMENT|PARTICIPANTS|SPEAKERS|CORPORATE PARTICIPANTS|COMPANY PARTICIPANTS)\b\s*:?", block)
    if not m:
        return {}
    roster: dict[str, tuple[str, str | None]] = {}
    for part in _TITLE_SPLIT.split(block[m.end():]):
        pm = re.match(r"\s*(?:MR|MS|MRS|DR)\.\s+(?P<name>[A-Z][A-Z.' ]+?)\s+[-]\s+(?P<role>.+)", part.strip())
        if not pm:
            continue
        role = re.sub(r"\s+[-]\s+[A-Z][A-Z &.,]*(?:LIMITED|LTD|INC|CORP|CORPORATION|PLC|BANK|GROUP)\.?\s*$", "", pm.group("role").strip())
        name = _title_case(pm.group("name"))
        roster[_name_key(name)] = (name, _title_case(role))
    return roster


def _matches(label: str, key: str) -> bool:
    a, b = _name_key(label).split(), key.split()
    if not a or not b:
        return False
    return a == b or (a[-1] == b[-1] and a[0][:3] == b[0][:3])


def parse_turns(marked_text: str) -> tuple[Header, list[str], list[Turn]]:
    """Returns (header, cover lines, turns). Moderator turns are included (role='moderator')."""
    lines = _lines(marked_text)
    candidates: list[tuple[int, str]] = []  # (line index, label)
    freq: dict[str, int] = {}
    for i, (ln, _) in enumerate(lines):
        m = _SPEAKER.match(ln)
        if m:
            label = m.group("label").strip()
            if label.lower() not in _NOT_SPEAKERS and not label.isupper():
                candidates.append((i, label))
                freq[label] = freq.get(label, 0) + 1

    first_mod = next((i for i, lab in candidates if lab.lower() in _MODERATORS), None)
    first_turn_line = first_mod if first_mod is not None else (candidates[0][0] if candidates else len(lines))
    cover = [ln for ln, _ in lines[:first_turn_line]]
    roster = _management_roster(cover)
    header = parse_header(cover)
    header.has_roster = bool(roster)

    # analysts: moderator cues name the analyst and the firm
    analysts: dict[str, str | None] = {}
    all_text = " ".join(ln for ln, _ in lines)
    for m in _ANALYST_INTRO.finditer(all_text):
        analysts[_name_key(m.group("name"))] = m.group("firm").strip()

    def classify(label: str) -> tuple[str, str | None, str | None]:
        if label.lower() in _MODERATORS:
            return "moderator", None, None
        for key, (name, title) in roster.items():
            if _matches(label, key):
                return "management", None, title
        for key, firm in analysts.items():
            if _matches(label, key):
                return "analyst", firm, None
        return "unknown", None, None

    accepted: dict[int, str] = {}
    for i, label in candidates:
        role, _, _ = classify(label)
        if role != "unknown" or freq.get(label, 0) >= 2:
            accepted[i] = label

    turns: list[Turn] = []
    cur: Turn | None = None
    qa_started = False
    for i, (ln, page) in enumerate(lines):
        if i < first_turn_line:
            continue
        if i in accepted:
            label = accepted[i]
            role, firm, title = classify(label)
            m = _SPEAKER.match(ln)
            rest = (m.group("rest") or "").strip() if m else ""
            desc = (m.group("desc") or "").strip() if m else ""  # "Jane Doe, Chief Executive Officer:" / "Sam Lee, Fjord Capital:"
            if role == "unknown":
                role = "analyst" if qa_started else "management"
            if desc:
                if role == "analyst":
                    firm = firm or desc
                elif role in ("management", "unknown"):
                    title = title or desc
            cur = Turn(speaker=label, role=role, firm=firm, title=title)
            turns.append(cur)
            if role == "moderator" and _QA_START.search(rest):
                qa_started = True
            if role == "analyst":
                qa_started = True
            body, body_page = rest, page
        elif cur is not None:
            body, body_page = ln, page
        else:
            continue
        if body:
            joiner = "" if cur.text.endswith("-") else (" " if cur.text else "")
            cur.spans.append((len(cur.text) + len(joiner), body_page))
            cur.text += joiner + body
            if cur.role == "moderator" and _QA_START.search(cur.text):
                qa_started = True

    # sections
    qa_idx = next((i for i, t in enumerate(turns) if (t.role == "moderator" and _QA_START.search(t.text)) or t.role == "analyst"), None)
    for i, t in enumerate(turns):
        t.section = "Q&A" if qa_idx is not None and i >= qa_idx else "Prepared Remarks"
    # attach analyst firms found by cue onto turns that matched by role fallback
    for t in turns:
        if t.role == "analyst" and not t.firm:
            for key, firm in analysts.items():
                if _matches(t.speaker, key):
                    t.firm = firm
    return header, cover, turns


# ----------------------------------------------------------------------------------------------------------------------
# chunking


def _sentences_of(turn: Turn) -> list[Item]:
    items, cursor = [], 0
    for sent in split_sentences(turn.text):
        pos = turn.text.find(sent[:40], cursor)
        pos = cursor if pos < 0 else pos
        cursor = pos + max(len(sent), 1)
        for piece in _hard_split(sent):
            items.append(Item(turn.speaker, turn.role, piece, turn.page_at(pos)))
    return items


def _hard_split(sentence: str, limit: int = MAX_CHARS - 200) -> list[str]:
    if len(sentence) <= limit:
        return [sentence]
    parts, buf = [], ""
    for word in sentence.split(" "):
        if buf and len(buf) + len(word) + 1 > limit:
            parts.append(buf)
            buf = word
        else:
            buf = f"{buf} {word}".strip()
    if buf:
        parts.append(buf)
    return parts


def _render(items: list[Item]) -> str:
    out, prev = [], None
    for it in items:
        if it.speaker != prev:
            out.append(f"{it.speaker}: {it.sentence}")
        else:
            out[-1] += f" {it.sentence}"
        prev = it.speaker
    return "\n".join(out)


def _pack(items: list[Item]) -> list[list[Item]]:
    """Greedy sentence packing into windows <= MAX_CHARS with a one-sentence overlap. Never splits a sentence."""
    windows: list[list[Item]] = []
    cur: list[Item] = []
    size, new_in_cur = 0, 0
    for it in items:
        add = len(it.sentence) + 1 + (len(it.speaker) + 2 if not cur or cur[-1].speaker != it.speaker else 0)
        if cur and new_in_cur and size + add > MAX_CHARS and size >= MIN_CHARS:
            windows.append(cur)
            carry = cur[-OVERLAP_SENTENCES:] if OVERLAP_SENTENCES and len(cur[-1].sentence) <= OVERLAP_MAX_CHARS else []
            cur, new_in_cur = list(carry), 0
            size = sum(len(c.sentence) + 1 for c in cur) + (len(cur[0].speaker) + 2 if cur else 0)
        cur.append(it)
        new_in_cur += 1
        size += add
    if cur and new_in_cur:
        # a short tail is merged back instead of becoming a stub chunk
        if windows and size < MIN_CHARS // 2 and sum(len(i.sentence) for i in windows[-1]) + size <= MAX_CHARS * 1.25:
            windows[-1].extend(cur[len(cur) - new_in_cur :])
        else:
            windows.append(cur)
    return windows


def _gist(text: str) -> str:
    sents = split_sentences(text)
    out = ""
    for s in sents:
        if len(out) + len(s) > GIST_CHARS and out:
            break
        out = f"{out} {s}".strip()
    return out[:GIST_CHARS].rstrip()


def _chunk_from(items: list[Item], section: str, context: str, analyst: Turn | None) -> TChunk:
    pages = [i.page for i in items]
    speakers = list(dict.fromkeys(i.speaker for i in items))
    attrs = {
        "speaker": next((i.speaker for i in items if i.role != "analyst"), items[0].speaker),
        "speakers": speakers,
        "roles": list(dict.fromkeys(i.role for i in items)),
        "page_start": min(pages), "page_end": max(pages),
        "context": context,
        "kind": "qa_exchange" if section == "Q&A" else "remarks",
    }
    if analyst is not None:
        attrs["analyst"] = analyst.speaker
        if analyst.firm:
            attrs["firm"] = analyst.firm
    return TChunk(section=section, text=_render(items), attrs=attrs)


def chunk_transcript(marked_text: str, *, company: str | None = None, event: str | None = None) -> list[TChunk] | None:
    """Returns None when the text does not look like a speaker-labelled transcript (caller falls back to generic chunking)."""
    header, cover, turns = parse_turns(marked_text)
    spoken = [t for t in turns if t.role != "moderator" and t.text.strip()]
    if len(spoken) < 3 or len({t.speaker for t in spoken}) < 2:
        return None
    label = " | ".join(x for x in [company or header.company, event or header.event] if x)
    chunks: list[TChunk] = []

    cover_text = "\n".join(cover).strip()
    if header.has_roster and cover_text and len(cover_text) <= MAX_CHARS:
        chunks.append(TChunk("Participants", cover_text, {"kind": "cover", "page_start": 1, "page_end": 1, "context": f"{label} | Participants"}))

    # prepared remarks: one unit per executive turn; tiny turns merge into the previous unit
    units: list[tuple[str, list[Item], Turn | None, str]] = []
    pairs: list[dict] = []
    cur_pair: dict | None = None
    prev_role = None
    for t in turns:
        if t.role == "moderator" or not t.text.strip():
            prev_role = "moderator" if t.role == "moderator" else prev_role
            continue
        items = _sentences_of(t)
        if t.section == "Prepared Remarks":
            if units and units[-1][0] == "Prepared Remarks" and len(t.text) < TINY_TURN:
                units[-1][1].extend(items)
            else:
                title = f" ({t.title})" if t.title else ""
                units.append(("Prepared Remarks", items, None, f"{label} | Prepared Remarks | {t.speaker}{title}"))
            continue
        # Q&A: a new exchange starts for a new analyst, or when the same analyst asks a follow-up question after being answered
        if t.role == "analyst":
            same_analyst = cur_pair is not None and cur_pair["analyst"] is not None and t.speaker == cur_pair["analyst"].speaker
            follow_up = same_analyst and cur_pair["answered"] and prev_role != "analyst" and "?" in t.text
            if cur_pair is None or not same_analyst or follow_up:
                cur_pair = {"analyst": t, "items": [], "answered": False}
                pairs.append(cur_pair)
            cur_pair["items"].extend(items)
        else:
            if cur_pair is None:
                cur_pair = {"analyst": None, "items": [], "answered": False}
                pairs.append(cur_pair)
            cur_pair["items"].extend(items)
            if len(t.text) >= TINY_TURN:  # "Yes, go ahead" is not an answer
                cur_pair["answered"] = True
        prev_role = t.role

    for section, items, analyst, context in units:
        for win in _pack(items):
            chunks.append(_chunk_from(win, section, context, analyst))
    for p in pairs:
        a: Turn | None = p["analyst"]
        ctx = f"{label} | Q&A"
        if a is not None:
            who = f"{a.speaker} ({a.firm})" if a.firm else a.speaker
            ctx += f" | Question from {who}: {_gist(a.text)}"
        for win in _pack(p["items"]):
            chunks.append(_chunk_from(win, "Q&A", ctx, a))
    return _merge_stubs(chunks)


def _merge_stubs(chunks: list[TChunk], min_chars: int = 200) -> list[TChunk]:
    """Fold very short chunks ('Thank you, Sashi. Let's open the line...') into the previous chunk of the same section."""
    out: list[TChunk] = []
    for c in chunks:
        prev = out[-1] if out else None
        if (prev is not None and len(c.text) < min_chars and c.section == prev.section and c.attrs.get("kind") == prev.attrs.get("kind")
                and len(prev.text) + len(c.text) + 1 <= MAX_CHARS * 1.25):
            prev.text = f"{prev.text}\n{c.text}"
            for k in ("speakers", "roles"):
                prev.attrs[k] = list(dict.fromkeys([*prev.attrs.get(k, []), *c.attrs.get(k, [])]))
            prev.attrs["page_end"] = max(prev.attrs.get("page_end", 0), c.attrs.get("page_end", 0))
        else:
            out.append(c)
    return out
