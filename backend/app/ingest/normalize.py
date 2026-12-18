import hashlib
import re
import unicodedata

_REPLACEMENTS = {
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": " - ", "\u2212": "-", "\u00a0": " ",
    "\u200b": "", "\u200c": "", "\u200d": "", "\ufeff": "", "\u2022": "-",
}
_PAGE_LINE = re.compile(r"^\s*(page\s+\d+(\s+of\s+\d+)?|\d+\s*/\s*\d+)\s*$", re.I)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9$])")
_ABBREV = re.compile(r"\b(?:U\.S|Inc|Corp|Ltd|Co|vs|approx|No|Mr|Ms|Dr|Mrs|St|e\.g|i\.e)\.$")


def normalize_text(raw: str) -> str:
    """Unicode-normalize, unify punctuation, strip page furniture, collapse whitespace."""
    text = unicodedata.normalize("NFKC", raw)
    for src, dst in _REPLACEMENTS.items():
        text = text.replace(src, dst)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = []
    for line in text.split("\n"):
        if _PAGE_LINE.match(line):
            continue
        lines.append(re.sub(r"[ \t]+", " ", line).strip())
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# Page markers let the chunker record page numbers for PDFs. They are private-use characters so they survive normalisation,
# and are stripped before anything is stored or shown.
_PAGE_MARK = re.compile("\ue000(\\d+)\ue001")


def page_marker(n: int) -> str:
    return f"\ue000{n}\ue001"


def strip_page_markers(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", _PAGE_MARK.sub("", text)).strip()


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split_sentences(text: str) -> list[str]:
    out: list[str] = []
    for para in re.split(r"\n+", text):
        para = para.strip()
        if not para:
            continue
        parts = _SENT_SPLIT.split(para)
        buf = ""
        for part in parts:
            buf = f"{buf} {part}".strip() if buf else part
            if _ABBREV.search(buf):
                continue
            out.append(buf)
            buf = ""
        if buf:
            out.append(buf)
    return [s for s in out if len(s) > 1]
