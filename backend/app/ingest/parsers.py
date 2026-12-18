"""Parse uploaded files (txt/md/html/pdf/csv) into plain text."""
import csv
import io
import re
from dataclasses import dataclass

from bs4 import BeautifulSoup

from app.ingest.normalize import page_marker

SUPPORTED = {".txt", ".md", ".html", ".htm", ".pdf", ".csv"}


class UnsupportedFormat(ValueError):
    pass


@dataclass
class ParsedDoc:
    text: str
    title: str | None
    fmt: str


def _decode(data: bytes) -> str:
    # UTF-16 only when a BOM says so; otherwise it would "successfully" mis-decode short single-byte files.
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return data.decode("utf-16")
        except UnicodeDecodeError:
            pass
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def parse_html(html: str) -> ParsedDoc:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "noscript", "iframe"]):
        tag.decompose()
    title = None
    if soup.title and soup.title.string:
        title = soup.title.string.strip()
    h1 = soup.find("h1")
    if h1 and h1.get_text(strip=True):
        title = h1.get_text(" ", strip=True)

    for table in soup.find_all("table"):
        rows = []
        for tr in table.find_all("tr"):
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
            if any(cells):
                rows.append(" | ".join(cells))
        pre = soup.new_tag("pre")
        pre.string = "\n".join(rows)
        table.replace_with(pre)

    blocks = []
    root = soup.body or soup
    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "blockquote", "pre", "div"], recursive=True):
        if el.name == "div" and el.find(["p", "li", "h1", "h2", "h3", "div"]):
            continue  # container, children will be visited
        t = el.get_text(" ", strip=True)
        if t:
            blocks.append(t)
    text = "\n\n".join(blocks) if blocks else root.get_text("\n", strip=True)
    return ParsedDoc(text=text, title=title, fmt="html")


def _strip_repeated_furniture(pages: list[str]) -> list[str]:
    """Remove running headers/footers (e.g. 'HDFC Bank Limited / July 18, 2026 / Page 4 of 16') that repeat on most pages.

    Only the first 3 and last 2 lines of each page are considered, and digits are ignored when comparing, so page numbers match.
    """
    if len(pages) < 3:
        return pages

    def key(line: str) -> str:
        return re.sub(r"\d+", "#", line.strip().lower())

    def zones(lines: list[str]) -> set[int]:
        nonempty = [i for i, ln in enumerate(lines) if ln.strip()]
        return set(nonempty[:3] + nonempty[-2:])

    split = [pg.split("\n") for pg in pages]
    counts: dict[str, int] = {}
    for lines in split:
        seen = {key(lines[i]) for i in zones(lines) if len(lines[i].strip()) <= 80}
        for k in seen:
            counts[k] = counts.get(k, 0) + 1
    threshold = max(3, -(-len(pages) // 2))  # at least half the pages
    repeated = {k for k, c in counts.items() if c >= threshold and k}
    out = []
    for n, lines in enumerate(split):
        if n == 0:  # the cover page often repeats the title/date that later pages carry as a running header - keep it
            out.append("\n".join(lines))
            continue
        z = zones(lines)
        out.append("\n".join(ln for i, ln in enumerate(lines) if not (i in z and key(ln) in repeated)))
    return out


_JUNK_TITLE = re.compile(r"^(microsoft (word|powerpoint|excel)|untitled|document\d*|slide\d*|presentation\d*)\b|\.(docx?|pdf|pptx?|indd)\b|_v[fF\d]\b", re.I)


def _usable_title(title: str | None) -> str | None:
    """PDF metadata titles are often authoring-tool leftovers ('Microsoft Word - report_vF'); those are worse than no title."""
    t = (title or "").strip()
    return None if len(t) < 4 or _JUNK_TITLE.search(t) else t


def parse_pdf(data: bytes) -> ParsedDoc:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        raise UnsupportedFormat("Encrypted PDFs are not supported")
    pages = _strip_repeated_furniture([(p.extract_text() or "") for p in reader.pages])
    if not any(pg.strip() for pg in pages):
        text = ""
    else:  # page markers feed page numbers into chunk metadata; the pipeline strips them before anything is stored
        text = "\n\n".join(f"{page_marker(i)}\n{pg.strip()}" for i, pg in enumerate(pages, 1) if pg.strip()).strip()
    if not text:
        raise UnsupportedFormat("PDF contains no extractable text (scanned images need OCR)")
    meta_title = _usable_title(reader.metadata.title if reader.metadata else None)
    return ParsedDoc(text=text, title=meta_title, fmt="pdf")


def parse_csv(raw: str) -> ParsedDoc:
    try:
        dialect = csv.Sniffer().sniff(raw[:4096], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    rows = [r for r in csv.reader(io.StringIO(raw), dialect) if any(c.strip() for c in r)]
    text = "\n".join(" | ".join(c.strip() for c in r) for r in rows)
    return ParsedDoc(text=text, title=None, fmt="csv")


def parse_upload(filename: str, data: bytes) -> ParsedDoc:
    name = filename.lower()
    ext = "." + name.rsplit(".", 1)[-1] if "." in name else ""
    if ext not in SUPPORTED:
        raise UnsupportedFormat(f"Unsupported file type '{ext or 'none'}'. Allowed: {', '.join(sorted(SUPPORTED))}")
    if ext == ".pdf":
        return parse_pdf(data)
    raw = _decode(data)
    if ext in (".html", ".htm"):
        return parse_html(raw)
    if ext == ".csv":
        return parse_csv(raw)
    return ParsedDoc(text=raw, title=None, fmt="text")
