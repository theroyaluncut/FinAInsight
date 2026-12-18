import pytest

from app.ingest import sentiment as lex
from app.ingest.chunking import chunk_document
from app.ingest.entities import extract_entities, infer_primary_company
from app.ingest.normalize import content_hash, normalize_text, split_sentences
from app.ingest.parsers import UnsupportedFormat, parse_upload
from app.ingest.pipeline import detect_date, detect_doc_type
from tests.conftest import SAMPLE_TRANSCRIPT

HTML = """<html><head><title>T</title><script>var x="revenue $999 billion";</script><style>p{}</style></head>
<body><nav>Home | Markets</nav><article><h1>Nimbus Cloudworks Beats Estimates</h1>
<p>Nimbus Cloudworks (NMBZ) reported revenue of $1.2 billion.</p>
<table><tr><th>Item</th><th>Q3</th></tr><tr><td>Revenue</td><td>1,200.0</td></tr></table>
</article><footer>Subscribe</footer></body></html>"""


def test_html_parser_strips_chrome_keeps_tables():
    p = parse_upload("n.html", HTML.encode())
    assert "999" not in p.text and "Markets" not in p.text and "Subscribe" not in p.text
    assert "Revenue | 1,200.0" in p.text
    assert p.title == "Nimbus Cloudworks Beats Estimates"


def test_csv_and_text_parsers():
    assert "a | b" in parse_upload("x.csv", b"a,b\n1,2\n").text
    assert parse_upload("x.txt", "caf\u00e9 revenue".encode("utf-8")).text == "caf\u00e9 revenue"
    assert parse_upload("x.txt", "caf\xe9".encode("cp1252")).text == "caf\xe9"


def test_unsupported_and_encrypted_rejected():
    with pytest.raises(UnsupportedFormat):
        parse_upload("x.exe", b"MZ")
    with pytest.raises(UnsupportedFormat):
        parse_upload("noext", b"hello")


def test_pdf_without_text_rejected():
    from pypdf import PdfWriter
    import io

    w = PdfWriter()
    w.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    w.write(buf)
    with pytest.raises(UnsupportedFormat):
        parse_upload("blank.pdf", buf.getvalue())


def test_normalize():
    raw = "\ufeff\u201cRevenue\u201d\u00a0was\u2014up  5%\r\n\r\n\r\n\r\nPage 3 of 10\nNext"
    out = normalize_text(raw)
    assert '"Revenue" was' in out and "Page 3" not in out and "\n\n\n" not in out and "\r" not in out
    assert content_hash(out) == content_hash(normalize_text(raw))


def test_sentence_splitter_keeps_abbreviations():
    s = split_sentences("Acme Inc. reported growth. Revenue rose 5.5% to $1.2 billion. Margins held.")
    assert len(s) == 3 and s[0].startswith("Acme Inc.")


def test_entities_and_primary_company():
    text = SAMPLE_TRANSCRIPT + "\nNimbus Cloudworks (NMBZ) is a peer. Nimbus Cloudworks grew. Nimbus Cloudworks"
    ents = extract_entities(text)
    assert any(c["ticker"] == "NMBZ" for c in ents["companies"])
    assert infer_primary_company(ents)["name"] == "Nimbus Cloudworks"
    assert "$1.25 billion" in ents["money"] and "14.5%" in ents["percents"]
    assert any("Jane Doe" in p for p in ents["people"])


def test_doc_type_and_date_detection():
    assert detect_doc_type("t.txt", SAMPLE_TRANSCRIPT) == "transcript"
    table = "Income statement\n" + "\n".join(f"Row {i} | {i}.0 | {i}.5" for i in range(10))
    assert detect_doc_type("s.txt", table) == "statement"
    assert detect_doc_type("note.txt", "Internal research note on X") == "note"
    assert str(detect_date("Reported on November 10, 2026 by the company")) == "2026-11-10"
    assert str(detect_date("Date: 2026-03-05")) == "2026-03-05"
    assert detect_date("no dates here") is None


def test_transcript_chunking_splits_sections():
    chunks = chunk_document(normalize_text(SAMPLE_TRANSCRIPT), "transcript")
    sections = {c.section for c in chunks}
    assert sections == {"Prepared Remarks", "Q&A"}
    assert all(len(c.text) <= 1500 for c in chunks)


def test_statement_chunking_keeps_tables_together():
    text = "Income Statement\nLine | A | B\nRevenue | 1 | 2\n\nBalance Sheet\nLine | A | B\nAssets | 3 | 4"
    chunks = chunk_document(text, "statement")
    assert len(chunks) == 1 or all("|" in c.text for c in chunks)
    assert "Revenue | 1 | 2" in "".join(c.text for c in chunks)


def test_long_paragraph_is_split():
    text = " ".join(f"Sentence number {i} talks about revenue and margins in detail." for i in range(80))
    chunks = chunk_document(text, "news")
    assert len(chunks) > 1 and all(len(c.text) <= 1500 for c in chunks)


def test_lexicon_sentiment_polarity_and_negation():
    assert lex.tag("Record growth, strong demand and robust margins; we raised guidance.")[0] == "positive"
    assert lex.tag("Weak results, declining demand, mounting pressure and a restructuring charge.")[0] == "negative"
    assert lex.score_text("results were not strong") < lex.score_text("results were strong")
    assert lex.tag("The meeting is scheduled for Tuesday.")[0] == "neutral"


def test_duplicate_upload_is_detected(client, auth):
    from tests.conftest import upload

    h = auth("analyst")
    first = upload(client, h).json()
    second = upload(client, h).json()
    assert not first["duplicate"] and second["duplicate"]
    assert first["document"]["id"] == second["document"]["id"]


def test_upload_validation(client, auth):
    from tests.conftest import upload

    h = auth("analyst")
    assert upload(client, h, name="x.exe").status_code == 415
    assert upload(client, h, text="").status_code == 422
    assert upload(client, h, text="too short").status_code == 422
    assert upload(client, h, classification="secret").status_code == 422
    assert upload(client, h, doc_type="poem").status_code == 422
    assert upload(client, h, published_date="11/10/2026").status_code == 422
