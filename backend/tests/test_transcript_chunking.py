from pathlib import Path

import pytest

from app.ingest.normalize import normalize_text, strip_page_markers
from app.ingest.parsers import parse_upload
from app.ingest.transcript import chunk_transcript, parse_turns
from tests.conftest import upload

PDF = Path(__file__).resolve().parents[2] / "data" / "samples" / "hdfc-bank-q1fy27-earnings-call.pdf"
pytestmark = pytest.mark.skipif(not PDF.exists(), reason="sample transcript PDF not present")


@pytest.fixture(scope="module")
def marked():
    return normalize_text(parse_upload(PDF.name, PDF.read_bytes()).text)


@pytest.fixture(scope="module")
def chunks(marked):
    return chunk_transcript(marked)


def test_pdf_running_headers_and_page_numbers_are_removed(marked):
    text = strip_page_markers(marked)
    assert "Page 4 of 16" not in text
    assert text.count("HDFC Bank Limited\nJuly 18, 2026") == 0  # the repeated page header
    assert "How would the FCNR mobilization impact them?" not in text.split("How would\n")[0]  # sentence continues across the page break


def test_speakers_roles_and_firms_are_detected(marked):
    header, cover, turns = parse_turns(marked)
    assert header.company == "HDFC Bank Limited" and header.period == "Q1 FY27"
    mgmt = {t.speaker for t in turns if t.role == "management"}
    assert mgmt == {"Srinivasan Vaidyanathan", "Sashidhar Jagdishan", "Kaizad Bharucha"}
    analysts = {t.speaker: t.firm for t in turns if t.role == "analyst"}
    assert len(analysts) == 8
    assert analysts["Kunal Shah"] == "Citigroup" and analysts["Nitin Aggarwal"] == "Motilal Oswal"
    cfo = next(t for t in turns if t.speaker == "Srinivasan Vaidyanathan")
    assert cfo.title == "Chief Financial Officer"
    first_qa = next(t for t in turns if t.section == "Q&A" and t.role == "analyst")
    assert first_qa.speaker == "Mahrukh Adajania"
    assert all(t.section == "Prepared Remarks" for t in turns[: turns.index(first_qa)] if t.role != "moderator" or "question" not in t.text.lower())


def test_chunks_are_sentence_aligned_and_sized_for_embedding(chunks):
    sizes = sorted(len(c.text) for c in chunks)
    assert max(sizes) <= 1500 * 1.25
    assert sizes[len(sizes) // 2] > 900  # median chunk is substantial, not a stub
    assert sizes[0] >= 200
    for c in chunks:
        assert c.text.split(":", 1)[0].count(" ") <= 3 or c.attrs["kind"] == "cover"  # starts with a speaker label
        assert c.text.rstrip()[-1] in '.?!"\')' or c.attrs["kind"] == "cover", c.text[-60:]


def test_moderator_boilerplate_is_not_indexed(chunks):
    blob = "\n".join(c.text for c in chunks)
    assert "Ladies and gentlemen, good day" not in blob
    assert "is from the line of" not in blob  # moderator introductions of analysts
    assert "Please stay connected while we check the management connection" not in blob
    assert "listen-only mode" not in blob


def test_qa_exchanges_keep_question_context_and_metadata(chunks):
    hit = next(c for c in chunks if "INR14,000 crores" in c.text)
    a = hit.attrs
    assert hit.section == "Q&A" and a["analyst"] == "Nitin Aggarwal" and a["firm"] == "Motilal Oswal"
    assert "Kaizad Bharucha" in a["speakers"] and a["page_start"] in (12, 13)
    assert "Question from Nitin Aggarwal (Motilal Oswal)" in a["context"]
    # an answer chunk that continues a long reply still carries the question it answers
    cont = [c for c in chunks if c.attrs.get("analyst") == "Kunal Shah"]
    assert len(cont) >= 2 and all("Kunal Shah" in c.attrs["context"] for c in cont)


def test_prepared_remarks_chunks_are_attributed_to_the_speaker(chunks):
    rem = [c for c in chunks if c.section == "Prepared Remarks"]
    assert rem and any(c.attrs["speaker"] == "Sashidhar Jagdishan" for c in rem)
    ceo = next(c for c in rem if "GenAI" in c.text)
    assert ceo.attrs["page_start"] == 3 and "Chief Executive Officer" in ceo.attrs["context"]


def test_non_transcript_text_falls_back(marked):
    assert chunk_transcript("Just a plain paragraph of prose.\n\nAnother paragraph with no speakers at all.") is None


def test_pdf_upload_end_to_end(client, auth):
    h = auth("analyst")
    r = client.post("/api/documents", headers=h, files={"file": (PDF.name, PDF.read_bytes(), "application/pdf")},
                    data={"classification": "public", "summarize": "false"})
    assert r.status_code == 201, r.text
    doc = r.json()["document"]
    assert doc["doc_type"] == "transcript" and doc["company"] == "HDFC Bank Limited"
    assert doc["title"] == "HDFC Bank Limited Q1 FY27 Earnings Conference Call"
    assert doc["published_date"] == "2026-07-18" and doc["sector"] == "Financials"
    full = client.get(f"/api/documents/{doc['id']}", headers=h).json()
    assert "\ue000" not in full["text"] and "Page 4 of 16" not in full["text"]  # no page markers leak into stored text
    assert full["chunk_count"] == len(chunk_transcript(normalize_text(parse_upload(PDF.name, PDF.read_bytes()).text)))
    # a duplicate upload is recognised
    again = client.post("/api/documents", headers=h, files={"file": (PDF.name, PDF.read_bytes(), "application/pdf")}, data={"classification": "public"})
    assert again.json()["duplicate"] is True


def test_generic_upload_helper_still_chunks_old_style_transcripts(client, auth):
    r = upload(client, auth("analyst"), summarize="false")
    assert r.status_code == 201 and r.json()["document"]["doc_type"] == "transcript"
