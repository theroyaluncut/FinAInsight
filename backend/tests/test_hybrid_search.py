from pathlib import Path

import pytest
from tests.conftest import upload
from tests.fakes import ConceptEmbedder, FakeExternal

from app.embeddings import router
from app.services import retrieval
from app.vector import indexer, store

PDF = Path(__file__).resolve().parents[2] / "data" / "samples" / "hdfc-bank-q1fy27-earnings-call.pdf"

DOC_AI = """Gamma Bank Q1 earnings call transcript
Date: July 18, 2026

Operator: Welcome to the call.
Jane Doe, Chief Executive Officer: We are on the cusp of harnessing GenAI across our processes and several lighthouse programs go live this year.
John Roe, Chief Financial Officer: Revenue came in at $1.25 billion.
Jane Doe, Chief Executive Officer: Security matters and we will use GenAI to strengthen our defences as well.

Question-and-Answer Session

Operator: Our first question comes from Sam Lee with Fjord Capital.
Sam Lee, Fjord Capital: How is demand trending?
Jane Doe, Chief Executive Officer: Demand remains healthy across our customers.
"""
DOC_BRANCH = """Delta Bank branch productivity note
Date: July 10, 2026

Each branch now delivers INR 330 crores of deposits, up from INR 266 crores in FY23, and the branch network keeps maturing.
The distribution investments are paying back as branches age. Branch vintages under five years are close to forty percent of the network.
"""
DOC_OTHER = "Epsilon Energy weekly note\nDate: July 9, 2026\n\nCrude inventories fell and refinery utilisation rose in the period under review for the energy complex."


@pytest.fixture
def concept(monkeypatch):
    emb = ConceptEmbedder()
    monkeypatch.setattr(router, "local_embedder", lambda: emb)
    router.reset()
    monkeypatch.setattr(router, "local_embedder", lambda: emb)
    yield emb
    router.reset()


def _load(client, h, **form):
    ids = {}
    for key, text, extra in [("ai", DOC_AI, {"sector": "Financials"}), ("branch", DOC_BRANCH, {"sector": "Financials"}),
                             ("other", DOC_OTHER, {"sector": "Energy"})]:
        r = upload(client, h, name=f"{key}.txt", text=text, summarize="false", **{**extra, **form})
        assert r.status_code == 201, r.text
        ids[key] = r.json()["document"]["id"]
    return ids


def _search(client, h, q, **params):
    r = client.get("/api/search", headers=h, params={"q": q, **params})
    assert r.status_code == 200, r.text
    return r.json()


def test_documents_are_indexed_in_chroma_on_upload(client, auth, concept):
    ids = _load(client, auth("analyst"))
    assert store.count(concept) == sum(1 for _ in range(1)) * store.count(concept) > 0
    assert store.stored_ids(concept)  # chunk ids written
    status = client.get("/api/admin/search/status", headers=auth("admin")).json()
    assert status["chunks_in_database"] == store.count(concept)
    assert ids


def test_semantic_side_finds_paraphrases_that_keyword_search_misses(client, auth, concept):
    h = auth("analyst")
    ids = _load(client, h)
    q = "What are the plans around artificial intelligence?"
    kw = _search(client, h, q, mode="keyword")
    assert not any(hit["doc_id"] == ids["ai"] for hit in kw["hits"])  # no shared words with the transcript
    hy = _search(client, h, q, mode="hybrid")
    assert hy["hits"][0]["doc_id"] == ids["ai"]
    assert hy["hits"][0]["relevant"] and hy["hits"][0]["semantic_rank"] == 1 and hy["hits"][0]["keyword_rank"] is None
    assert any(u.startswith("semantic:") for u in hy["used"]) and "keyword" in hy["used"]


def test_keyword_side_still_nails_exact_figures(client, auth, concept):
    h = auth("analyst")
    ids = _load(client, h)
    res = _search(client, h, "INR 330 crores deposits", mode="hybrid")
    assert res["hits"][0]["doc_id"] == ids["branch"] and res["hits"][0]["keyword_rank"] == 1


def test_hybrid_ranks_documents_found_by_both_rankers_first(client, auth, concept):
    h = auth("analyst")
    ids = _load(client, h)
    res = _search(client, h, "branch network distribution", mode="hybrid")
    top = res["hits"][0]
    assert top["doc_id"] == ids["branch"] and top["keyword_rank"] and top["semantic_rank"]


def test_semantic_only_mode_and_validation(client, auth, concept):
    h = auth("analyst")
    ids = _load(client, h)
    res = _search(client, h, "artificial intelligence", mode="semantic")
    assert res["hits"][0]["doc_id"] == ids["ai"] and "keyword" not in res["used"]
    assert client.get("/api/search", headers=h, params={"q": "x y", "mode": "bogus"}).status_code == 422
    assert client.get("/api/search", params={"q": "margins"}).status_code == 401


def test_filters_apply_to_both_rankers(client, auth, concept):
    h = auth("analyst")
    ids = _load(client, h)
    res = _search(client, h, "branch network distribution", sector="Energy")
    assert all(hit["doc_id"] == ids["other"] for hit in res["hits"])
    res = _search(client, h, "artificial intelligence", doc_id=ids["branch"], mode="semantic")
    assert all(hit["doc_id"] == ids["branch"] for hit in res["hits"])
    res = _search(client, h, "artificial intelligence", date_from="2026-07-15", mode="semantic")
    assert all(hit["date"] >= "2026-07-15" for hit in res["hits"]) and res["hits"]


def test_entitlements_hold_for_semantic_hits(client, auth, concept):
    ids = _load(client, auth("analyst"))
    for mode in ("hybrid", "semantic", "keyword"):
        res = _search(client, auth("tech"), "artificial intelligence branch network", mode=mode)  # tech user: Technology only
        assert res["hits"] == [], mode
    # the Financials documents are visible to an unrestricted user
    assert _search(client, auth("pm"), "artificial intelligence", mode="semantic")["hits"][0]["doc_id"] == ids["ai"]


def test_stale_or_foreign_vectors_are_ignored(client, auth, concept):
    h = auth("analyst")
    ids = _load(client, h)
    # a vector whose chunk no longer exists in the database must never surface
    import numpy as np
    store.upsert(concept, [999999], np.ones((1, concept.dim), dtype="float32") / 2, [{"doc_id": 999, "sector": "Financials", "published_ord": 739000}])
    res = _search(client, h, "artificial intelligence", mode="semantic")
    assert all(hit["chunk_id"] != 999999 for hit in res["hits"]) and res["hits"][0]["doc_id"] == ids["ai"]


def test_delete_removes_vectors(client, auth, concept):
    h = auth("analyst")
    ids = _load(client, h)
    before = store.count(concept)
    assert client.delete(f"/api/documents/{ids['ai']}", headers=h).status_code == 204
    assert 0 < store.count(concept) < before
    assert all(hit["doc_id"] != ids["ai"] for hit in _search(client, h, "artificial intelligence", mode="semantic")["hits"])


def test_embedding_outage_degrades_to_keyword(client, auth, concept, monkeypatch):
    h = auth("analyst")
    ids = _load(client, h)

    def boom(*a, **k):
        raise RuntimeError("chroma down")

    monkeypatch.setattr(store, "query", boom)
    res = _search(client, h, "INR 330 crores deposits", mode="hybrid")
    assert res["semantic_error"] is True and res["hits"][0]["doc_id"] == ids["branch"]


def test_confidential_documents_use_the_local_collection_only(client, auth, monkeypatch):
    local, ext = ConceptEmbedder(), FakeExternal()
    monkeypatch.setattr(router, "local_embedder", lambda: local)
    monkeypatch.setattr(router, "external_embedder", lambda: ext)
    h = auth("analyst")
    pub = upload(client, h, name="p.txt", text=DOC_AI, summarize="false", classification="public").json()["document"]["id"]
    conf = upload(client, h, name="c.txt", text=DOC_BRANCH, summarize="false", classification="confidential").json()["document"]["id"]
    from sqlalchemy import select

    from app.db.models import Chunk
    from app.db.session import SessionLocal

    with SessionLocal() as db:
        pub_chunks = set(db.scalars(select(Chunk.id).where(Chunk.document_id == pub)))
        conf_chunks = set(db.scalars(select(Chunk.id).where(Chunk.document_id == conf)))
    assert store.stored_ids(ext) == pub_chunks  # only the public document left the machine
    assert store.stored_ids(local) == conf_chunks
    assert ext.key != local.key


def test_reindex_missing_and_rebuild(client, auth, concept):
    h = auth("analyst")
    _load(client, h)
    total = store.count(concept)
    store.drop_all()
    assert store.count(concept) == 0
    result = indexer.reindex_all(only_missing=True)
    assert result["indexed"] == 3 and store.count(concept) == total
    assert indexer.reindex_all(only_missing=True)["skipped"] == 3  # nothing left to do
    assert indexer.reindex_all(rebuild=True)["indexed"] == 3 and store.count(concept) == total


def test_retrieval_without_any_vectors_is_plain_keyword_search(client, auth, concept):
    h = auth("analyst")
    ids = _load(client, h)
    store.drop_all()
    hits = retrieval.search("INR 330 crores deposits", k=3)
    assert hits[0].doc_id == ids["branch"] and hits[0].semantic_rank is None


def test_chat_over_pdf_transcript_uses_hybrid_and_cites_speaker_and_page(client, auth):
    if not PDF.exists():
        pytest.skip("sample PDF missing")
    h = auth("analyst")
    r = client.post("/api/documents", headers=h, files={"file": (PDF.name, PDF.read_bytes(), "application/pdf")},
                    data={"classification": "public", "summarize": "false"})
    doc_id = r.json()["document"]["id"]
    sid = client.post("/api/chat/sessions", headers=h).json()["id"]
    body = client.post(f"/api/chat/sessions/{sid}/messages", headers=h, json={"question": "How much was disbursed under ECLGS 5.0?", "doc_ids": [doc_id]}).text
    assert "event: citations" in body and "Kaizad Bharucha" in body and "p.13" in body or "pp.12-13" in body
    decline = client.post(f"/api/chat/sessions/{sid}/messages", headers=h, json={"question": "What is the best pasta recipe?", "doc_ids": [doc_id]}).text
    assert '"declined": true' in decline
