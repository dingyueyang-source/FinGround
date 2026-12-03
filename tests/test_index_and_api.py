"""Index persistence and retrieval API tests against the built index."""
import csv
import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from finground_rag.api import EvidenceChunk, FinGroundRetriever
from finground_rag.index_store import CorpusIndex, IndexCorruptError, IndexNotFoundError, build_index

Q_REVENUE = "total revenue for the fiscal year"


# ------------------------------------------------------------------ persistence
def test_index_parts_are_consistent(retriever):
    idx = retriever.index
    n = len(idx.chunks)
    assert idx.faiss_index.ntotal == idx.bm25.n_docs == n == idx.info["num_chunks"]
    assert len({c["chunk_id"] for c in idx.chunks}) == n
    assert idx.info["embed_dim"] == idx.faiss_index.d == 384


def test_reload_gives_identical_results(settings, retriever):
    again = FinGroundRetriever(settings)
    a = retriever.retrieve(Q_REVENUE, company="NVIDIA", top_k=5, rerank=False)
    b = again.retrieve(Q_REVENUE, company="NVIDIA", top_k=5, rerank=False)
    assert [x.chunk_id for x in a] == [x.chunk_id for x in b]
    assert [x.score for x in a] == [x.score for x in b]


def test_missing_index_raises(tmp_path):
    with pytest.raises(IndexNotFoundError):
        CorpusIndex.load(tmp_path)


def test_corrupted_index_detected(settings, tmp_path):
    dst = tmp_path / "idx"
    shutil.copytree(settings.index_dir, dst)
    lines = (dst / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    (dst / "chunks.jsonl").write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(IndexCorruptError):
        CorpusIndex.load(dst)


def test_build_is_idempotent(settings, tmp_path):
    src = settings.chunks_dir / "sec_TXN_10-K_2023-12-31.jsonl"
    if not src.exists():
        pytest.skip("parsed chunks not available (only after scripts/parse_documents.py)")
    work = tmp_path / "work"
    (work / "chunks").mkdir(parents=True)
    shutil.copy(src, work / "chunks")
    s = replace(settings, work_dir=work, index_name="t")   # embed cache lives under work too
    first = build_index(s, ["sec_edgar"])
    second = build_index(s, ["sec_edgar"])
    forced = build_index(s, ["sec_edgar"], force=True)
    assert first["status"] == "built" and second["status"] == "skipped_unchanged"
    assert first["num_chunks"] == second["num_chunks"] == forced["num_chunks"]
    assert first["corpus_fingerprint"] == forced["corpus_fingerprint"]
    assert CorpusIndex.load(s.index_dir).faiss_index.ntotal == first["num_chunks"]   # not doubled


# ------------------------------------------------------------------ retrieval modes
@pytest.mark.parametrize("mode,rerank", [("bm25", False), ("vector", False), ("hybrid", False), ("hybrid", True)])
def test_modes_return_structured_results(retriever, mode, rerank):
    resp = retriever.search("Total current assets balance sheet", company="NVIDIA", fiscal_year=2024,
                            filing_type="10-K", top_k=5, mode=mode, rerank=rerank)
    assert resp.mode == mode and resp.reranked == rerank
    assert 1 <= len(resp.results) <= 5
    assert [r.rank for r in resp.results] == list(range(1, len(resp.results) + 1))
    scores = [r.score for r in resp.results]
    assert scores == sorted(scores, reverse=True)
    json.dumps(resp.to_dict())                                  # serialisable for FastAPI
    for r in resp.results:
        assert isinstance(r, EvidenceChunk) and r.text and r.locator
        assert r.document_id == "sec_NVDA_10-K_2024-01-28"


def test_hybrid_records_both_retrievers(retriever):
    resp = retriever.search("NVIDIA revenue by end market Data Center Gaming", company="NVDA",
                            top_k=10, rerank=False)
    keys = set().union(*(r.retrieval_scores.keys() for r in resp.results))
    assert {"bm25_rank", "vector_rank", "rrf_score"} <= keys
    assert resp.candidates["bm25"] > 0 and resp.candidates["vector"] > 0


# ------------------------------------------------------------------ filters
def test_company_and_year_filters(retriever):
    for r in retriever.retrieve(Q_REVENUE, company="Caterpillar", fiscal_year=2024, top_k=10, rerank=False):
        assert r.company == "CATERPILLAR INC" and r.fiscal_year == 2024 and r.filing_type == "10-Q"
    res = retriever.retrieve(Q_REVENUE, company=["PG", "Starbucks"], top_k=20, rerank=False)
    assert {r.company for r in res} <= {"PROCTER & GAMBLE Co", "STARBUCKS CORP"}


def test_filing_type_and_dataset_filters(retriever):
    res = retriever.retrieve("quarterly results", filing_type="10q", dataset="sec_edgar", top_k=20, rerank=False)
    assert res and all(r.filing_type == "10-Q" and r.dataset == "sec_edgar" for r in res)
    fb = retriever.retrieve("net revenue", dataset="financebench", filing_type="EARNINGS", top_k=5, rerank=False)
    assert fb and all(r.dataset == "financebench" and r.page_start for r in fb)


def test_no_match_returns_empty_with_warning(retriever):
    resp = retriever.search(Q_REVENUE, company="Nonexistent Widgets Corp")
    assert resp.results == [] and resp.matched_chunks == 0 and resp.warnings
    assert retriever.retrieve(Q_REVENUE, company="NVIDIA", fiscal_year=2019) == []


def test_bm25_with_no_shared_terms_returns_empty(retriever):
    assert retriever.retrieve("zxqv wkpl", mode="bm25", rerank=False) == []


@pytest.mark.parametrize("kwargs", [
    {"question": ""}, {"question": "   "}, {"question": None},
    {"question": "revenue", "top_k": 0}, {"question": "revenue", "top_k": 51}, {"question": "revenue", "top_k": "5"},
    {"question": "revenue", "mode": "sparse"}, {"question": "revenue", "fiscal_year": "FY23"},
    {"question": "revenue", "fiscal_year": 1850}, {"question": "revenue", "filing_type": "annual letter"},
    {"question": "revenue", "dataset": "finqa"}, {"question": "revenue", "company": ""},
])
def test_invalid_arguments_raise_value_error(retriever, kwargs):
    with pytest.raises(ValueError):
        retriever.search(**kwargs)


# ------------------------------------------------------------------ metadata pass-through
def _reference_metadata(settings, retriever) -> dict:
    """Per-document metadata from the raw manifest if present, else from the bundle's documents.jsonl."""
    if settings.manifest_path.exists():
        with open(settings.manifest_path, encoding="utf-8-sig") as f:
            return {r["doc_id"]: {"company": r["company"], "relpath": r["local_path"], "fiscal_year": r["fiscal_year"],
                                  "accession": r["accession_number"], "url": r["source_url"]}
                    for r in csv.DictReader(f) if r["record_type"] == "filing_document"}
    docs = retriever.index.directory / "documents.jsonl"
    if not docs.exists():
        pytest.skip("neither raw manifest nor bundle documents.jsonl available")
    out = {}
    for line in docs.read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        out[d["document_id"]] = {"company": d["company"], "relpath": d["source_relpath"],
                                 "fiscal_year": str(d["fiscal_year"]), "accession": d["accession_number"] or "",
                                 "url": d["source_url"] or ""}
    return out


def test_metadata_matches_manifest(settings, retriever):
    ref = _reference_metadata(settings, retriever)
    res = retriever.retrieve("cash flows from operating activities", top_k=20, rerank=False)
    res += retriever.retrieve("cash flows from operating activities", dataset="financebench", top_k=20, rerank=False)
    assert res
    for r in res:
        m = ref[r.document_id]
        assert r.company == m["company"] and r.source_relpath == m["relpath"]
        assert str(r.fiscal_year) == m["fiscal_year"] and (r.accession_number or "") == m["accession"]
        assert (r.source_url or "") == m["url"]
        # absolute path only when the raw file is really present on this machine
        assert r.source_path is None or Path(r.source_path).exists()


def test_same_query_is_stable(retriever):
    runs = [[(r.chunk_id, r.score) for r in retriever.retrieve(Q_REVENUE, company="Visa", top_k=5)]
            for _ in range(3)]
    assert runs[0] == runs[1] == runs[2]


def test_neighbors_and_get_chunk(retriever):
    r = retriever.retrieve("Total current assets", company="NVIDIA", fiscal_year=2024, top_k=1, rerank=False)[0]
    assert retriever.get_chunk(r.chunk_id).text == r.text
    nb = retriever.get_neighbors(r.chunk_id, window=1)
    assert r.chunk_id in [x.chunk_id for x in nb] and all(x.document_id == r.document_id for x in nb)
    assert retriever.get_chunk("nope::00000") is None
