import numpy as np
import pytest

from finground_rag.bm25 import BM25Index, tokenize
from finground_rag.retrieval import rrf_fuse

CORPUS = [
    "Net sales increased to $82,006 million in fiscal 2023",
    "Capital expenditures were $1,577 million for property, plant and equipment",
    "The Company files its annual report on Form 10-K with the SEC",
    "Operating income and net sales by segment",
    "Risk factors include competition and supply chain disruptions",
]


def test_tokenizer_normalises_financial_text():
    toks = tokenize("Form 10-K: $1,577 million (PP&E) capital expenditures in FY2023")
    assert "10k" in toks and "1577" in toks and "expenditure" in toks and "2023" in toks
    assert "the" not in tokenize("the net sales")
    assert tokenize("NET SALES") == tokenize("net sales")


def test_bm25_matches_rank_bm25_reference():
    rank_bm25 = pytest.importorskip("rank_bm25")
    docs = [tokenize(t) for t in CORPUS]
    ours = BM25Index.build(docs)
    ref = rank_bm25.BM25Okapi(docs)
    for q in ["net sales 2023", "capital expenditures", "form 10-k annual report", "segment"]:
        np.testing.assert_allclose(ours.scores(tokenize(q)), ref.get_scores(tokenize(q)), rtol=1e-9, atol=1e-12)


def test_bm25_unknown_terms_score_zero():
    idx = BM25Index.build([tokenize(t) for t in CORPUS])
    assert not idx.scores(tokenize("zzzz qqqq")).any()


def test_bm25_save_load_roundtrip(tmp_path):
    idx = BM25Index.build([tokenize(t) for t in CORPUS])
    idx.save(tmp_path)
    again = BM25Index.load(tmp_path)
    q = tokenize("net sales")
    np.testing.assert_array_equal(idx.scores(q), again.scores(q))


def test_rrf_uses_ranks_not_raw_scores():
    # raw scores on very different scales must not matter
    fused = rrf_fuse({"bm25": [(1, 900.0), (2, 5.0)], "vector": [(2, 0.91), (3, 0.90)]}, k=60)
    scores = dict(fused)
    assert scores[2] == pytest.approx(1 / 62 + 1 / 61)        # rank 2 in bm25, rank 1 in vector
    assert scores[1] == pytest.approx(1 / 61)
    assert scores[3] == pytest.approx(1 / 62)
    assert [r for r, _ in fused] == [2, 1, 3]                    # found by both -> first


def test_rrf_is_deterministic_on_ties():
    fused = rrf_fuse({"a": [(5, 1.0)], "b": [(3, 1.0)]})
    assert [r for r, _ in fused] == [3, 5]
