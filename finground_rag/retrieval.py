"""BM25, dense (FAISS) and hybrid retrieval with metadata filters.

What RAG-cy's HybridRetriever did: vector search only, then LLM reranking (BM25Retriever
existed but was never called). Here both retrievers run on the same filtered candidate set
and their rankings are fused with Reciprocal Rank Fusion (Cormack, Clarke & Buettcher, 2009):

    rrf(d) = sum over retrievers r that returned d of  w_r / (k + rank_r(d)),  k = 60

RRF uses ranks only, so BM25 scores (unbounded) and cosine similarities (-1..1) are never
added together. A chunk found by both retrievers is rewarded; a chunk found by one keeps its
single contribution. Ties are broken by chunk row order, so results are deterministic.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import faiss
import numpy as np

from .bm25 import tokenize
from .documents import normalize_company, normalize_filing_type
from .index_store import CorpusIndex

Scalar = Union[str, int]


@dataclass
class Filters:
    company: Optional[Union[str, Sequence[str]]] = None
    fiscal_year: Optional[Union[Scalar, Sequence[Scalar]]] = None
    filing_type: Optional[Union[str, Sequence[str]]] = None
    dataset: Optional[Union[str, Sequence[str]]] = None
    document_id: Optional[Union[str, Sequence[str]]] = None

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


def _as_list(v) -> list:
    if v is None:
        return []
    if isinstance(v, (list, tuple, set)):
        return list(v)
    return [v]


class FilterIndex:
    """Column arrays over all chunks for fast boolean filtering."""

    def __init__(self, chunks: list[dict]):
        self.company_key = np.array([normalize_company(c["company"]) for c in chunks], dtype=object)
        self.ticker = np.array([(c.get("ticker") or "").lower() for c in chunks], dtype=object)
        self.fiscal_year = np.array([c["fiscal_year"] if c["fiscal_year"] is not None else -1 for c in chunks])
        self.filing_type = np.array([c["filing_type"] for c in chunks], dtype=object)
        self.dataset = np.array([c["dataset"] for c in chunks], dtype=object)
        self.document_id = np.array([c["document_id"] for c in chunks], dtype=object)
        self.known_companies = sorted(set(self.company_key))

    def _company_mask(self, names: list[str], warnings: list[str]) -> np.ndarray:
        mask = np.zeros(len(self.company_key), dtype=bool)
        for name in names:
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"company must be a non-empty string, got {name!r}")
            key = normalize_company(name)
            m = (self.company_key == key) | (self.ticker == name.strip().lower())
            if not m.any() and key:
                # whole-word prefix, e.g. "Exxon" -> "exxon mobil"
                m = np.array([k == key or k.startswith(key + " ") for k in self.company_key])
            if not m.any():
                warnings.append(f"no indexed document matches company={name!r}")
            mask |= m
        return mask

    def mask(self, f: Filters, warnings: list[str]) -> np.ndarray:
        m = np.ones(len(self.company_key), dtype=bool)
        if f.company is not None:
            m &= self._company_mask(_as_list(f.company), warnings)
        if f.fiscal_year is not None:
            years = []
            for y in _as_list(f.fiscal_year):
                if isinstance(y, bool) or not (isinstance(y, int) or (isinstance(y, str) and y.strip().isdigit())):
                    raise ValueError(f"fiscal_year must be an int like 2023, got {y!r}")
                y = int(y)
                if not 1990 <= y <= 2100:
                    raise ValueError(f"fiscal_year out of range: {y}")
                years.append(y)
            m &= np.isin(self.fiscal_year, years)
        if f.filing_type is not None:
            types = [normalize_filing_type(t) for t in _as_list(f.filing_type)]
            m &= np.isin(self.filing_type, types)
        if f.dataset is not None:
            ds = _as_list(f.dataset)
            bad = [d for d in ds if d not in ("sec_edgar", "financebench")]
            if bad:
                raise ValueError(f"dataset must be 'sec_edgar' or 'financebench', got {bad}")
            m &= np.isin(self.dataset, ds)
        if f.document_id is not None:
            ids = _as_list(f.document_id)
            m &= np.isin(self.document_id, ids)
            unknown = set(ids) - set(self.document_id)
            if unknown:
                warnings.append(f"unknown document_id(s): {sorted(unknown)}")
        return m


def bm25_search(index: CorpusIndex, query: str, mask: np.ndarray, k: int) -> list[tuple[int, float]]:
    scores = index.bm25.scores(tokenize(query))
    scores = np.where(mask, scores, 0.0)
    cand = np.flatnonzero(scores > 0)                 # no shared term -> not a BM25 hit
    if cand.size == 0:
        return []
    order = cand[np.lexsort((cand, -scores[cand]))][:k]
    return [(int(r), float(scores[r])) for r in order]


def vector_search(index: CorpusIndex, qvec: np.ndarray, mask: np.ndarray, k: int) -> list[tuple[int, float]]:
    n_allowed = int(mask.sum())
    if n_allowed == 0:
        return []
    k = min(k, n_allowed)
    if n_allowed == len(mask):
        D, I = index.faiss_index.search(qvec, k)
    else:
        ids = np.flatnonzero(mask).astype("int64")
        params = faiss.SearchParameters()
        params.sel = faiss.IDSelectorBatch(ids)
        D, I = index.faiss_index.search(qvec, k, params=params)
    hits = [(int(i), float(d)) for i, d in zip(I[0], D[0]) if i >= 0]
    hits.sort(key=lambda x: (-x[1], x[0]))
    return hits


def rrf_fuse(rankings: dict[str, list[tuple[int, float]]], k: int = 60,
             weights: Optional[dict[str, float]] = None) -> list[tuple[int, float]]:
    fused: dict[int, float] = {}
    for name, hits in rankings.items():
        w = (weights or {}).get(name, 1.0)
        for rank, (row, _) in enumerate(hits, start=1):
            fused[row] = fused.get(row, 0.0) + w / (k + rank)
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))
