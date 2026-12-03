"""Public retrieval interface for the FinGround team.

    from finground_rag import retrieve
    chunks = retrieve("What was NVIDIA's revenue in fiscal 2024?", company="NVIDIA",
                      fiscal_year=2024, filing_type="10-K", top_k=5)
    for c in chunks:
        print(c.rank, c.company, c.fiscal_year, c.locator, c.text[:200])

Pipeline per query: metadata filter -> BM25 top-N and FAISS top-N on the filtered chunks
-> RRF fusion -> (optional) cross-encoder rerank of the fused top-M -> top_k.
Single-retriever modes ("bm25", "vector") and rerank=False exist for ablations.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from .config import Settings, get_settings
from .data_release import check_installed_index
from .embedding import Embedder
from .index_store import CorpusIndex
from .reranking import CrossEncoderReranker
from .retrieval import FilterIndex, Filters, bm25_search, rrf_fuse, vector_search

log = logging.getLogger(__name__)
MODES = ("hybrid", "bm25", "vector")
MAX_TOP_K = 50


@dataclass(frozen=True)
class EvidenceChunk:
    """One retrieved evidence chunk. All metadata is copied from the index (manifest + parser)."""
    rank: int                          # 1-based position in this result list
    score: float                       # ordering score: rerank score if reranked, else RRF / BM25 / cosine
    chunk_id: str                      # stable id "<document_id>::<5-digit index>"
    document_id: str                   # manifest doc_id, e.g. "sec_NVDA_10-K_2024-01-28", "fb_3M_2018_10K"
    text: str                          # evidence text (tables: one row per line, cells joined by " | ")
    chunk_type: str                    # "text" | "table"
    company: str                       # company name as in the manifest
    filing_type: str                   # "10-K", "10-Q", "8-K", "EARNINGS"
    fiscal_year: Optional[int]         # company fiscal year (SEC: dei:DocumentFiscalYearFocus; FB: doc_period)
    fiscal_period: Optional[str]       # e.g. "FY", "Q2", "2023Q2"
    period_end_date: Optional[str]     # ISO date (SEC filings only)
    dataset: str                       # "sec_edgar" (dev) | "financebench" (final-test corpus)
    section: Optional[str]             # e.g. "Item 8. Financial Statements and Supplementary Data"
    subsection: Optional[str]          # nearest heading inside the section
    locator: str                       # human-readable citation location
    page_start: Optional[int]          # PDF: 1-based physical page in the file (None for HTML)
    page_end: Optional[int]
    printed_page_label: Optional[str]  # page number printed in the filing, if present
    html_segment: Optional[int]        # HTML: page-break segment index (None for PDF)
    table_units: Optional[str]         # e.g. "(Dollars in millions)" for table chunks, if stated
    source_relpath: str                # filing path relative to the FinGround_data root, e.g. "documents/financebench_pdfs/3M_2018_10K.pdf"
    source_path: Optional[str]         # absolute local path, only if the raw filing exists on this machine (else None)
    source_url: Optional[str]          # official download URL (pinned GitHub commit for FinanceBench, sec.gov for SEC)
    original_doc_link: Optional[str]   # SEC filing index page / FinanceBench original link
    accession_number: Optional[str]
    cik: Optional[str]
    retrieval_scores: dict = field(default_factory=dict)  # bm25_rank/score, vector_rank/score, rrf_score, rerank_score

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RetrievalResponse:
    query: str
    filters: dict
    mode: str
    reranked: bool
    results: list[EvidenceChunk]
    matched_chunks: int                # chunks that passed the metadata filters
    matched_documents: int
    candidates: dict                   # number of hits per retriever / fused / reranked
    timings_ms: dict
    warnings: list[str]
    index_info: dict

    def to_dict(self) -> dict:
        d = asdict(self)
        d["results"] = [r.to_dict() for r in self.results]
        return d


class FinGroundRetriever:
    """Loads the index once; thread-safe for concurrent `search` calls (read-only state)."""

    def __init__(self, settings: Optional[Settings] = None, index_dir: Optional[Path] = None):
        self.settings = settings or get_settings()
        self.index = CorpusIndex.load(Path(index_dir) if index_dir else self.settings.index_dir)
        # refuse a data bundle from another release; allow (and log) locally rebuilt indexes
        self.data_source = check_installed_index(self.index.directory, self.index.info)
        if self.index.info["embed_model"] != self.settings.embed_model:
            log.warning("index was built with %s; using it for queries instead of %s",
                        self.index.info["embed_model"], self.settings.embed_model)
        self.embedder = Embedder(self.index.info["embed_model"], self.index.info["embed_query_instruction"])
        self.filters = FilterIndex(self.index.chunks)
        self._reranker: Optional[CrossEncoderReranker] = None
        self._lock = threading.Lock()
        self._row = {c["chunk_id"]: i for i, c in enumerate(self.index.chunks)}

    @property
    def reranker(self) -> CrossEncoderReranker:
        with self._lock:
            if self._reranker is None:
                self._reranker = CrossEncoderReranker(self.settings.rerank_model, self.settings.rerank_max_length,
                                                      self.settings.rerank_batch_size)
        return self._reranker

    # ------------------------------------------------------------------ helpers
    def _local_path(self, rel: str) -> Optional[str]:
        p = self.settings.data_root / rel
        return str(p) if p.exists() else None

    def _evidence(self, row: int, rank: int, score: float, scores: dict) -> EvidenceChunk:
        c = self.index.chunks[row]
        return EvidenceChunk(
            rank=rank, score=round(float(score), 6), chunk_id=c["chunk_id"], document_id=c["document_id"],
            text=c["text"], chunk_type=c["chunk_type"], company=c["company"], filing_type=c["filing_type"],
            fiscal_year=c["fiscal_year"], fiscal_period=c["fiscal_period"], period_end_date=c["period_end_date"],
            dataset=c["dataset"], section=c["section"], subsection=c["subsection"], locator=c["locator"],
            page_start=c["page_start"], page_end=c["page_end"], printed_page_label=c["printed_page_start"],
            html_segment=c["html_segment_start"], table_units=c.get("table_units"),
            source_relpath=c["source_path"], source_path=self._local_path(c["source_path"]),
            source_url=c["source_url"],
            original_doc_link=c["original_doc_link"], accession_number=c["accession_number"], cik=c["cik"],
            retrieval_scores={k: (round(v, 6) if isinstance(v, float) else v) for k, v in scores.items()})

    @staticmethod
    def _validate(question: Any, top_k: Any, mode: Any) -> None:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= MAX_TOP_K:
            raise ValueError(f"top_k must be an int in [1, {MAX_TOP_K}], got {top_k!r}")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")

    # ------------------------------------------------------------------ public
    def search(self, question: str, company=None, fiscal_year=None, filing_type=None, top_k: int = 5,
               mode: str = "hybrid", rerank: bool = True, dataset=None, document_id=None,
               candidate_pool: Optional[int] = None, rerank_pool: Optional[int] = None) -> RetrievalResponse:
        self._validate(question, top_k, mode)
        t0 = time.perf_counter()
        warnings: list[str] = []
        f = Filters(company, fiscal_year, filing_type, dataset, document_id)
        mask = self.filters.mask(f, warnings)            # raises ValueError on invalid values
        matched = int(mask.sum())
        n_docs = len(set(self.filters.document_id[mask])) if matched else 0
        pool = max(top_k, candidate_pool or self.settings.candidate_pool)
        timings, cands, info = {"filter": (time.perf_counter() - t0) * 1000}, {}, self.index.info
        if matched == 0:
            warnings.append("no chunks match the filters; returning no results")
            return RetrievalResponse(question, f.as_dict(), mode, False, [], 0, 0, cands,
                                     {k: round(v, 1) for k, v in timings.items()}, warnings,
                                     _brief(info) | {"data_source": self.data_source})
        rankings: dict[str, list[tuple[int, float]]] = {}
        if mode in ("hybrid", "bm25"):
            t = time.perf_counter()
            rankings["bm25"] = bm25_search(self.index, question, mask, pool)
            timings["bm25"] = (time.perf_counter() - t) * 1000
        if mode in ("hybrid", "vector"):
            t = time.perf_counter()
            qv = self.embedder.embed_query(question)
            rankings["vector"] = vector_search(self.index, qv, mask, pool)
            timings["vector"] = (time.perf_counter() - t) * 1000
        cands = {k: len(v) for k, v in rankings.items()}
        per_row: dict[int, dict] = {}
        for name, hits in rankings.items():
            for rank, (row, sc) in enumerate(hits, 1):
                per_row.setdefault(row, {})[f"{name}_rank"] = rank
                per_row[row][f"{name}_score"] = sc
        if mode == "hybrid":
            ordered = rrf_fuse(rankings, k=self.settings.rrf_k)
            for row, sc in ordered:
                per_row[row]["rrf_score"] = sc
        else:
            ordered = rankings[mode]
        cands["fused"] = len(ordered)
        if not ordered:
            warnings.append("no retriever returned a match for this question within the filters")
        reranked = False
        if rerank and ordered:
            t = time.perf_counter()
            head = ordered[: max(top_k, rerank_pool or self.settings.rerank_pool)]
            texts = [self.index.chunks[r]["context_header"] + "\n" + self.index.chunks[r]["text"] for r, _ in head]
            rs = self.reranker.score(question, texts)
            for pos, ((row, _), s) in enumerate(zip(head, rs), 1):
                per_row[row]["pre_rerank_rank"] = pos
                per_row[row]["rerank_score"] = s
            ordered = sorted(((row, s) for (row, _), s in zip(head, rs)), key=lambda x: (-x[1], x[0]))
            cands["reranked"] = len(head)
            timings["rerank"] = (time.perf_counter() - t) * 1000
            reranked = True
        results = [self._evidence(row, i, sc, per_row.get(row, {}))
                   for i, (row, sc) in enumerate(ordered[:top_k], 1)]
        timings["total"] = (time.perf_counter() - t0) * 1000
        return RetrievalResponse(question, f.as_dict(), mode, reranked, results, matched, n_docs, cands,
                                 {k: round(v, 1) for k, v in timings.items()}, warnings,
                                     _brief(info) | {"data_source": self.data_source})

    def retrieve(self, question: str, company=None, fiscal_year=None, filing_type=None, top_k: int = 5,
                 **kwargs) -> list[EvidenceChunk]:
        return self.search(question, company, fiscal_year, filing_type, top_k, **kwargs).results

    def get_chunk(self, chunk_id: str) -> Optional[EvidenceChunk]:
        row = self._row.get(chunk_id)
        return None if row is None else self._evidence(row, 0, 0.0, {})

    def get_neighbors(self, chunk_id: str, window: int = 1) -> list[EvidenceChunk]:
        """The chunk and up to `window` chunks before/after it in the same document (reading order)."""
        row = self._row.get(chunk_id)
        if row is None:
            return []
        doc = self.index.chunks[row]["document_id"]
        rows = [r for r in range(row - window, row + window + 1)
                if 0 <= r < len(self.index.chunks) and self.index.chunks[r]["document_id"] == doc]
        return [self._evidence(r, 0, 0.0, {}) for r in rows]

    def list_documents(self) -> list[dict]:
        seen: dict[str, dict] = {}
        for c in self.index.chunks:
            d = seen.setdefault(c["document_id"], {k: c[k] for k in (
                "document_id", "dataset", "company", "ticker", "filing_type", "fiscal_year", "fiscal_period",
                "period_end_date", "accession_number", "source_path")} | {"chunks": 0})
            d["chunks"] += 1
        return list(seen.values())


def _brief(info: dict) -> dict:
    return {k: info.get(k) for k in ("index_name", "embed_model", "embed_model_revision", "num_chunks",
                                      "num_documents", "corpus_fingerprint")}


_default: Optional[FinGroundRetriever] = None
_default_lock = threading.Lock()


def get_retriever() -> FinGroundRetriever:
    """Process-wide retriever on the default index (loaded on first use)."""
    global _default
    with _default_lock:
        if _default is None:
            _default = FinGroundRetriever()
    return _default


def retrieve(question: str, company=None, fiscal_year=None, filing_type=None, top_k: int = 5,
             **kwargs) -> list[EvidenceChunk]:
    """Retrieve evidence chunks.

    Args:
        question: natural-language question (non-empty).
        company: company name or ticker ("NVIDIA", "NVDA", "Procter & Gamble"); list allowed.
        fiscal_year: company fiscal year as int (e.g. 2023); list allowed.
        filing_type: "10-K" | "10-Q" | "8-K" | "EARNINGS" (case/hyphen-insensitive); list allowed.
        top_k: number of chunks to return, 1..50.
        **kwargs: mode="hybrid"|"bm25"|"vector", rerank=True|False, dataset="sec_edgar"|"financebench",
                  document_id=..., candidate_pool=..., rerank_pool=...
    Returns:
        list[EvidenceChunk], best first; [] when nothing matches the filters.
    Raises:
        ValueError for invalid arguments; IndexNotFoundError if the index has not been built.
    """
    return get_retriever().retrieve(question, company, fiscal_year, filing_type, top_k, **kwargs)
