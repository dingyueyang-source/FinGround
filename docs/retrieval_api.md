# FinGround retrieval module: developer guide (handoff to Linyi and Yueyang)

The retrieval module handles **parsing → chunking → hybrid retrieval → reranking** and returns evidence
chunks with their sources. The answer module, the API and the evaluation call `retrieve()`; they do not
need to know how FAISS or BM25 work inside.

## 0. Setup (once per machine)

Clone the repository and install the dependencies as the README says, then run
`python scripts/setup_data.py` to download and verify the prebuilt index (no re-embedding needed). If your
application lives in another folder or virtual environment, run `pip install -e .` in this repository and
set `FINGROUND_WORK_DIR=<this repository>/data` (or set `FINGROUND_WORK_DIR` first and run
`setup_data.py` to install the index elsewhere).

## 1. One call

```python
from finground_rag import retrieve

chunks = retrieve("What were Caterpillar's total sales and revenues in Q2 2024?",
                  company="Caterpillar", fiscal_year=2024, filing_type="10-Q", top_k=5)
for c in chunks:
    print(c.rank, c.company, c.filing_type, c.fiscal_year, c.locator)
    print(c.text)
```

The first call loads the index and models (about 10–20 s). After that, each query (measured on a CPU
without a GPU) takes about 20–60 ms with `rerank=False`; about 7 s with the default reranker
(bge-reranker-base, 30 candidates); and about 1 s with
`FINGROUND_RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2`. For interactive demos, use MiniLM or turn
reranking off; for evaluation, use the default.

## 2. Parameters

| Parameter | Type | Meaning |
|---|---|---|
| `question` | `str` | A non-empty question |
| `company` | `str \| list[str] \| None` | Company name or ticker: `"NVIDIA"`, `"NVDA"`, `"Procter & Gamble"`, `"3M"`. Case, punctuation and Inc/Corp suffixes are ignored |
| `fiscal_year` | `int \| list[int] \| None` | **The company's own fiscal year** (see section 5) |
| `filing_type` | `str \| list \| None` | `"10-K"`, `"10-Q"`, `"8-K"`, `"EARNINGS"` (`10k` or `10K` also work) |
| `top_k` | `int` | 1–50, default 5 |
| `mode` | `"hybrid" \| "bm25" \| "vector"` | Default hybrid (BM25 + vectors, fused with RRF) |
| `rerank` | `bool` | Default True (cross-encoder reranking); set False for ablations |
| `dataset` | `"sec_edgar" \| "financebench" \| None` | Search only the development corpus or only the FinanceBench filings |
| `document_id` | `str \| list \| None` | Restrict to specific documents, e.g. `"fb_3M_2018_10K"` |

Returns `list[EvidenceChunk]`, most relevant first. When no document passes the filters it returns `[]`
(no error). Invalid arguments (empty question, `top_k=0`, `fiscal_year="FY23"`, unknown filing type, ...)
raise `ValueError`. A missing index raises `IndexNotFoundError` (with a hint to run
`python scripts/setup_data.py`); inconsistent index files raise `IndexCorruptError`; an installed bundle
whose version differs from the one pinned in the code raises `IndexVersionMismatchError` (run
`setup_data.py --force` to update).

For diagnostics (matches, candidates, timings, warnings):

```python
from finground_rag import get_retriever
resp = get_retriever().search(question, company="NVIDIA", top_k=5)
resp.results, resp.warnings, resp.matched_chunks, resp.candidates, resp.timings_ms
resp.to_dict()     # JSON-serialisable, ready to return from FastAPI
```

## 3. EvidenceChunk fields

| Field | Type | Meaning |
|---|---|---|
| `rank` | int | Position in this result list (from 1) |
| `score` | float | Ordering score: the cross-encoder score when reranked, else RRF / BM25 / cosine. **Not comparable across modes**; not a confidence |
| `chunk_id` | str | Stable ID `<document_id>::<index>`, for citations and de-duplication |
| `document_id` | str | Manifest document ID, e.g. `sec_NVDA_10-K_2024-01-28`, `fb_BOEING_2022_10K` |
| `text` | str | The evidence text. Tables have one row per line with cells joined by ` \| `; the first lines are usually `[Table] <title>`, `(units: ...)` and the column headers (years) |
| `chunk_type` | str | `"text"` or `"table"` |
| `company`, `filing_type`, `fiscal_year`, `fiscal_period`, `period_end_date` | | From the manifest |
| `section`, `subsection` | str/None | E.g. `Item 8. Financial Statements and Supplementary Data` / `Consolidated Statements of Cash Flows` |
| `locator` | str | A citation ready to show, e.g. `PDF page 59 (printed page 56); Item 8. ...` or `HTML page segment 52 (printed page 52); Item 15. ...` |
| `page_start`, `page_end` | int/None | **Physical PDF page, from 1** (None for HTML). FinanceBench's `evidence_page_num` starts at 0, so compare with `page_start - 1` |
| `printed_page_label` | str/None | The page number printed in the filing (can differ from the physical page: physical page 59 shows 56) |
| `html_segment` | int/None | Page-break segment index for SEC HTML (HTML has no fixed pages, so no page number is invented) |
| `table_units` | str/None | The table's units as printed, e.g. `(Dollars in millions)`, `(in millions, except per share data)`. The calculator must read it |
| `source_relpath` | str | The filing's path relative to the raw data folder, e.g. `documents/financebench_pdfs/3M_2018_10K.pdf` (same on every machine) |
| `source_path` | str/None | Absolute local path of the raw filing; set only when the raw filings exist on this machine (after running `data_pipeline/`), else None. Cite `source_url` instead |
| `source_url`, `original_doc_link` | str/None | Download URL; the SEC filing index page or FinanceBench's original link |
| `accession_number`, `cik` | str/None | Present for SEC documents and some FinanceBench documents |
| `retrieval_scores` | dict | `bm25_rank/bm25_score`, `vector_rank/vector_score`, `rrf_score`, `pre_rerank_rank`, `rerank_score` (where applicable) |

Other methods: `get_retriever().get_chunk(chunk_id)`, `get_neighbors(chunk_id, window=1)` (neighbouring
chunks for context, useful when a table spans chunks), and `list_documents()` (every indexed document with
its metadata, for drop-downs or checking company names).

## 4. Integration notes

- **Answer generation (Linyi):** put `text`, `locator` and `table_units` into the prompt and cite by `chunk_id`
  or `document_id` + `locator`. An empty `retrieve()` result, `resp.warnings`, or uniformly low rerank
  scores can signal insufficient evidence (set any threshold on the development set, never on
  FinanceBench).
- **Calculator:** a table row is `label | value 1 | value 2 ...`, in the column order of the header row;
  negative numbers may be written `(1,234)`; read `table_units` first.
- **Evaluation (Yueyang):**
  - Page-level Recall@5 / MRR on FinanceBench: `document_id == "fb_" + doc_name` and
    `page_start - 1 <= evidence_page_num <= page_end - 1`.
  - Ablations: `mode="bm25"`, `mode="vector"`, `mode="hybrid", rerank=False` and
    `mode="hybrid", rerank=True`, all with the same interface.
  - FinanceBench questions are run once, **after the system is frozen**; during development use
    `config/dev_queries_sec.json` and your own questions.
- **FastAPI:** call `get_retriever()` once at start-up and return `resp.to_dict()` as the response body.
  The retriever is read-only and safe to share across threads. See `app/main.py`.
- **Docker:** see the `Dockerfile`; the image installs the index and models at build time.

## 5. Caveats

1. **Fiscal years:** `fiscal_year` is the company's own fiscal year. Home Depot's year ending 2024-01-28
   is FY2023, while NVIDIA's year ending the same day is FY2024; NVIDIA's 10-Q for the quarter ending
   2024-07-28 is FY2025 Q2; P&G's 10-Q for the quarter ending 2023-12-31 is FY2024. A FinanceBench
   document's `fiscal_year` is its `doc_period`. When unsure, leave `fiscal_year` out or check
   `list_documents()`.
2. Company filters match the manifest name (case and suffixes ignored; tickers and whole-word prefixes
   such as `"Exxon"` also work). FinanceBench documents have no ticker in the manifest, so use the name
   (`"3M"`, `"Johnson & Johnson"`).
3. Do not edit files under `data/index/`; to rebuild, run `scripts/build_index.py` (an unchanged corpus is
   skipped, and nothing is added twice).
4. The index contains filings only (14 SEC development filings + 84 FinanceBench filings), **no FinQA**.
   FinQA calculation tests use the evidence that comes with each question.
