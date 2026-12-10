# FinGround Phase 2 retrieval module: build and test report

- Date: 2026-12-04. Environment: Windows 11, i7-13700H (14 cores, no NVIDIA GPU), 16 GB RAM, Python
  3.12.13 (uv venv).
- Data: the separate `FinGround_data` folder, read-only. The SHA-256 of all 144 manifest files was checked
  again at the end of this phase: 0 changed.
- The earlier course RAG project (`RAG-cy`) was read only and not modified.

## 1. Review of the earlier RAG project

| Problem | Location | What we did |
|---|---|---|
| `HybridRetriever` did not fuse anything: it called only `VectorRetriever`, then LLM reranking; `BM25Retriever` was never called | `src/retrieval.py`, lines 286–338 | New implementation: BM25 and vector search each take the top 50 on the same filtered set, fused with RRF |
| The DashScope reranking branch returned `relevance_score = 0.0` for every chunk (the model reply was never parsed), so the final order was just vector distance; the hybrid score also weighted similarity as if it were a distance | `src/reranking.py`, lines 82–96, 122–140, 170 | A local cross-encoder instead; configurable and optional |
| BM25 tokenised with `str.split()`: case-sensitive, punctuation glued to words, `1,577` not matching `1577`; one pickle per report | `src/ingestion.py`, line 25 | Finance-aware tokeniser and one sparse BM25 over the whole corpus, stored as npz/json |
| Filtering only by exact company name; no year or filing-type filter | `src/retrieval.py` | Filters by company (name, ticker or prefix), fiscal year, filing type, dataset and document ID |
| Hard-coded credentials: a MinerU JWT in `src/pdf_mineru.py`, OpenAI, Gemini and Jina keys in two `env` files, and `api_requests.py` printing a DashScope key | as listed | **Nothing copied into this project.** The new module needs no keys. Those exposed keys should be rotated, and those files must not be pushed to GitHub |

Reuse and licensing (RAG-Challenge-2, MIT, Copyright (c) 2025 IlyaRice) are described in
[../NOTICE.md](../NOTICE.md). No code was copied verbatim; reused design ideas were rewritten.

## 2. What was built

| Task | Implementation | Files |
|---|---|---|
| A. Parsing | PDF: layout reconstruction with PyMuPDF (line clustering, column recovery by clustering right edges of numbers, header and unit detection, removal of running headers, footers and contents pages, Item sections, **physical and printed page numbers kept apart**, encrypted PDFs supported). HTML: hidden XBRL removed, split into segments at page breaks with printed page numbers read, EDGAR's split `$`/`(`/`)`/`%` cells merged, contents tables skipped. Failures are logged to `data/parse_log.jsonl` with error type and reason | `finground_rag/parsing/*.py`, `corpus.py` |
| B. Chunking | Section- and paragraph-aware chunks (at most 480 tokens in the embedding model's tokeniser); PDF chunks avoid crossing pages; tables split by whole rows with title, units and column headers repeated in each piece; overlong paragraphs split by sentence, and unpunctuated runs by 80-word windows; 30 metadata fields per chunk | `chunking.py` |
| C. Embedding + FAISS | `BAAI/bge-small-en-v1.5` (revision `5c38ec7c…`, 384 dimensions, normalised, BGE query instruction); `IndexFlatIP`; content-hash cache; corpus fingerprint decides whether to rebuild; written to a temporary folder and swapped in atomically; consistency of chunks, FAISS, BM25 and fingerprint checked on load | `embedding.py`, `index_store.py` |
| D. Hybrid retrieval | Metadata filter, then BM25 top 50 and FAISS top 50 (exact search inside the filtered set with `IDSelectorBatch`), then RRF: `Σ 1/(60 + rank)`, ranks only; ties broken by row order so results are deterministic | `bm25.py`, `retrieval.py` |
| E. Reranking | Cross-encoder reranking of the top 30 fused results; model, batch size and candidate pool configurable; `rerank=False` turns it off | `reranking.py` |
| Interface | `retrieve()` / `FinGroundRetriever.search()` returning `EvidenceChunk` / `RetrievalResponse` (JSON-serialisable), plus `get_chunk`, `get_neighbors`, `list_documents` | `api.py` |

Problems found and fixed while running:
- FAISS's C interface could not open non-ASCII paths; the index is now serialised and written by Python.
- Security rows and year header rows were misread as data rows.
- Table titles inherited the previous page's subsection heading.
- Contents-page dot leaders produced chunks of 3,000+ tokens.
- Page numbers printed after the last body line (outside the footer area) were missed; after the fix,
  PDF chunks with a printed page number rose from 11,854 to 37,558.
- Bold headings ran into the body text ("ActivitiesNet").
- Chunking repeated tokenisation in O(n²).

## 3. Results (four separate questions)

### 3.1 Does the code run?
- Dependencies install and import: torch 2.15.0+cpu, sentence-transformers 6.3.0, faiss-cpu 1.16.0,
  PyMuPDF, beautifulsoup4/lxml, scipy, pytest.
- Automated tests: **45 passed, 0 failed** (`python -m pytest -q` on the final index, about 55 s).

### 3.2 Were the documents parsed?

| Dataset | Documents | Parsed | Failed | Pages / segments | Chunks (text / table) | Median / max tokens | With section | With printed page | Tables with units |
|---|---|---|---|---|---|---|---|---|---|
| SEC EDGAR (development) | 14 | 14 | 0 | 1,305 HTML segments (926 with a printed page number) | 5,505 (4,078 / 1,427) | 226 / 476 | 5,386 | 3,536 | 1,037 / 1,427 |
| FinanceBench PDFs | 84 | 84 | 0 | 12,013 pages (11,805 with text, 74 empty, 134 contents pages skipped) | 48,173 (41,550 / 6,623) | 198 / 476 | 44,171 | 37,558 | 5,205 / 6,623 |
| Total | **98** | **98** | **0** | | **53,678** | | | | |

Removed: 13,731 header and footer lines from PDFs and 2,031 items from HTML; 51 contents tables skipped.
Parsing and chunking all 98 documents takes about 120 s. All 39 permission-encrypted PDFs, including the
AES-encrypted ADOBE_2022_10K, parsed successfully. Spot check: the reconstructed Boeing 2022 cash flow
statement (PDF page 59, printed page 56) matches Docling's output line by line, including the positions
of empty cells.

### 3.3 Was the index built?

| Index | Content | Chunks | Documents | Files |
|---|---|---|---|---|
| `data/index/finground_main` | SEC development set + FinanceBench PDFs | 53,678 | 98 | faiss.index 78.6 MB, chunks.jsonl 118.7 MB, BM25 18.7 MB (67,729-term vocabulary) |
| `data/index/finground_sec_dev` | SEC development set only | 5,505 | 14 | same structure |

- First full embedding: about 80 minutes (CPU, 6 threads, about 14–17 chunks per second). One run ran
  out of memory because an evaluation was running at the same time; it resumed from the cache. After the
  parsing fixes, only the 2,881 changed chunks were re-embedded, in 238 s.
- Persistence: every build is reloaded and checked (chunks = FAISS ntotal = BM25 rows = info, matching
  corpus fingerprint). A separate process reloading the index returns identical results and scores
  (test `test_reload_gives_identical_results`).
- Idempotence: running `build_index.py` again on an unchanged corpus reports `skipped_unchanged` (3 s);
  `--force` rebuilds without duplicating vectors (test `test_build_is_idempotent`).
- Corruption detection: deleting one line of chunks.jsonl raises `IndexCorruptError` on load; an empty
  folder raises `IndexNotFoundError`.

### 3.4 Does retrieval return relevant evidence? (SEC development set, 20 questions)

`config/dev_queries_sec.json` holds 20 questions covering only the SEC development filings. We wrote them
during development, and `scripts/check_dev_queries.py` confirmed that each question's expected evidence
string appears in its filing (20/20). A hit must come from the expected document and contain the expected
string.

| Setting | Configuration | hit@1 | hit@5 | MRR@10 | doc@5 | Median latency |
|---|---|---|---|---|---|---|
| Filtered | BM25 | 0.35 | 0.75 | 0.513 | 1.00 | 3 ms |
| Filtered | Vector | 0.55 | 0.85 | 0.671 | 1.00 | 15 ms |
| Filtered | Hybrid (RRF) | 0.55 | 0.90 | 0.686 | 1.00 | 17 ms |
| Filtered | Hybrid + bge-reranker-base (default) | **0.60** | **0.95** | **0.706** | 1.00 | 7.3 s |
| Filtered | Hybrid + MiniLM-L6 | 0.45 | 0.95 | 0.623 | 1.00 | 1.1 s |
| Whole corpus (no filters) | BM25 | 0.30 | 0.70 | 0.459 | 0.95 | 9 ms |
| Whole corpus | Vector | 0.55 | 0.85 | 0.669 | 1.00 | 44 ms |
| Whole corpus | Hybrid | 0.55 | 0.85 | 0.672 | 0.95 | 55 ms |
| Whole corpus | Hybrid + bge-reranker-base | **0.60** | **0.95** | **0.702** | 1.00 | 7.0 s |
| Whole corpus | Hybrid + MiniLM-L6 | 0.45 | 0.90 | 0.622 | 1.00 | 1.1 s |

Conclusions (with only 20 questions, each is worth 0.05, so these are rough):
- Hybrid retrieval's hit@5 is never below a single retriever's.
- bge-reranker-base is the only configuration that beats no reranking on all three measures, so it is the
  default. It lifted some narrative answers to first place: BAC total deposits (dev18) from 7th to 1st,
  dev02 from 6th to 1st.
- Both rerankers push some financial statement tables below narrative text: BAC net income (dev08) fell
  from 1st to 4th (bge) and 5th (MiniLM); dev13 from 3rd to 5th. MiniLM drops more, with hit@1 at 0.45.
- bge-reranker-base ran out of memory on this machine at batch size 16; it is fixed at 4.
- NVIDIA total revenue (dev01) reaches only 3rd to 5th place in every configuration: the income statement
  table ranks below segment revenue text.
- Per-question ranks are in `reports/dev_retrieval_eval.json`.

Real query examples (method, evidence, source, rank and score) are in
[retrieval_examples.md](retrieval_examples.md). Top results with the default configuration:

| Query (filters) | Top evidence | Source |
|---|---|---|
| Caterpillar Q2 2024 total sales and revenues (CAT, 2024, 10-Q) | "Total sales and revenues for the second quarter of 2024 were $16.689 billion…" | `sec_CAT_10-Q_2024-06-30`, HTML segments 46–47 (printed pages 46–47), Item 2 |
| Boeing 2022 operating cash flow (Boeing, 2022, financebench) | "Net cash provided by operating activities was $3.5 billion during 2022…"; the cash flow statement is also in the top 3 | `fb_BOEING_2022_10K`, PDF page 42 (printed page 40), Item 7 |
| PepsiCo Q1 2023 organic revenue growth (PepsiCo, EARNINGS) | Page 1 text; second is the table with "Organic revenue growth 14.3%" | `fb_PEPSICO_2023Q1_EARNINGS`, PDF page 1 |
| Home Depot store count (no filters, all 53,678 chunks) | The top 3 all come from `sec_HD_10-K_2024-01-28` | Item 1 / Item 2 / Item 7 |
| NVIDIA FY2024 total revenue (NVIDIA, 2024, 10-K) | The top 3 are segment revenue text; total revenue of $60,922M in the income statement ranks 3rd to 5th | `sec_NVDA_10-K_2024-01-28` |

The two FinanceBench-corpus examples use our own queries, **not** FinanceBench questions. This phase did
not read FinanceBench questions, answers or evidence, and did not measure retrieval on them (that was
reserved for the final test).

### 3.5 Test coverage (all 45 passed)

| Area | Tests |
|---|---|
| BM25 / fusion | Tokeniser normalisation; scores equal to `rank_bm25.BM25Okapi` (relative error 1e-9); zero score with no shared term; identical after save and reload; RRF uses ranks only; deterministic ties |
| Parsing / chunking | Only filings registered (98); name normalisation; AES-encrypted PDF; physical page 59 / printed page 56 / Item 8 / empty-cell positions; HTML does not invent page numbers and strips XBRL; corrupted PDF raises; missing file or SHA-256 mismatch logged with no chunk written; token cap, metadata, repeated table headers, contiguous table rows |
| Index | The three parts agree; identical results after reload; missing index; corrupted index; idempotent build |
| Interface | Structured, JSON-serialisable results in 4 modes (bm25 / vector / hybrid / hybrid + rerank); hybrid records both ranks; company / year / type / dataset filters; unknown company or year returns empty with a warning; BM25 with no match; 12 kinds of invalid argument raise `ValueError`; metadata matches the manifest field by field; the same query 3 times gives the same result; `get_chunk` / `get_neighbors` |
| Data isolation | The source code does not reference FinanceBench question or evidence files; the index contains only filings, no FinQA |

## 4. Open limitations (at the end of this phase)

1. Only 20 development questions, written during development, which may not reflect how real users ask.
   The default reranker should be rechecked on a larger development set.
2. Financial statement tables rank weakly: for "total revenue" or "net income", income statement table
   chunks often rank below narrative text (NVIDIA total revenue; BAC net income from 1st to 4th after
   reranking). Possible fixes: row-label summaries on table chunks, or fine-tuning the embedding model on
   FinQA training data.
3. Reranking latency: the default bge-reranker-base takes about 7 s per query on CPU and needs about 1–2 GB
   of memory (batch size 16 ran out of memory). For interactive use, MiniLM (about 1 s) or no reranking.
4. PDF parsing is heuristic:
   - no OCR, so 74 pages without text were skipped;
   - no special handling of multi-column layouts (this corpus is mostly single-column SEC filings);
   - complex multi-level table headers keep only their last two rows;
   - 8-Ks and earnings releases have no Item structure, so `section` is empty;
   - 15 PDFs (mostly 8-Ks and earnings releases) have no detectable printed page numbers.
5. Section labels follow each filing's own structure: NVIDIA's financial statements sit under "Item 15",
   and BAC's Item 7 heading contains the words "Table of Contents".
6. FinanceBench documents have no ticker in the manifest, so company filters need the name (`"Walmart"`,
   not `"WMT"`).
7. The index contains only the 84 FinanceBench PDFs cited by the 150 questions, not all 368 in its
   repository.
8. Retrieval quality on FinanceBench was not measured in this phase; by protocol it is measured once, after
   the system is frozen (see [heldout_retrieval](heldout_retrieval/FINANCEBENCH_RETRIEVAL.md)).
9. The first run downloads the models from Hugging Face (about 1.3 GB); the Docker image downloads them at
   build time. `.gitignore` excludes data, indexes, caches, virtual environments and `.env`.

## 5. Integration with the next phase

- Answer generation, calculation and checks: call `retrieve()` for evidence and use `text`, `table_units`,
  `locator` and `chunk_id` as described in [docs/retrieval_api.md](../docs/retrieval_api.md).
- FastAPI: call `get_retriever()` once at start-up; the `/retrieve` endpoint returns
  `RetrievalResponse.to_dict()` directly.
- Evaluation: page-level Recall@5 and MRR use `document_id` + `page_start - 1` (FinanceBench pages are
  zero-based); ablations use the `mode` and `rerank` parameters.
- Embedding fine-tuning: after fine-tuning on FinQA training data, set `FINGROUND_EMBED_MODEL` and a new
  `FINGROUND_INDEX_NAME` and rerun `build_index.py` (parsed and chunked data can be reused). Exclude the
  17 training samples from the same company and year as test documents, as the Phase 1 report notes.
