# FinGround retrieval module: data, rebuild and design notes

The README covers installation, Docker and the API. This page covers how the retrieval data is installed,
published and rebuilt, and why the retrieval pipeline is designed the way it is. The calling interface is
described in [retrieval_api.md](retrieval_api.md).

## 1. Installing the prebuilt index

The prebuilt index (53,678 chunks from 98 filings) is not in Git. It is a versioned bundle installed by
`scripts/setup_data.py`, which:

1. reads the data version pinned in the code (`finground_rag/resources/data_release.json`);
2. checks whether `data/index/finground_main` already holds that version, and skips the download if so;
3. downloads the bundle, with retries and resumed downloads;
4. verifies the archive's SHA-256, extracts it with path-traversal protection, and verifies the SHA-256 of
   every file;
5. loads the index and checks the corpus fingerprint.

If the folder holds another version or a locally built index, the script refuses to overwrite it (exit
code 2) unless `--force` is given; the old folder is kept as a backup. Queries never re-parse filings or
re-embed text.

The bundle v1.0.0 is published as a
[GitHub Release](https://github.com/dingyueyang-source/FinGround/releases/tag/data-v1.0.0), and
`setup_data.py` downloads it from there. Alternatives, with the same SHA-256 checks:
- a mirror: `python scripts/setup_data.py --url <URL>`, or the environment variable `FINGROUND_DATA_URL`;
- a local file: `python scripts/setup_data.py --archive <path>/finground_index-v1.0.0.tar.gz`.

The first query downloads the models from Hugging Face: bge-small (about 130 MB) and the default reranker
bge-reranker-base (about 1.1 GB). `--prefetch-models` downloads them in advance; afterwards
`HF_HUB_OFFLINE=1` allows offline use. `python scripts/setup_data.py --verify-only` re-hashes the installed
files without changing anything. Optional environment variables (see `.env.example`):
`FINGROUND_WORK_DIR` (data folder), `FINGROUND_RERANK_MODEL`, and `FINGROUND_DATA_TOKEN` (token for a
private mirror; never logged).

## 2. Publishing a bundle (maintainers)

1. Package without re-parsing or re-embedding; packaging the same index twice gives byte-identical files:
   `python scripts/package_data.py --version 1.0.0` writes `dist/finground_index-v1.0.0.tar.gz` and its
   `.sha256`, and updates `finground_rag/resources/data_release.json`.
2. Host it, preferably as a **GitHub Release** (2 GB per file; this bundle is 113 MB; a tag pins the
   version):
   `gh release create data-v1.0.0 dist/finground_index-v1.0.0.tar.gz dist/finground_index-v1.0.0.tar.gz.sha256 --repo dingyueyang-source/FinGround --title "FinGround index data v1.0.0" --notes-file DATA_LICENSE.md`.
   A Hugging Face dataset repository also works (with `FINGROUND_DATA_TOKEN` when private or gated).
3. Record the URL:
   `python scripts/package_data.py --version 1.0.0 --url https://github.com/dingyueyang-source/FinGround/releases/download/data-v1.0.0/finground_index-v1.0.0.tar.gz`
   leaves the file unchanged and updates only the manifest's `urls`; commit `data_release.json`.
4. License: the bundle is distributed under CC BY-NC 4.0 (derived from FinanceBench); see
   [DATA_LICENSE.md](../DATA_LICENSE.md).

## 3. Full rebuild from the official sources (optional)

1. Download the raw data (FinanceBench at a pinned commit, and SEC EDGAR); see
   [data_pipeline/README.md](../data_pipeline/README.md):
   - `python -I data_pipeline/scripts/download_financebench.py`
   - `SEC_USER_AGENT="Your Name you@example.edu" python -I data_pipeline/scripts/download_sec_edgar.py`
   - `python -I data_pipeline/scripts/build_manifest.py`
2. `python -I scripts/parse_documents.py` parses and chunks the 98 filings in about 2 minutes. Results and
   errors go to `data/parse_log.jsonl`; failures are never skipped silently.
3. `python -I scripts/build_index.py` embeds the chunks and builds the FAISS and BM25 indexes, about 80
   minutes on CPU. Vectors are cached by content hash, so an unchanged corpus is skipped. On Windows,
   `powershell -ExecutionPolicy Bypass -File scripts\build_all.ps1` runs everything.

The raw data folder is `FINGROUND_DATA_DIR`, else a sibling `../FinGround_data` if it exists, else
`data/source_data`. A rebuild matches the released bundle (a spot check of 3 filings, 1,284 chunks, was
identical chunk for chunk) and gives the same corpus fingerprint.

## 4. Architecture and design choices

```
manifest.csv ──────► documents.py           all metadata comes from the manifest
FinanceBench PDFs ─► parsing/pdf_parser.py  PyMuPDF layout reconstruction: aligned table columns, headers,
                                            footers and contents pages removed, Item sections, physical and
                                            printed page numbers kept apart
SEC 10-K/10-Q HTML ► parsing/html_parser.py hidden XBRL removed, printed page per page segment, split
                                            $ ( ) % cells merged
                  ▼ chunking.py             section/paragraph chunks (≤ 480 tokens); tables split by whole
                                            rows with headers and units repeated in every piece
                  ▼ index_store.py          FAISS IndexFlatIP (bge-small-en-v1.5, 384 dims) + sparse BM25,
                                            rows aligned one to one, checked on load
                  ▼ retrieval.py            metadata filter → BM25 top 50 + vector top 50 → RRF (k = 60)
                  ▼ reranking.py            cross-encoder (bge-reranker-base) over the fused top 30 (optional)
                  ▼ api.py                  retrieve() / FinGroundRetriever.search() → EvidenceChunk
```

| Stage | Choice | Why |
|---|---|---|
| PDF parsing | PyMuPDF + our own layout reconstruction | Docling, used in the earlier course project, measured 3.3 s per page on CPU (about 11 hours for 12,013 pages); PyMuPDF takes about 2 ms per page. Our reconstruction of Boeing's 2022 cash flow statement matches Docling line by line |
| Embedding | `BAAI/bge-small-en-v1.5` (384 dims, local) | Strong English retrieval; the whole corpus embeds in about 80 minutes on CPU; BGE query instruction; normalised vectors so inner product equals cosine similarity |
| BM25 | Okapi BM25 on a sparse matrix (k1 = 1.5, b = 0.75) | Same formula as `rank_bm25` (verified by a test); a whole-corpus query takes milliseconds; tokeniser adapted to financial text |
| Fusion | Reciprocal rank fusion, k = 60 | Uses ranks only, so BM25 scores and cosine similarities are never added together |
| Reranking | `BAAI/bge-reranker-base` (batch size 4, configurable) | On the 20 SEC development questions it was the only option better than no reranking on hit@1, hit@5 and MRR; the cost is about 7 s per query on CPU. Faster: MiniLM (about 1 s) or `rerank=False` (20–60 ms) |

## 5. Tests and scripts

`python -m pytest -q` runs the test suite. In a fresh clone (after `setup_data.py`, without raw filings),
the parsing and rebuild tests that need raw filings or parsing output are skipped automatically. Reranking
tests use the small MiniLM model, to avoid downloading 1.1 GB for tests.

Other scripts:
- `scripts/run_examples.py`: real query examples, written to `reports/retrieval_examples.md`;
- `scripts/run_dev_eval.py`: compares the modes on the 20 SEC development questions;
- `scripts/check_dev_queries.py`: checks that each development question's expected evidence is in its filing;
- `scripts/inspect_chunks.py`: prints chunk statistics and samples.

## 6. Keeping the test set out

- The index contains filings only (SEC development set + FinanceBench PDFs), **no FinQA**.
- The retrieval, answer and API code never read FinanceBench questions, answers or evidence;
  `tests/test_leakage_guards.py` and `tests/test_integration_inputs.py` scan the source to enforce this.
- Packaging checks that the bundle contains no label fields.
- `data_pipeline/scripts/download_financebench.py` stores the test questions in the raw data folder's
  `splits/test_final`, for the final evaluation only; retrieval never reads them.
