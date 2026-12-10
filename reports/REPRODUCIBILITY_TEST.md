# Cross-machine reproducibility test (Phase 2.5)

- Date: 2026-12-04. Test machine: Windows 11, i7-13700H, 16 GB, no GPU.
- Data version `1.0.0`: bundle `finground_index-v1.0.0.tar.gz`, 113,032,987 bytes,
  SHA-256 `de5417c1f60445dd5cfdbf4dbbe0d851384921a5b02bad1e5409b674e5fb8602`.

> The report has two parts:
> - Sections 1–4: tests before release, against a **local mock release server** (`http://127.0.0.1:8765`).
> - Section 5: the same checks repeated against the **real public URL** after the bundle was published as
>   a GitHub Release.

## 1. Simulating a first-time setup

| Item | Setting |
|---|---|
| Code | The Git index exported with `git checkout-index` into a new temporary folder (the same 58 files a clone gives) |
| Python environment | A new venv (Python 3.12.13), `pip install -r requirements.txt` as the README says |
| Model cache | `HF_HOME` pointed at an empty folder, so the models were downloaded again from Hugging Face |
| Raw data | None: no `FinGround_data` next to the folder, and no index path from the development folder |
| Bundle | Available only from the mock release server |

## 2. Results

| Step | Result |
|---|---|
| `pip install -r requirements.txt` | Succeeded; installed versions match `requirements-lock.txt` |
| `setup_data.py --url <mock URL> --smoke-test --prefetch-models` | Succeeded in 53 s: download, archive SHA-256 correct, all 7 files verified, index loaded (53,678 chunks, 98 documents, bge-small-en-v1.5, 384 dimensions), both models downloaded, smoke query returned `sec_PG_10-K_2023-06-30` |
| `setup_data.py` again | 3 s: "already installed and complete; nothing to download" |
| `setup_data.py --verify-only` | OK |
| Any re-parsing or re-embedding | No: `data/` holds only `index/` and an empty `downloads/`; no `parsed/`, `chunks/` or `embed_cache/` |
| Loading the retriever | 12.7 s with models cached, `data_source = release:1.0.0`; about 2.6 GB of process memory with the default reranker loaded |
| Automated tests | **44 passed, 7 skipped.** The 7 skipped tests need the raw filings or parsing intermediates (parsing and rebuild tests) and say so; all 51 pass on the development machine |

### Real queries (default: hybrid retrieval + bge-reranker-base, top_k = 5)

| Question (filters) | Rank of the expected figure | Top evidence | Locator | Time |
|---|---|---|---|---|
| Caterpillar Q2 2024 total sales and revenues (Caterpillar, 2024, 10-Q) | 1 | "Total sales and revenues for the second quarter of 2024 were $16.689 billion…" | `sec_CAT_10-Q_2024-06-30`, HTML segments 46–47 (printed pages 46–47), Item 2 | 10.2 s (first query, includes model warm-up) |
| Boeing 2022 net cash from operating activities (Boeing, 2022) | 1 | "Net cash provided by operating activities was $3.5 billion during 2022…" | `fb_BOEING_2022_10K`, PDF page 42 (printed page 40), Item 7 | 5.3 s |
| Bank of America total deposits at the end of 2023 (BAC, 2023, 10-K) | 1 | The deposits paragraph (with the expected "1.92 trillion" or "1,923,141") | `sec_BAC_10-K_2023-12-31`, HTML segment 57, Item 7 | 6.4 s |
| NVIDIA Data Center revenue FY2024 (NVIDIA, 2024, 10-K) | 1 | "Data Center revenue for fiscal year 2024 was $47.5 billion…" | `sec_NVDA_10-K_2024-01-28`, HTML segment 36 (printed page 36), Item 7 | 4.9 s |
| PepsiCo Q1 2023 organic revenue growth (PepsiCo, EARNINGS) | 2 | Page 1 text; second is the table with "Organic revenue growth 14.3%" | `fb_PEPSICO_2023Q1_EARNINGS`, PDF page 1 | 4.9 s |

Every result carries the company, filing type, fiscal year, `document_id`, `locator`, `source_relpath` and
`source_url` (an SEC link, or a GitHub link at FinanceBench's pinned commit). Because the test machine
had no raw files, `source_path` was correctly `None`.

### Failure handling

| Scenario | Behaviour |
|---|---|
| Wrong URL (HTTP 404) | Exit code 1 within 2 s; a 404 is not retried; nothing installed |
| Server unreachable | Exit code 1 after 5 retries with exponential back-off (42 s); nothing installed |
| No download URL configured | Exit code 1, pointing to `--url`, `FINGROUND_DATA_URL` or `--archive` |
| Corrupted bundle on the server (1 byte flipped) | Exit code 1, "archive checksum mismatch"; nothing installed |
| Installed index missing `faiss.index` | Retrieval raises `IndexNotFoundError` and points to `setup_data.py`; `setup_data.py` exits with code 2 (no reuse, no mixing); `--force` reinstalls and keeps the old folder as `finground_main.backup-…` |
| Another version installed (marker changed to 0.9.0) | Retrieval raises `IndexVersionMismatchError`; `setup_data.py` exits with code 2; works again once the marker is restored |

Resumed downloads: the code sends an HTTP Range request for a `.part` file (GitHub Releases and Hugging
Face both support Range). The local mock server (Python `http.server`) does not, so only the "server
returns 200, download again in full" path was exercised; resuming was not tested live. The automated
tests in `tests/test_setup_data.py` cover install, skip, tamper detection, `--force`, wrong URLs,
corrupted bundles, HTTP download, 404 and version mismatch.

## 3. Rebuilding from the official sources (spot check)

- In an empty folder, `data_pipeline/scripts/download_financebench.py` downloaded the 84 PDFs from the
  pinned commit `cc39aeb4…` and verified each against its git blob SHA-1, in 25 s. `build_manifest.py`
  then ran, skipping FinQA and SEC, which had not been downloaded.
- `scripts/parse_documents.py` on 3 of the documents (Boeing 10-K, PepsiCo earnings release, and an
  AES-encrypted Adobe 10-K) rebuilt 1,284 chunks whose text, hashes and locators **all match the
  released bundle**.
- The full embedding run (about 80 minutes on CPU) was not repeated. The SEC download needs the runner's
  own `SEC_USER_AGENT` and was not run.

## 4. Reproducible packaging

- Running `scripts/package_data.py --version 1.0.0` twice on the same index produced byte-identical
  bundles (same SHA-256).
- Packaging checks that the bundle holds no FinanceBench label fields and no local paths or user names.

## 5. Verification after the public release (GitHub Release)

- Repository: <https://github.com/dingyueyang-source/FinGround> (public)
- Bundle: <https://github.com/dingyueyang-source/FinGround/releases/tag/data-v1.0.0>
  - assets `finground_index-v1.0.0.tar.gz` (113,032,987 bytes) and its `.sha256`
  - the download URL is set in `finground_rag/resources/data_release.json`

Method:
- `git clone` of the public repository into a new empty folder (commit `b151734`, 59 files, no `data/`);
- a new venv and `pip install -r requirements.txt` (112 s);
- `HF_HOME` pointed at an empty folder;
- `setup_data.py` run **without `--url`**, using only the manifest's address.

| Step | Result |
|---|---|
| `setup_data.py --smoke-test` | Succeeded in 24 s: download from the GitHub Release, archive SHA-256 correct, all 7 files verified, index loaded (53,678 chunks, 98 documents), smoke query passed |
| Run again | 3 s, "already installed and complete" |
| Any re-parsing or re-embedding | No (`data/` holds only `index/` and `downloads/`) |
| 5 real questions (default hybrid retrieval + bge-reranker-base) | The expected figure ranked first for Caterpillar, Boeing, BAC and NVIDIA, and second for PepsiCo. The first query took 36.2 s (including the first 1.1 GB download of the reranker), later queries about 5 s each; about 2.6 GB of process memory |
| `pytest` | 44 passed, 7 skipped (tests that need the raw filings) |
| Repository contents | Largest file 148 KB; no data, index, bundle, virtual environment, raw filings, earlier course projects or keys |
