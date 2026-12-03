# data_pipeline — fetch the raw filings from official sources (full rebuild only)

Normal use does **not** need this folder: `python scripts/setup_data.py` downloads the prebuilt index.
Use it to reproduce the corpus and the index from scratch, or to open the original PDF/HTML files.

These scripts are copies of the Phase-1 data scripts (`FinGround_data/scripts`) with two changes:
the data folder is `FINGROUND_DATA_DIR` (default `data/source_data` in a fresh clone, see
`finground_rag/config.py`) and `build_manifest.py` skips datasets that were not downloaded.

| step | command | source | notes |
|---|---|---|---|
| 1 | `python -I data_pipeline/scripts/download_financebench.py` | github.com/patronus-ai/financebench (pinned commit) + Hugging Face card | 84 PDFs (158 MB); each verified by git blob SHA-1. Also downloads the 150 test questions into `splits/test_final` — the retrieval code never reads them |
| 2 | `python -I data_pipeline/scripts/download_sec_edgar.py` | sec.gov submissions API + Archives | **requires** `SEC_USER_AGENT="Your Name your_email@domain"` (SEC fair-access policy) |
| 3 | `python -I data_pipeline/scripts/download_finqa.py` | github.com/czyssrs/FinQA | optional for retrieval (FinQA is not indexed); needed for embedding fine-tuning |
| 4 | `python -I data_pipeline/scripts/build_manifest.py` | — | writes `manifest/manifest.csv` with SHA-256 of every file |
| 5 | `python -I scripts/parse_documents.py` | — | ~2 min for 98 filings |
| 6 | `python -I scripts/build_index.py` | — | ~80 min embedding on a laptop CPU |

The FinanceBench commit and the SEC accession numbers are pinned, so a rebuild yields byte-identical
filings; the parser is deterministic, so the chunks (and the corpus fingerprint) match the release.
`validate_data.py` is the Phase-1 quality/leakage report; it needs all three datasets.

Licenses: FinanceBench CC BY-NC 4.0, FinQA MIT, SEC EDGAR public records — see `../DATA_LICENSE.md`.
