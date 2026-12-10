# Data and licensing (prebuilt retrieval bundle)

The prebuilt retrieval bundle `finground_index-v<version>.tar.gz` is not stored in the Git history. It is
hosted separately as a GitHub Release and licensed as described below. Design ideas reused from
RAG-Challenge-2 are credited in [NOTICE.md](NOTICE.md). No open-source license has been chosen for this
repository's code yet.

## What the bundle contains

| File | Content | Source |
|---|---|---|
| `index/finground_main/chunks.jsonl` | Text and table chunks of 98 filings, with metadata (company, filing type, fiscal year, page or locator, source URL) | The 84 filing PDFs cited by FinanceBench and 14 SEC EDGAR 10-K/10-Q filings |
| `faiss.index` | 384-dimensional embeddings of the chunk text (BAAI/bge-small-en-v1.5) | Derived from the above |
| `bm25_weights.npz`, `bm25_vocab.json` | BM25 term weights and vocabulary | Derived from the above |
| `index_info.json`, `bundle_manifest.json` | Build parameters, model versions, SHA-256 of every file | This project |
| `documents.jsonl` | ID, company, period and official source link of each filing | This project |
| `ATTRIBUTION.md` | Sources and license notices | This project |

**Not included:**
- FinanceBench questions, answers, justifications or evidence annotations (the evaluation labels);
- FinQA;
- the original PDF and HTML filings (available from each chunk's `source_url`, or downloaded from the
  official sources with `data_pipeline/`);
- model weights, keys or personal information.

The packaging script `scripts/package_data.py` refuses to build a bundle that contains label fields or
local file paths.

## License assessment

| Source | License | Effect on the bundle |
|---|---|---|
| FinanceBench (Patronus AI) | CC BY-NC 4.0 (Hugging Face dataset card; the GitHub repository has no LICENSE file) | The bundle contains text derived from these 84 filings and is redistributed under CC BY-NC 4.0: **attribution, indication of changes, noncommercial use only**. A course project meets these conditions |
| The filings themselves | Company documents (10-K, 10-Q and 8-K filings are public SEC filings; earnings releases are published by the companies) | Publicly available, but copyright stays with each company. Sharing them as a noncommercial, attributed research index carries low risk; no commercial use |
| SEC EDGAR (14 development filings) | Public records | May be redistributed |
| Models | bge-small-en-v1.5 (MIT), bge-reranker-base (MIT), ms-marco-MiniLM (Apache-2.0) | Not distributed in the bundle; downloaded at run time from the official Hugging Face repositories (the Docker image stores them in the image) |

Conclusions:
1. The bundle can be hosted publicly as derived data under **CC BY-NC 4.0** (GitHub Release or a Hugging
   Face dataset), with the noncommercial restriction and attribution stated on the release page.
2. If the filing text should not be public, it can be hosted privately instead. A private repository's
   Release needs a token, and a private or gated Hugging Face dataset can be reached by setting
   `FINGROUND_DATA_TOKEN`. The code supports both.
3. Without any hosting, anyone can download the filings from the official sources with `data_pipeline/`
   and rebuild the index with `scripts/parse_documents.py` and `scripts/build_index.py`. A spot check of 3
   filings (1,284 chunks) matched the released bundle chunk for chunk; a full rebuild takes about 80
   minutes of CPU embedding time.

**Release status:** v1.0.0 is published under CC BY-NC 4.0 as a GitHub Release:
<https://github.com/dingyueyang-source/FinGround/releases/tag/data-v1.0.0>
