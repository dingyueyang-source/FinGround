# FinGround: grounded question answering over SEC filings

FinGround answers questions about company filings (10-K, 10-Q, 8-K and earnings releases) and shows
where every answer comes from. It retrieves the relevant pages, extracts the figures with an LLM,
does the arithmetic in code, checks the result against the evidence, and refuses when the evidence
is insufficient. Each answer cites the filing, the PDF page and the printed page.

APANPS5560 Generative AI, Fall 2026, Group 14: Yueyang Ding, Linyi Tian, Haozhe Zhang.

> **An LLM API key is needed for generated answers.** FinGround uses a language model to read the
> retrieved pages and extract figures. Without a key, every endpoint still works, but `/ask` runs in
> **retrieval-only mode**: it returns the most relevant filing pages with citations and no written
> answer or calculation. To see full answers, set **one** of these in your shell before
> `docker compose up` (or put the line in a `.env` file next to `compose.yaml`; it is git-ignored and
> never copied into the image):
>
> | Variable | Model used | Get a key |
> |---|---|---|
> | `GEMINI_API_KEY` | Gemini 3.5 Flash-Lite (used in our evaluation) | [Google AI Studio](https://aistudio.google.com/apikey) |
> | `OPENAI_API_KEY` | `gpt-4o-mini` by default; set `FINGROUND_LLM_MODEL` to choose another | [OpenAI Platform](https://platform.openai.com/api-keys) |
> | `ANTHROPIC_API_KEY` | `claude-haiku-5-5` by default; set `FINGROUND_LLM_MODEL` to choose another | [Anthropic Console](https://console.anthropic.com/) |
>
> `GET /health` reports `"llm_configured": true` once a key is picked up. A chat subscription
> (ChatGPT Plus, Claude Pro/Max) does not include an API key.

## Contents
- [Quick start (Docker)](#quick-start-docker)
- [Using the API](#using-the-api)
- [How it works](#how-it-works)
- [Results](#results)
- [Repository layout](#repository-layout)
- [Running without Docker](#running-without-docker)
- [Data and licenses](#data-and-licenses)

## Quick start (Docker)

Requirements: Docker Desktop (or Docker Engine with Compose), about 8 GB of free disk space for the
5.2 GB image, and at least 4 GB of memory for Docker (the API uses about 1.5 GB). No GPU is needed.

```bash
git clone https://github.com/dingyueyang-source/FinGround.git
cd FinGround
docker compose up --build
```

The first build takes about 5–15 minutes, depending on the connection. It installs CPU-only PyTorch, then downloads the versioned
retrieval index (98 filings, 53,678 chunks) from this repository's
[GitHub Release](https://github.com/dingyueyang-source/FinGround/releases/tag/data-v1.0.0),
verifies it by SHA-256, and stores it in the image together with the embedding and reranking models.
After that the container starts in about 10 seconds and needs no further downloads.

When the log shows `Uvicorn running on http://0.0.0.0:8000`, open:

- <http://localhost:8000>: web demo
- <http://localhost:8000/docs>: interactive API documentation (Swagger UI)

### Enabling answer generation (optional)

Without an API key, FinGround runs in **retrieval-only mode**: `/ask` returns the most relevant
filing pages with citations, but no generated answer. To get full answers, set one key in your
shell before starting Compose (keys are read from the environment and never stored in the image):

```bash
export GEMINI_API_KEY=...        # Gemini 3.5 Flash-Lite, used in our evaluation
# or: export OPENAI_API_KEY=...  # gpt-4o-mini by default
# or: export ANTHROPIC_API_KEY=...
docker compose up
```

On Windows PowerShell use `$env:GEMINI_API_KEY="..."` instead of `export`.

## Using the API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Index status, number of filings, whether an LLM is configured |
| GET | `/documents` | The 98 indexed filings (company, filing type, fiscal year, period, source) |
| GET | `/retrieve` | Ranked evidence chunks for a query, without generation |
| POST | `/ask` | Full pipeline: answer, calculation, checks, citations or a refusal |

```bash
curl http://localhost:8000/health

curl "http://localhost:8000/retrieve?q=net%20cash%20provided%20by%20operating%20activities&company=Boeing&fiscal_year=2022&top_k=3"

curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "What was Boeing'"'"'s net cash provided by operating activities in 2022?", "company": "Boeing", "fiscal_year": 2022}'
```

Request fields for `/ask` (only `question` is required):

| Field | Example | Notes |
|---|---|---|
| `question` | `"What was Adobe's operating income growth from FY2015 to FY2016?"` | 1–4,000 characters |
| `company` | `"Adobe"` | Filters retrieval; omitted filters are inferred from the question |
| `fiscal_year` | `2016` | 1990–2100 |
| `filing_type` | `"10-K"` | `10-K`, `10-Q`, `8-K` or `EARNINGS` (case and dashes are normalized) |
| `dataset` | `"financebench"` | `financebench` or `sec_edgar` |
| `top_k` | `6` | 1–20 evidence chunks |
| `rerank` | `true` | Set `false` to skip reranking: about 7 s faster per query on CPU, slightly less precise |

The response contains `status` (`answered`, `refused` or `retrieval_only`), `answer`, `value`, `unit`,
the `formula` and `calculation` when arithmetic was needed, the `checks` that were run, `citations`
(filing, PDF page, printed page, section, source URL) and per-stage `timings`. Invalid parameters
return HTTP 422 with the offending field.

## How it works

```
question ─► filters (company, year, filing type)
         ─► hybrid retrieval: BM25 + dense vectors (BAAI/bge-small-en-v1.5, FAISS), fused with RRF
         ─► cross-encoder reranking (BAAI/bge-reranker-base)
         ─► LLM extraction: the model returns the figures and quotes it relies on, as JSON
         ─► calculator: arithmetic is done in Python, not by the LLM
         ─► checks: every number must appear in the cited evidence, unit scales must agree,
            the formula may use only extracted values
         ─► answer with citations, or "I don't know" with the reason
```

- **Parsing** (`finground_rag/parsing`): PDF filings are parsed page by page with PyMuPDF, keeping table
  columns aligned and recording both physical and printed page numbers. EDGAR inline-XBRL HTML filings
  are parsed into page segments.
- **Chunking**: section-aware chunks of up to about 350 tokens (median about 200), closed at page
  boundaries so most chunks cite a single page; tables are split by whole rows, and every
  table chunk repeats the table title, units line and column headers.
- **Retrieval** (`finground_rag`): BM25 and vector search are fused with reciprocal rank fusion (k = 60),
  then reranked. Metadata filters restrict the search to the right company, year and filing type.
- **Answering** (`finground_qa`): extraction prompt, calculator, verification checks and refusal logic.
- **Serving** (`app`): FastAPI app with a small web page; Docker image with everything baked in.

## Results

**FinanceBench** (150 questions, held out until the system was frozen; Gemini 3.5 Flash-Lite for every
system; graded against the benchmark's reference answers):

| System | Correct / 150 | Accuracy (95% CI) | Accuracy when it answers |
|---|---:|---:|---:|
| Closed book (question only) | 42 | 28.0% (21.4–35.7) | 43.3% |
| Basic RAG (BM25 + direct answer) | 55 | 36.7% (29.4–44.6) | 80.9% |
| **FinGround (full pipeline)** | **82** | **54.7% (46.7–62.4)** | **83.7%** |

FinGround answered 35 questions that basic RAG missed and lost 8 (exact McNemar p = 4.2 × 10⁻⁵).
Of its 98 answers, the cited passages fully supported 86, partially supported 10 and did not support 2.
See [reports/financebench](reports/financebench/FinanceBench_results.md) for the method, grading and
error analysis.

**FinQA** (200 numeric questions with the evidence supplied): correct answers rose from 54.0% with a
direct LLM answer to 67.0% with FinGround's extraction, calculator and checks; wrong answers fell from
73 to 29. See [reports/INTEGRATION_RESULTS.md](reports/INTEGRATION_RESULTS.md).

**Retrieval** (FinanceBench, reference page among the first five): BM25 55/150, hybrid 72/150,
hybrid + reranker 80/150. See [reports/heldout_retrieval](reports/heldout_retrieval/FINANCEBENCH_RETRIEVAL.md).

## Repository layout

```
app/                FastAPI app and the web demo page
finground_rag/      parsing, chunking, indexing, hybrid retrieval, reranking, retrieve() API
finground_qa/       LLM client, extraction prompt, calculator, checks, refusal, QA pipeline
gemini_client.py    Gemini adapter used for the FinanceBench evaluation
data_pipeline/      download and validation of FinanceBench, FinQA and SEC EDGAR source data
scripts/            index build, data bundle packaging/installation, development evaluations
evaluation/         FinanceBench evaluation runners (the only code that reads benchmark labels)
tests/              unit and integration tests (pytest)
reports/            evaluation results, retrieval reports, FinanceBench grades
docs/               module notes written during development
Dockerfile, compose.yaml, requirements*.txt
```

## Running without Docker

Python 3.11 or 3.12:

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-api.txt
python scripts/setup_data.py --smoke-test               # downloads and verifies the index
uvicorn app.main:app --port 8000
python -m pytest -q                                      # tests
```

Rebuilding the index from the raw filings is described in [docs/retrieval_module.zh.md](docs/retrieval_module.zh.md)
and [data_pipeline/README.md](data_pipeline/README.md).

## Data and licenses

- SEC EDGAR filings are public records. FinanceBench (Patronus AI, Islam et al., 2023) is licensed
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/); FinQA is CC BY 4.0.
- The retrieval index bundle contains filing text only. It does not contain FinanceBench questions,
  answers or evidence labels. The evaluation reports in `reports/financebench` do quote FinanceBench
  questions and reference answers, under its noncommercial license.
- Details: [DATA_LICENSE.md](DATA_LICENSE.md) and [NOTICE.md](NOTICE.md).
