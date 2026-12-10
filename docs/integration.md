# FinGround integration supplement

The FastAPI app serves the team’s retrieval and QA modules. See [FinanceBench results](../reports/financebench/FinanceBench_results.md) and the [450 scored responses](../reports/financebench/FinanceBench_scored.csv).

## Local demo

From the checkout root, run:

    docker compose up --build

Open http://localhost:8000 for the demo, or /docs for the API explorer. Try GET /health and GET /documents first, then POST /ask with this example:

    {"question":"What were Procter & Gamble's net sales in fiscal 2023?","company":"Procter & Gamble","fiscal_year":2023,"top_k":6,"rerank":true}

Use GET /retrieve to show the page evidence without generating an answer. POST /ask returns the existing QA module’s checks, calculations, citations, refusal reason and timings. The home page shows the answer status and expandable passages with source links. Without an LLM key the QA module provides retrieval-only results when it finds evidence. Set GEMINI_API_KEY in the local environment before starting Compose to enable the Gemini adapter. Never put secrets into the archive or Git.

The image build downloads the versioned index and the model weights once and bakes them into the image, so the container starts quickly and needs no further downloads. Allow at least 4 GB of memory for reranking. To run outside Docker in the team’s working Python 3.11+ environment:

    python -m pip install -r requirements-api.txt
    python scripts/setup_data.py --smoke-test
    python -m uvicorn app.main:app

## Reproduce the completed analysis

    python scripts/analyze_finqa_pairs.py

This uses the 200 saved rows and makes no LLM calls. See reports/INTEGRATION_RESULTS.md for the paired outcomes and the SEC retrieval comparison.

## Final FinanceBench run

Freeze the commit, model, corpus, reranker and prompts first. Use the pinned question file from PatronusAI/financebench at cc39aeb4afdf33909ee1412188bf89035950c2eb, data/financebench_open_source.jsonl. This file matched the sample used for the completed retrieval experiment byte-for-byte. The release index contains only passages. During inference the runner passes only the question string, plus the corpus restriction, to the pipeline. It uses doc_name and annotated pages for scoring only. Confirm a provider spending limit locally before starting. All seven configurations can produce 1,050 system/question records, with additional calls on validation retries. The default three-system run produces 450 records. The runner uses gemini-3.5-flash-lite for every arm. The existing FinQA and SEC answer results were produced with Claude.

    python evaluation/eval_financebench.py --final-test --questions PATH/financebench_open_source.jsonl --out reports/final_gemini

The three default arms are closed-book, basic RAG (BM25 with automatic filters and direct generation), and full. Optional arms selected through --systems are no_rerank, no_checks, no_filters and direct_same_evidence. The last arm removes extraction, calculator and checks together. It measures their joint contribution. It cannot identify a calculator-only effect. Index and model assets use the repository defaults. See the team’s FinQA perfect-extraction test for calculator-only correctness.

Each completed prediction is checkpointed before the next question. Resume with the identical command and unchanged checkout, environment and model settings. Run a single writer per output directory. Record your git revision and index version with the results. For a model-price estimate, supply both --input-price and --output-price in USD per million tokens using your provider’s rates. The estimate prices logical token usage without cache discounts. Cached run timings differ from cold timings. Blank costs mean the prices were not supplied.

The runner reports distinct-page macro Recall@5 (fraction of gold pages recovered for each question), and MRR over pages represented by the six retrieved chunks. It checks both filing ID and zero-based gold physical page, removes repeated pages, and expands page ranges in retrieval order. No retrieval metric applies to the closed-book arm.

Copy grading_template.csv to graded.csv before editing. Review each response against the reference and filing. Fill human_grade with correct, wrong or refused and citation_supported with yes or no for assessable citations. Direct baselines supply retrieved context where applicable but do not generate structured citations. Mark support only for citations actually made. The record column links to the prediction and evidence. Templates regenerate on resume; keep edited grades in the separate file.

    python scripts/summarize_grades.py reports/final_gemini/graded.csv

This prints answer counts, accuracy and its Wilson 95% interval, citation support with denominator, page metrics, latency and estimated uncached cost. Report service failures separately from substantive refusals. Record any missing set of citations or unavailable cost estimate.

## Completed held-out retrieval experiment

See reports/heldout_retrieval/FINANCEBENCH_RETRIEVAL.md for the independent three-arm page-retrieval comparison, per_question.csv for paired metrics, and the three JSONL files for rankings. Each run used a fresh or correctly matched output directory. For a fresh reproduction use:

    python evaluation/eval_retrieval_pages.py PATH/financebench_open_source.jsonl reports/new_retrieval_run
    python scripts/report_retrieval_pages.py reports/new_retrieval_run

Observed question-file SHA-256: a5a2aa673e573e55675fc3c0f9aa38c1cf59d2abc91edb077534f71f10a71877. Reproduce on macOS with OMP_NUM_THREADS=1 and FINGROUND_TORCH_THREADS=1 in the environment.

## Verification performed

The release archive and its seven files were verified. The real Uvicorn HTTP service returned 200 for the demo, API documentation, health, documents, and a Boeing question with reranking enabled. The system returned filing evidence in retrieval-only mode. The test client also checked citation fields and invalid input. All 35 upstream QA calculator/checks and pipeline tests passed. Docker Compose configuration validated. Docker Desktop successfully started the container. Host requests to /health and /ask returned HTTP 200. The Colab Gemini run completed all 450 predictions. The report describes the reference grading and its limitations. Successful system/question records are saved individually for resuming; only the original Claude/OpenAI client caches individual raw replies.
