# FinGround answer module: developer guide (handoff from Linyi to Yueyang and Haozhe)

The answer module (`finground_qa/`) sits after retrieval: **retrieve → the LLM extracts figures and a
formula → a Python calculator computes → checks → answer or refuse**. The LLM only reads the evidence,
picks out the figures and writes the formula; it **does no arithmetic**. A restricted calculator does
every calculation, and every number must be found on the page it cites, or the system answers
"I don't know".

## 1. Setup

In an environment where retrieval already runs (see the README), set an LLM key in the environment (never
in code or Git):

```bash
export ANTHROPIC_API_KEY=...       # Claude (default model claude-haiku-5-5)
# or: export OPENAI_API_KEY=...    # OpenAI (default model gpt-4o-mini)
export FINGROUND_LLM_MODEL=...     # optional: another model
```

The FastAPI app also accepts `GEMINI_API_KEY` (see `gemini_client.py`). Without a key the system still
runs and returns only the retrieved pages (`status = "retrieval_only"`). LLM replies are cached in
`data/llm_cache/` (not in Git), so re-running the same question costs nothing.

macOS: faiss and torch each ship their own OpenMP, and loading both can crash with a segmentation fault.
Importing `finground_qa` sets `OMP_NUM_THREADS=1` and `KMP_DUPLICATE_LIB_OK=TRUE`, so **import
finground_qa before finground_rag**.

## 2. Usage

```python
import finground_qa                      # import first (see the macOS note)
from finground_qa import FinGroundQA

qa = FinGroundQA()                       # loads the retrieval index once (about 10–20 s)
r = qa.answer("What was 3M's capital expenditure in FY2018?")
print(r.status, r.answer)                # answered / refused / retrieval_only
r.to_dict()                              # ready to return from FastAPI
```

Command line: `python scripts/ask.py "What were Procter & Gamble's net sales in fiscal 2023?"` (add
`--json` for the full result).

`answer()` parameters: `company`, `fiscal_year`, `filing_type`, `document_id`, `dataset` (as in the
retrieval module); `top_k` (default 6); `mode` (hybrid / bm25 / vector); `rerank` (default True);
`auto_filters` (default True: detect the company and year in the question); `use_llm` (False for
retrieval only).

## 3. Result fields (`QAResult`)

| Field | Meaning |
|---|---|
| `status` | `answered`, `refused`, or `retrieval_only` (no LLM) |
| `answer` | One sentence ready to show, with the calculation and sources; a refusal starts with "I don't know:" |
| `value`, `unit` | The numeric answer (computed by the calculator) and its unit |
| `formula`, `calculation` | The formula the LLM wrote, and the calculation with the numbers filled in |
| `values` | Each extracted figure: name, value, unit, period, evidence ID, quote, `verified` (found on the page) |
| `citations` | The cited evidence: document, page location, download link |
| `checks` | Check results: `errors` (any error means a refusal) and `warnings` |
| `refusal_reason` | `no evidence retrieved` / `evidence insufficient` / `checks failed` / `llm error` |
| `filters` | The retrieval filters actually used (including the detected company and year) |
| `evidence` | Every evidence chunk shown to the LLM |
| `llm` | Model, number of calls, cache hits, check errors of each attempt |
| `timings_ms` | Retrieval, LLM and total time |

## 4. How it works

1. **Filters:** detect the company (name, common short name or ticker) and the year in the question.
   When the question has a full date (e.g. "quarter ended December 31, 2023"), match it to the filing's
   period end date (fiscal and calendar years differ: P&G's quarter ending 2023-12-31 is in fiscal 2024).
   If there is no filing for that year, use the nearest filing within the next two years (newer filings
   include prior-year comparisons). Explicit arguments win.
2. **Retrieval:** `get_retriever().search()`, hybrid + rerank by default, top 6 chunks labelled E1–E6.
3. **Extraction** (`prompts.py`): the LLM returns JSON: whether the question is answerable; each figure
   (value as printed, unit, period, evidence ID, quote); the formula and result unit; or, for text
   questions, a short answer with quotes.
4. **Checks** (`checks.py`): cited evidence exists; each number appears in the evidence it cites (signs
   and thousands separators ignored; million/billion rescaling and percent/decimal conversion allowed);
   units agree with the table units; the formula uses only extracted variables and can be evaluated; a
   text answer has citations.
5. **Self-correction:** if a check fails, the errors go back to the LLM for one more try
   (generate–verify–revise). If it still fails, the system refuses.
6. **Calculation** (`calculator.py`): the formula is parsed with Python's `ast`; only numbers, variables,
   `+ - * / **`, parentheses and `abs/round/min/max/avg` are allowed, and `eval()` is never called.

## 5. Evaluation scripts (answer module)

Results and analysis are in `reports/qa/RESULTS.md`.

| Script | What it does | Needs |
|---|---|---|
| `scripts/check_calculator_finqa.py` | No LLM: turns FinQA's annotated programs into a "perfect extraction" to test the calculator, checks and scoring rules | FinQA data |
| `scripts/eval_finqa_calc.py --n 200` | FinQA calculation test with FinQA's own evidence: **the LLM computes directly** vs **extraction + calculator + checks** | FinQA + LLM key |
| `scripts/eval_qa_dev.py` | End to end on the development set: 20 answerable SEC questions + 30 unanswerable ones (`config/qa_unanswerable.json`); accuracy, false refusals, correct refusals | LLM key |
| `evaluation/eval_financebench.py --final-test` | **Final test** (150 FinanceBench questions, run once): closed book, basic RAG and FinGround, plus ablations (no rerank / no checks / no calculator / no filters); retrieval hit rates; writes `grading_template.csv` for grading | LLM key |

FinQA data: `python data_pipeline/scripts/download_finqa.py`. Results go to `reports/qa/`. Scoring rules
(fixed in the proposal): amounts and ratios within 1% relative error (absolute 0.01 when the true value is
between −1 and 1); percentages within 0.1 percentage point (`finground_qa/metrics.py`). **The 150
FinanceBench questions run only once, after the system is frozen**; never during development.

Check without an LLM: on the 1,088 convertible FinQA test questions, the calculator reproduced every gold
answer, and the checks raised one false alarm (a formula with constants only and no extracted figure).

## 6. API and Docker

The FastAPI app is `app/main.py`; its home page is a demo page for non-technical users
(`app/static/index.html`), and `/docs` is the generated API documentation. Endpoints and Docker usage are
described in the README.

## 7. Tests

`python -m pytest -q tests/test_qa_calculator_checks.py tests/test_qa_pipeline.py` runs without an index
or API key. A fake retriever and a scripted LLM exercise the whole flow: normal answers, self-correction
after a failed check, refusals, no evidence, no LLM, text questions, and company and year detection.
