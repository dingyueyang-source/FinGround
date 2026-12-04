# Answer module results (LLM answer generation, calculator, checks and refusal)

Author: Linyi Tian. Runs: Dec 3–4, 2026, on a MacBook (CPU), LLM `claude-haiku-5-5` through the Anthropic API.
Retrieval for end-to-end questions: Yueyang's `finground_rag` (hybrid BM25 + vector, cross-encoder rerank, top 6).
Scoring rules are the ones fixed in the proposal (`finground_qa/metrics.py`): amounts within 1% relative error
(0.01 absolute when the true value is between −1 and 1), percentages within 0.1 percentage points.

## How an answer is produced

1. **Retrieve** the 6 most relevant chunks (E1–E6), filtered by the company and fiscal year read from the question.
2. **Extract** (LLM): Claude returns JSON with every figure it needs (value as printed, unit, period, evidence id,
   quote) and a formula over those figures. It is told never to do arithmetic.
3. **Check** (Python): each figure must appear in the chunk it cites (allowing sign, thousands separators,
   million/billion rescaling and percent/fraction); units must agree with the table header; the formula may only use
   extracted names and must evaluate. If a check fails, the errors are sent back to Claude once (generate → verify →
   revise); if it still fails, or Claude says the evidence is insufficient, the answer is **"I don't know"**.
4. **Calculate** with a restricted calculator (Python `ast`; numbers, names, + − × ÷, powers, abs/round/min/max/avg;
   no `eval`).
5. **Answer** with the result, the substituted calculation and the page citations.

## 1. Calculator and checks without an LLM

Each FinQA test question's gold program was turned into a "perfect extraction" and run through the checks,
the calculator and the scorer (`scripts/check_calculator_finqa.py --n 2000`).

| FinQA test questions with a numeric answer | 1,127 |
|---|---|
| skipped (table-aggregation operations the calculator does not support) | 39 |
| evaluated | 1,088 |
| calculator result correct | **1,087** |
| wrong | **0** |
| false alarm (a correct extraction rejected) | 1 (formula made only of constants) |

So once the right figures are extracted, the arithmetic and checking steps are reliable: remaining errors come
from extraction or retrieval, not from the calculator.

## 2. Does the calculator help? FinQA calculation test

200 random numeric FinQA test questions (seed 42). Both systems get the **same** evidence (FinQA's own text and table)
and the same LLM; `scripts/eval_finqa_calc.py --n 200`.

- **direct**: the LLM reads the evidence and states the final number itself.
- **FinGround**: the LLM extracts figures and a formula; checks, retry, calculator; refuses when unsure.

| system | accuracy (all 200) | answered | accuracy when answered | wrong answers | refused |
|---|---|---|---|---|---|
| direct (LLM computes) | 54.0% | 90.5% | 59.7% | 73 | 19 |
| **FinGround** | **67.0%** | 81.5% | **82.2%** | **29** | 37 |

- Accuracy +13 points; wrong answers cut by 60% (73 → 29); when FinGround answers, it is right 82% of the time
  (vs 60%). The price is more refusals (19 → 37): the system says "I don't know" instead of guessing.
- Question by question (direct → FinGround): 33 wrong → correct, 12 wrong → refused, 6 correct → refused,
  1 correct → wrong; 101 both correct, 28 both wrong, 19 both refused.
- The self-correction retry was triggered on 5 questions (1 recovered, 4 ended in a refusal).
- Scoring note: the first run printed 53.5% / 66.0%. Error analysis found a scoring bug: FinQA stores most percentages
  as fractions (0.1446) but some in points (15.53, when the gold program multiplies by 100), and the scorer read
  all of them as fractions. After the fix (`finqa_correct(..., gold_answer)`), both systems were re-scored from the
  same saved predictions; the table above is the corrected result.

**Why FinGround was still wrong (29 questions)**

| cause | questions | example |
|---|---|---|
| gold label problem or ambiguous question | 8 | gold program sums three years instead of averaging (its own answer text says 325.7, as we do); "199" typed as "1990"; answer in $ millions vs gold in $ thousands |
| sign / direction convention | 6 | "percentage decline" answered as 32.8% vs gold −32.8%; losses written as positive numbers |
| misread question or wrong formula | 8 | "range of heights" answered with the minimum only; "price per share" answered with the total value |
| wrong row, column or year in a table | 7 | 2017 column used for 2018; a different "net interest income" line |

**Why FinGround refused (37 questions)**

- 33 "evidence insufficient": mostly hypothetical or assumption questions ("assuming the same growth rate…",
  "what would the cash impact be if…"). The direct baseline also refused 19 of these.
- 4 "checks failed": 2 correct rejections (a number not on the cited page, i.e. arithmetic done by the model) and
  2 false alarms where the formula used a common-knowledge constant (7 continents, 5 years) that is not in the filing.

## 3. End to end with retrieval: answerable and unanswerable questions

SEC development set (14 filings): 20 answerable questions (`config/dev_queries_sec.json`) and 30 questions the
filings cannot answer (`config/qa_unanswerable.json`); `scripts/eval_qa_dev.py`.

| | result |
|---|---|
| answerable: correct | **19 / 20 (95%)** |
| answerable: refused | 1 |
| answerable: answered wrong | **0** |
| unanswerable: correctly refused | **30 / 30 (100%)** |
| – company not in the corpus (Apple, Tesla, …) | 10 / 10 |
| – year not covered | 8 / 8 |
| – forecast (e.g. NVIDIA revenue in FY2030) | 6 / 6 |
| – fact filings do not report (stock price, coffee cups sold, …) | 6 / 6 |
| time per question | about 6 s (retrieval + rerank ≈ 4–8 s, LLM ≈ 1.5–2 s); one LLM call per question |

- No invented answers in 50 questions.
- First run: 18/20. The miss on "P&G net sales for the quarter ended December 31, 2023" was a filter bug: the
  question says 2023 but that quarter is in P&G's **fiscal 2024** (its year ends June 30). Fix: a full date in the
  question is matched to the filing whose reporting period ends on that date. Only this question was affected.
  Because the fix was made on this development set, 19/20 is an optimistic estimate; FinanceBench is the held-out test.
- Remaining miss, "Cisco total revenue in fiscal 2023": a retrieval miss. The six chunks contained "revenue increased
  11%" and U.S. revenue but none of the eight chunks with the total ($56,998 million). The LLM refused correctly.

## Lessons learned

- **Let the model read, not calculate.** Moving arithmetic to a calculator removed most numeric errors; the
  remaining errors are about *which* number to use (row, column, year, sign), which is where future work should go
  (e.g. passing table headers with every chunk, stating direction in words: "decreased by 32.8%").
- **Grounding checks make refusals possible.** Requiring every figure to be found on the cited page turns
  "the model might be wrong" into a concrete test; together with an explicit "answerable: false" option, the system
  refused all 30 unanswerable questions.
- **Refusal has a cost.** 6 of the 200 FinQA questions (3%) that the direct model answered correctly were refused;
  hypothetical questions and common-knowledge constants are the main sources.
- **Fiscal years are not calendar years.** Dates must be mapped to each company's reporting periods.
- **Check the scorer too.** A unit convention in the benchmark (fractions vs points) changed several labels; error
  analysis of individual answers found it.
- **Evaluation hygiene.** Development used the SEC dev set and FinQA; the FinanceBench questions were not read and
  are kept for the single final test.

## Reproduce

```bash
export ANTHROPIC_API_KEY=...                       # never committed
python scripts/check_calculator_finqa.py --n 2000  # no LLM
python scripts/eval_finqa_calc.py --n 200
python scripts/eval_qa_dev.py
```

LLM replies are cached in `data/llm_cache/` (not in Git), so a re-run with the same prompts costs nothing and
returns the same answers. Outputs: `reports/qa/*_summary.json` and `*_predictions.jsonl`.
