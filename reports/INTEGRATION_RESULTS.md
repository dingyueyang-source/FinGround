# FinGround evaluation results

Based on the team’s saved predictions at commit 11d5d36. The FinQA comparison uses supplied evidence. The SEC experiment includes retrieval. The [FinanceBench report](financebench/FinanceBench_results.md) covers the separate Gemini experiment.

## FinQA with supplied evidence

The same Claude model answered 200 randomly sampled numeric test questions (seed 42). Both methods saw the same tables and passages.

| Outcome | Direct LLM | FinGround extraction, checks and calculator |
|---|---:|---:|
| Correct, all questions | 108/200 (54.0%) | 134/200 (67.0%) |
| Wrong | 73 | 29 |
| Refused | 19 | 37 |
| Correct among answered | 108/181 (59.7%) | 134/163 (82.2%) |

FinGround gained 26 correct answers. A paired analysis gives a 13 percentage-point accuracy gain (approximately 7 to 19 points, 95% paired question bootstrap, 10,000 resamples). The bundle changed both calculation and verification, so this experiment cannot isolate the calculator’s contribution.

| Direct outcome | FinGround correct | FinGround wrong | FinGround refused |
|---|---:|---:|---:|
| Correct | 101 | 1 | 6 |
| Wrong | 33 | 28 | 12 |
| Refused | 0 | 0 | 19 |

Of the 44 fewer wrong answers, 33 were corrected and 12 became refusals, while one previously correct answer became wrong. The team’s error review attributed 7 of the remaining 29 errors to the wrong table row, column or year, and 8 to question interpretation or formula selection. A calculator can faithfully evaluate a formula built from the wrong year’s figures.

## SEC retrieval development set

Same 20 questions, company/year filters enabled. Hit@5 is the fraction of questions with at least one relevant result among five chunks. MRR@10 gives more credit when the first relevant chunk appears earlier.

| Retrieval | Hit@1 | Hit@5 | MRR@10 | Median retrieval time |
|---|---:|---:|---:|---:|
| BM25 | 35% | 75% | .513 | 2.6 ms |
| Vector | 55% | 85% | .671 | 15.1 ms |
| Hybrid | 55% | 90% | .686 | 16.8 ms |
| Hybrid + BGE reranker | 60% | 95% | .706 | 7,332.8 ms |
| Hybrid + MiniLM reranker | 45% | 95% | .623 | 1,061.5 ms |

BGE raised the top-five hit count from 18 to 19 of 20 relative to hybrid alone, adding about 7.3 seconds at the median in this CPU run. MiniLM reached the same top-five count, but placed relevant evidence first for only 9 questions compared with BGE’s 12. These development timings come from the retrieval experiment and should not be added to the separately measured QA timings.

## SEC end-to-end development set

The team’s automated grader accepted 19/20 answerable questions. FinGround refused the remaining question about Cisco’s FY2023 revenue after the retrieved passages omitted the annual total. It refused all 30 deliberately unanswerable questions. The separate QA run recorded a median of 4.7 seconds per question. The development set informed the fiscal-year filter, and its automated score checks expected figures or document identity. It does not establish held-out accuracy or independently verified citation support.

## FinanceBench

The three systems generated 450 responses across 150 shared questions. After multi-grader scoring and manual adjudication, closed book answered 42 correctly, basic RAG 55 and full FinGround 82 (54.7%); see the [FinanceBench report](financebench/FinanceBench_results.md). See [page retrieval](heldout_retrieval/FINANCEBENCH_RETRIEVAL.md) for Recall@5 and MRR. The run did not measure billed cost or the effect of embedding fine-tuning.

Sources at the reviewed revision: reports/qa/finqa_calc_predictions.jsonl, reports/qa/finqa_calc_summary.json, reports/qa/qa_dev_summary.json, reports/qa/RESULTS.md and reports/dev_retrieval_eval.json.
