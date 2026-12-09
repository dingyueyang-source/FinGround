# Finding cited pages in 150 held-out financial questions

We evaluated three retrieval configurations on every question in the FinanceBench open-source sample. Each configuration saw only the question and the same collection of FinanceBench filings. The original FinGround pipeline inferred company and year from the question. Gold filing IDs, answers and annotated page numbers were reserved for scoring.

| Retrieval | Questions with a hit in five pages | Macro page Recall@5 | MRR over returned pages | Median retrieval time |
|---|---:|---:|---:|---:|
| BM25 | 55/150 (36.7%) | 32.9% | 0.230 | 1.4 ms |
| BM25 + vector | 72/150 (48.0%) | 43.7% | 0.309 | 10.5 ms |
| BM25 + vector + BGE reranking | 80/150 (53.3%) | 49.0% | 0.330 | 2,987.5 ms |

## What changed for the same questions

Adding vector retrieval brought a gold page into the first five for 25 questions and moved all gold pages out of the first five for 8. Mean page recall changed by +10.8 percentage points (95% paired question bootstrap interval +4.6 to +17.3).

Adding BGE reranking brought a gold page into the first five for 19 questions and moved all gold pages out of the first five for 11. Mean page recall changed by +5.3 percentage points (95% paired question bootstrap interval -1.0 to +11.7).

All three configurations missed the annotated pages in the first five for 53 questions. Some filings may repeat the same information on other pages. A page miss alone does not establish an incorrect answer.

## Interpretation and reproducibility

Six chunks were retrieved per question. We expanded their one-based physical PDF page ranges, counted each filing/page pair once in first-seen order, and converted page numbering to the benchmark’s zero-based labels. Hit@5 counts questions with any annotated page among the first five distinct pages. Macro Recall@5 averages the fraction of distinct annotated pages recovered per question. MRR uses the first correct page among all returned pages, with zero for a miss. Timings cover the retrieval function on this Mac, including automatic filters. They exclude LLM calls and API transport; the first use of the reranker includes model loading.

The paired intervals use 10,000 resamples of question IDs with seed 42. Questions can share filings, so the intervals do not quantify uncertainty across unseen companies. Three ranked evidence lists and a 450-row metrics file accompany the report.

The full answer comparison still requires running the team’s Claude model on closed-book, basic RAG and full FinGround prompts. These retrieval measurements do not provide an answer accuracy, refusal rate, citation-support rate or token cost for those systems.

Code revision 11d5d3690df8006308991b45e6797c4ae020dcd9. FinGround release index v1.0.0 contained 98 filings and 53,678 chunks across its two collections. The final run restricted retrieval to the FinanceBench collection. Query embedding was BAAI/bge-small-en-v1.5 (5c38ec7). Reranking used BAAI/bge-reranker-base (2cfc18c).
