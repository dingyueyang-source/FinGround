# FinanceBench end-to-end evaluation

We evaluated the same 150 public FinanceBench questions with Gemini 3.5 Flash-Lite under three conditions. Closed book supplied only the question. Basic RAG supplied the BM25 results and requested a direct answer. Full FinGround supplied reranked hybrid retrieval results and ran the team's extraction, calculation, validation and refusal pipeline. The retrieval inputs were frozen before generation. All 450 question–system pairs are present exactly once.

**Provisional results.** The proposal calls for team grading of the 150 questions and manual review of the cited passages. Both steps remain open.

| System | Correct | Incorrect | Refused | Accuracy on all 150 | Accuracy among answers | Median generation seconds |
|---|---:|---:|---:|---:|---:|---:|
| closed_book | 40 | 57 | 53 | 26.7% | 41.2% | 0.9 |
| basic_rag | 50 | 18 | 82 | 33.3% | 73.5% | 1.0 |
| full | 78 | 20 | 52 | 52.0% | 79.6% | 1.4 |

Approximate 95% Wilson intervals for accuracy using the current grades are closed book 20.2–34.3%, basic rag 26.3–41.2%, full 44.1–59.8%. They treat questions as independent and exclude grading uncertainty.

### Interpretation

Full FinGround gained 28 correct answers over basic RAG. On paired questions, 35 changed from unsuccessful to correct, while 7 changed from correct to unsuccessful. The improvement applies to the combination of retrieval and answer processing. This comparison cannot isolate the contribution of either component. Latency excludes retrieval and the six-second pacing interval.

On Adobe's FY2016 operating income growth, closed book estimated 25.1% and basic RAG declined to answer. Full FinGround extracted the two annual figures, calculated 65.39%, and matched the 65.4% reference after rounding. On JPMorgan's lowest-revenue segment in 2021 Q1, closed book identified Corporate correctly. Full FinGround selected Commercial Banking and overlooked Corporate's negative revenue. These cases illustrate both the benefit of using filing figures and the risk of comparing an incomplete set of segments.

### Citation and retrieval checks

Of 98 responses marked answered by full FinGround, 98 included a located citation and 59 of those cited at least one document and PDF page listed in the benchmark. The page test uses one-based physical PDF pages. Alternative pages can support an answer, and a matching page alone does not establish that every claim follows from the cited passage. The direct-answer baselines did not return structured citations. In the separate retrieval evaluation, the reference page appeared among the first five on 55/150 questions with BM25, 72/150 with hybrid retrieval and 80/150 after reranking.

### Grading and limitations

The [grading record](GRADING.md) identifies the reviewer and the steps used to assign the labels. The evaluation script recorded the pipeline’s refused status directly. For responses marked answered, a separate reference comparison assigned provisional labels by question ID and system. A Python export script used the recorded lists of accepted IDs for each system and assigned incorrect to the remaining answers. The team has yet to adjudicate these labels. The CSV supports recalculating aggregate scores from the labels. Reproducing the judgment on each response requires a fresh review.

The [scored CSV](FinanceBench_scored.csv) gives the question, reference, returned answer, units, status, and grade for every record. A correct response must answer the requested question with the reference conclusion or an equivalent number after unit conversion and appropriate rounding. For a yes/no question a direct correct conclusion suffices unless a material supporting claim contradicts the reference. Incomplete lists and materially different figures are incorrect. Refusals use the pipeline's recorded status. An answer marked answered that only discusses missing information counts as incorrect.

Reference-sensitive cases include Best Buy's best-performing category (the reference uses growth while the system used absolute sales), Boeing's tax rate (opposite signs), and Pfizer's Upjohn question (conflicting period interpretations). Results measure agreement with these benchmark references. They are separate from the teammates' 200-question FinQA calculation experiment.

### Docker deployment verification

Docker Desktop startup logs verified all seven index files and loaded 53,678 chunks from 98 documents. Uvicorn completed startup on port 8000. On the host, GET /health returned HTTP 200 with index_ready=true and documents=98. A POST /ask request about Boeing FY2022 operating cash flow with reranking disabled returned HTTP 200 in retrieval-only mode with 3 citations. The local container had no generation key configured. The Gemini answer comparison above ran in Colab.

### Data attribution

The questions and reference answers come from [FinanceBench by Patronus AI, Islam et al. (2023)](https://github.com/patronus-ai/financebench/tree/cc39aeb4afdf33909ee1412188bf89035950c2eb), [dataset card](https://huggingface.co/datasets/PatronusAI/financebench). The benchmark material is licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for noncommercial use only. FinGround reformatted the 150 records as CSV, repeated each across three configurations, and added predictions, citations, timings and provisional grades.
