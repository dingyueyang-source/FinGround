# FinanceBench end-to-end evaluation

We evaluated three systems on the 150 public FinanceBench questions, using Gemini 3.5 Flash-Lite as the
language model in every system:
- **Closed book** received only the question.
- **Basic RAG** received the BM25 retrieval results and was asked for a direct answer.
- **Full FinGround** received reranked hybrid retrieval results and ran our extraction, calculation,
  validation and refusal pipeline.

FinanceBench was held out during development. We froze the system before generating predictions and
graded only after all 450 question–system pairs were recorded.

## Results

| System | Correct | Incorrect | Refused | Accuracy on all 150 (95% Wilson CI) | Accuracy among answers | Median generation seconds |
|---|---:|---:|---:|---:|---:|---:|
| Closed book | 42 | 55 | 53 | 28.0% (21.4–35.7) | 43.3% | 0.9 |
| Basic RAG | 55 | 13 | 82 | 36.7% (29.4–44.6) | 80.9% | 1.0 |
| **Full FinGround** | **82** | **16** | **52** | **54.7% (46.7–62.4)** | **83.7%** | 1.4 |

**Paired comparisons.**
- Full vs basic RAG: full answered 35 questions correctly that basic RAG did not, and lost 8
  (exact McNemar test, p = 4.2 × 10⁻⁵).
- Full vs closed book: 52 gained and 12 lost (p = 4.6 × 10⁻⁷).

The improvement comes from retrieval and answer processing together; this comparison does not
separate the two. Latency excludes retrieval and the six-second pacing interval between requests.

**Citation support.** For each of the 98 answers given by full FinGround, we checked whether the cited
passages support the answer:

| Citation support | Answers |
|---|---:|
| Fully supported | 86 |
| Partially supported | 10 |
| Not supported | 2 |

In 59 of the 98 answers, at least one cited page is also a page annotated by FinanceBench. Other pages
can support an answer, so this overlap is a location check only. The direct-answer baselines do not
return structured citations.

**Retrieval ceiling.** In the separate retrieval evaluation, a reference page appeared among the first
five retrieved pages for:
- 55/150 questions with BM25;
- 72/150 with hybrid retrieval;
- 80/150 after reranking.

Of the full system's 52 refusals, 51 state that the retrieved evidence did not contain what the question
needed, and one failed the number checks. In each case the system declined rather than guessed.

## Examples

- **Adobe, FY2016 operating income growth.** Closed book estimated 25.1%, and basic RAG declined to
  answer. Full FinGround extracted the two annual figures, calculated 65.39% in code, and matched the
  65.4% reference.
- **JPMorgan, lowest-revenue segment in 2021 Q1.** Closed book identified Corporate correctly. Full
  FinGround chose Commercial Banking because the retrieved table did not include Corporate's negative
  revenue.

## Error analysis (full FinGround, 16 incorrect answers)

| Error type | Count | Examples |
|---|---:|---|
| Wrong row, segment or entity | 5 | A segment figure used as the company total (Amcor); a subsidiary's balance sheet used for MGM Resorts; another company's filing retrieved for Ulta Beauty |
| Incomplete or over-inclusive answer | 4 | Two of three acquisitions listed (Amcor); an extra segment named as a drag on growth (3M) |
| "Not in the evidence" given as an answer instead of a refusal | 4 | Quick ratio, segment growth and card-member retention questions |
| Question misread | 3 | Largest category instead of fastest-growing (Best Buy); a different EPS series (J&J) |

The baselines show two further patterns:
- **The escape clause.** Many questions end with "if this metric is not useful for this company, say
  so". Closed book and basic RAG often took that exit for companies where the metric is meaningful,
  for example inventory turnover at AES, working capital at American Water Works and PayPal, and the
  quick ratio at Verizon.
- **Unchecked arithmetic.** Basic RAG has no verification step. It reported, for example, that Best
  Buy's international store count "decreased from 160 to 160". FinGround's checks are designed to catch
  exactly this kind of error.

## Grading

[GRADING.md](GRADING.md) describes the rubric and the grading process. In short:
1. Four LLM-based graders scored all answered responses against a fixed rubric; two of them were blind
   to any earlier grades.
2. They agreed on 241 of 263 answered responses (pairwise Cohen's kappa 0.86–0.92).
3. We manually adjudicated the 37 disputed or borderline responses.

On six questions the filing contradicts the reference answer, and we graded against the filing. Strict
reference matching would give full FinGround 78/150 (52.0%).

[FinanceBench_scored.csv](FinanceBench_scored.csv) lists the question, reference, answer, unit, status,
final grade and citation support for all 450 responses.

## Docker deployment check

We built the image from a clean clone and started it with no API key set:
- GET /health returned HTTP 200 with 98 documents.
- POST /ask returned cited evidence in retrieval-only mode.

The answer comparison above ran outside Docker with the same code and a Gemini key.

## Data attribution

The questions and reference answers come from
[FinanceBench by Patronus AI, Islam et al. (2023)](https://github.com/patronus-ai/financebench/tree/cc39aeb4afdf33909ee1412188bf89035950c2eb)
([dataset card](https://huggingface.co/datasets/PatronusAI/financebench)), licensed under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for noncommercial use only. We
reformatted the 150 records as CSV, repeated each across three systems, and added predictions,
citations, timings and grades.
