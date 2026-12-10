# How the FinanceBench responses were graded

All predictions were generated and saved before grading began. Refusals come straight from the
pipeline's recorded status. Only the 263 responses that gave an answer needed a correctness judgment.

## Rubric

An answered response is **correct** when it matches the FinanceBench reference answer:
- **Numbers.** Equal after unit conversion and within rounding: amounts and ratios within 1% relative
  error (absolute 0.01 when the true value lies between −1 and 1); percentages within 0.1 percentage
  point.
- **Yes/no questions.** The same conclusion as the reference, with no stated figure that materially
  contradicts it.
- **Lists.** Every item in the reference is present; extra correct items are allowed.
- **Explanations.** The main drivers named in the reference are present.

An answered response that only says the information is missing counts as **incorrect**.

For full FinGround, we also rated whether the cited passages support the answer:
- **yes:** the figures and statements are in the cited text, for the right company, entity and period;
- **partial:** some are missing, or present but misread;
- **no:** wrong company or entity, or unrelated text.

## Process

1. **LLM grading.** Four LLM-based graders scored every answered response against the rubric. Two of
   them worked blind: each saw only the rubric, the question, the reference answer, the reference
   evidence and the responses.
2. **Agreement.** The graders agreed on 241 of 263 answered responses. Pairwise agreement was
   93.5–96.6%, with Cohen's kappa of 0.86–0.92.
3. **Manual adjudication.** We manually reviewed all 22 responses on which the graders disagreed,
   plus 15 further borderline cases: 37 in total. For each one we read the reference evidence and,
   for the full system, the cited passages. Our verdict is final for these 37. The other 226 answered
   responses keep the grade on which all graders agreed.

## Reference answers that conflict with the filing

On six questions, the filing text contradicts the FinanceBench reference. We graded these against the
filing:

| Question | Issue |
|---|---|
| Boeing effective tax rate (00585) | The reference reverses the signs of the filing's reported (0.6)% and 14.7% |
| Corning working capital (00005) | The reference uses an operating-only definition; the filing reports $2,278M. Both are positive |
| Pfizer Upjohn separation cost (00283) | The filing gives about $700M in total with 90% incurred, so about $70M remains; the reference computes 77.78 |
| American Water Works dividends (05718) | The filing shows $389M; the reference rounds it to $0.40B |
| PepsiCo capital spending (04980) | The filing shows $4,625M; the reference rounds it to $4.60B |
| Pfizer spin-off as of Q2 2023 (02419) | The filing states the Upjohn separation completed in November 2020 |

With strict reference matching instead, the scores would be:
- closed book 40/150;
- basic RAG 51/150;
- full FinGround 78/150.

The comparison between systems is the same under either rule.

## Files

- [FinanceBench_scored.csv](FinanceBench_scored.csv): final grade and citation support for all 450
  responses.
- [FinGround_review.html](FinGround_review.html): offline viewer showing each question, the three
  responses and the cited passages. Download it and open it in a browser.
- [citation_audit.csv](citation_audit.csv): automated checks of the full system's citations (page
  overlap with the benchmark, verbatim quotes, recomputed arithmetic).
