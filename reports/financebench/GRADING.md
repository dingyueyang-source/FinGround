# How the provisional grades were assigned

Codex compared the saved responses with the FinanceBench reference answers after Gemini generated the predictions. The review used the question, reference, displayed response and, where needed, units. Some long responses appeared as excerpts during review. This was a single model-assisted assessment. The project team has not yet completed the human grading described in the proposal.

For each system the reviewer selected the accepted question IDs. A Python export step mapped accepted answers to `correct`, other answered records to `incorrect`, and pipeline refusals to `refused`. The [report](FinanceBench_results.md) describes the reference criteria. The CSV preserves the resulting decisions. Recounting them reproduces the totals, while the semantic judgments require review.

For the final team review, compare each complete answer with the question and reference, record a separate human verdict, and inspect the cited passages for support. Resolve disputed definitions, reporting periods and units before updating the totals. Keep citation support separate from page overlap.

See the [second-pass review](REVIEW.md) for arithmetic checks, citation diagnostics and 25 flagged cases.
