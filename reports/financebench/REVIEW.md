# FinanceBench review notes

These notes come from our first grading pass. We checked the saved outputs against the exported scores and reviewed selected cases against the reference and the filing excerpts. The final grades, after multi-grader scoring and manual adjudication, are in [GRADING.md](GRADING.md) and [FinanceBench_scored.csv](FinanceBench_scored.csv). Three of the full-system labels below changed in the final grading: 00005, 00283 and 00585 became correct.

## Checks and findings

- All 450 answer fields and response statuses match the raw predictions. Refusal labels match the recorded statuses. A response can express uncertainty even when its status is answered.
- All 98 full-system answers have citations that resolve to retrieved excerpts. Of these, 59 overlap at least one benchmark page. This tests location. Claim support requires reading the passages in context.
- All 30 arithmetic results recalculated from the selected inputs agree with the recorded values. Input selection and formula choice can still be wrong.
- For 35 of 42 numeric answers, all extracted quotes appear verbatim in the combined cited excerpts. The other seven require interpretation because punctuation, spacing, table layout or paraphrasing can affect literal matching. Blank cells indicate an inapplicable or unperformed check.

The [citation audit](citation_audit.csv) covers the 98 full-system answers. Download [the interactive review file](FinGround_review.html) and open it locally to inspect all 150 questions, three responses per question and the cited excerpts. The Chinese annotations highlight 25 questions. Reviewer fields start blank and can be exported locally. See [data terms](DATA_LICENSE.md) and [grading methodology](GRADING.md).

## Cases affecting interpretation

The grade column gives the first-pass full-system label. Notes also identify concerns with baseline answers. The cases were selected for ambiguity or diagnostic value. Their frequency cannot be used to estimate the error rate.

| ID | Company | First-pass full grade | Review finding |
|---|---|---|---|
| financebench_id_01226 | 3M | correct | 3M's litigation and restructuring charges are relevant drivers. The basic answer omits the main exceptional items. |
| financebench_id_01865 | 3M | incorrect | The full response adds Transportation and Electronics. The reference singles out Consumer for organic contraction. |
| financebench_id_00807 | 3M | incorrect | The response discusses liquidity but supplies no quick ratio or verdict. Retain the recorded answered status for consistent scoring. |
| financebench_id_01858 | 3M | correct | The dividend trend is supported. Check announcement year versus fiscal year when quoting the 61st increase. |
| financebench_id_01319 | AES Corporation | correct | The zero agrees with the reference. The cited statement concerns a specific restructuring program. The numeric matcher linked zero to a different token. |
| financebench_id_00540 | AES Corporation | refused | Both direct responses argue inventory turnover is unsuitable. The benchmark expects 9.5 turns. This depends on the allowed alternative interpretation. |
| financebench_id_01935 | Amcor | incorrect | Naming the indentures misses the issuer substitution. |
| financebench_id_01079 | Amcor | incorrect | The acquisition list omits the New Zealand business. |
| financebench_id_01936 | Amcor | incorrect | The response lists cost categories but misses the concentration in employee liabilities. |
| financebench_id_00222 | AMD | refused | The direction is correct in the closed-book answer, but the quoted range excludes 1.57. |
| financebench_id_00563 | AMD | incorrect | Explicit lack of evidence was logged as an answer. Count it as incorrect under the recorded-status rule. |
| financebench_id_00757 | AMD | correct | The yes/no conclusion matches. The evidence concerns receivables concentration, while the reference concerns revenue concentration. |
| financebench_id_01981 | American Express | incorrect | Retention initiatives and new accounts do not establish actual retention. |
| financebench_id_00460 | Best Buy | incorrect | The full calculation combines selected US and Canadian stores. The benchmark compares domestic totals. Basic RAG gives the right domestic figures but describes 160 to 160 as a decline. |
| financebench_id_01902 | Best Buy | incorrect | Highest dollar revenue and highest growth select different categories. Keep the benchmark label and flag ambiguous wording. |
| financebench_id_00585 | Boeing | incorrect | The tax reconciliation on PDF page 77 shows −0.6% and 14.7%, supporting the full answer. The benchmark uses the opposite sign convention. |
| financebench_id_00005 | Corning | incorrect | Reported working capital on PDF page 34 is $2,278 million. The operating-only calculation gives $831 million. Both are positive. Basic and full are defensible on direction. |
| financebench_id_00651 | Johnson & Johnson | incorrect | Adjusted operational EPS and adjusted EPS are different metrics. The comparison uses the wrong series. |
| financebench_id_00299 | JPMorgan | incorrect | The full answer misses Corporate at −$473 million. Its $2,393 million Commercial Banking figure is higher despite a reference-page hit. |
| financebench_id_04171 | MGM Resorts | incorrect | The cited table uses members’ equity. Check reporting entity before using the $25.758 million figure for the consolidated company. |
| financebench_id_00702 | Pfizer | correct | The basic answer omits the gain on the Consumer Healthcare joint venture. |
| financebench_id_00283 | Pfizer | incorrect | PDF page 41 states approximately $700 million total with 90% incurred. The remaining 10% is approximately $70 million. The reference treats $700 million as the amount incurred. |
| financebench_id_02419 | Pfizer | incorrect | The excerpts describe post-close adjustments. The reference describes an ongoing spin-off. The transaction date needs separate adjudication. |
| financebench_id_00601 | Ulta Beauty | incorrect | The question asks about Ulta Beauty. The cited page belongs to Amcor. Reject the response. |
| financebench_id_02024 | Verizon | correct | The combined $1,959 million agrees with the sum of the two reference components. Accept the total for the amount requested. |
