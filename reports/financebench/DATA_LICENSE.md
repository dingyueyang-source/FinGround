# FinanceBench evaluation data

The questions and reference answers come from [FinanceBench by Patronus AI, Islam et al. (2023)](https://github.com/patronus-ai/financebench/tree/cc39aeb4afdf33909ee1412188bf89035950c2eb), [dataset card](https://huggingface.co/datasets/PatronusAI/financebench). The benchmark material is licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for noncommercial use only. FinGround reformatted the 150 records as CSV, repeated each across three configurations, and added predictions, citations, timings and provisional grades.

The file FinanceBench_scored.csv includes the benchmark questions and reference answers. The separately distributed [retrieval index](../../DATA_LICENSE.md) excludes questions, reference answers and benchmark evidence labels.

The offline review file FinGround_review.html also reproduces benchmark questions, reference answers and supporting excerpts alongside system outputs and annotations. The same attribution and noncommercial terms apply to the benchmark content. Filing excerpts remain attributable to their respective issuers.
