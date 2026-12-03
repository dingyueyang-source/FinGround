# Third-party notices and reuse

## RAG-Challenge-2 (via the course project `RAG-cy`)

Copyright (c) 2025 IlyaRice — MIT License
(https://github.com/IlyaRice/RAG-Challenge-2; local copy `..\RAG\11-项目实战：企业知识库\RAG-cy\LICENSE`).

> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
> associated documentation files (the "Software"), to deal in the Software without restriction,
> including without limitation the rights to use, copy, modify, merge, publish, distribute,
> sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions: The above copyright notice and this
> permission notice shall be included in all copies or substantial portions of the Software.
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED.

No file of RAG-cy / RAG-Challenge-2 was copied verbatim. The following designs were reused and
rewritten in this module (the old project was left unchanged):

| RAG-cy file | idea reused | what changed here |
|---|---|---|
| `src/retrieval.py` `BM25Retriever` | BM25 over chunk text | global sparse BM25 matrix (same Okapi formula/defaults as `rank_bm25`), financial tokenizer instead of `str.split()`, metadata filters, no pickle |
| `src/retrieval.py` `VectorRetriever` | FAISS `IndexFlatIP` over normalised embeddings | one index for all filings with filtered search (`IDSelectorBatch`), local BGE model instead of DashScope/OpenAI API |
| `src/retrieval.py` `HybridRetriever` | "retrieve then rerank" shape | real BM25 + vector fusion (RRF); the old class only ran vector search + LLM rerank |
| `src/reranking.py` `LLMReranker`/`JinaReranker` | rerank a candidate pool before the final top-k | local cross-encoder; old DashScope path always returned score 0.0 |
| `src/ingestion.py` | per-document index build loop | idempotent single build with content-hash embedding cache and atomic swap |
| `src/text_splitter.py` | token-based chunk size (~300 tokens), tables as separate chunks | section/paragraph-aware chunking in the embedding model's own tokens, table rows kept whole with repeated headers |
| `src/pdf_parsing.py` (Docling) | layout-aware PDF parsing, tables to rows | PyMuPDF span-geometry parser (Docling measured 3.3 s/page on this CPU) |

Credentials found in the old project (`env` files with OpenAI/Gemini/Jina keys, a hard-coded
MinerU JWT in `src/pdf_mineru.py`, a key printed in `src/api_requests.py`) were **not** copied;
this module needs no credentials.

## Phase-1 data scripts (`data_pipeline/`)

`data_pipeline/scripts/*.py` are copies of this team's own Phase-1 scripts (`FinGround_data/scripts`), changed only so
that they write to the configured data folder and skip datasets that were not downloaded. The originals are unchanged.

## Models (downloaded from Hugging Face at first use)

- `BAAI/bge-small-en-v1.5` — MIT License (embedding)
- `BAAI/bge-reranker-base` — MIT License (default reranker)
- `cross-encoder/ms-marco-MiniLM-L-6-v2` — Apache-2.0 (optional faster reranker)

## Data

Filings and datasets come from `..\FinGround_data` (see its README for FinanceBench CC BY-NC 4.0,
FinQA MIT and SEC EDGAR terms). This repository contains no source filings.
