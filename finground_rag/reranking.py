"""Cross-encoder reranking of fused candidates (local model, no API key).

RAG-cy reranked with an LLM (OpenAI or DashScope qwen-turbo). Its DashScope branch returned
relevance_score = 0.0 for every block (the model reply was never parsed), so the final
order was just the vector distance; it also needs a paid key per query. A cross-encoder
scores (query, passage) pairs jointly, is deterministic, runs on CPU, and keeps the step
cheap enough for ablations. The model is configurable (FINGROUND_RERANK_MODEL); the
choice between candidates is documented in reports/EXECUTION_REPORT.md (SEC dev questions).
"""
from __future__ import annotations

import logging
from functools import lru_cache

log = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def _load(model_name: str, max_length: int):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(model_name, max_length=max_length, device="cpu")


class CrossEncoderReranker:
    def __init__(self, model_name: str, max_length: int = 512, batch_size: int = 4):
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.model = _load(model_name, max_length)

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        scores = self.model.predict([(query, p) for p in passages], batch_size=self.batch_size,
                                    show_progress_bar=False, convert_to_numpy=True)
        return [float(s) for s in scores]
