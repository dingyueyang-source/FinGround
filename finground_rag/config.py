"""Paths and model settings. Every value can be overridden with an environment variable.

No credentials are needed: embedding and reranking run locally with open models.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent

# Bump when parsing / chunking output changes, so cached parses are rebuilt.
PARSER_VERSION = "1.1"
CHUNKER_VERSION = "1.0"


def _env_path(name: str, default: Path) -> Path:
    v = os.environ.get(name)
    return Path(v).expanduser().resolve() if v else default


@dataclass(frozen=True)
class Settings:
    # Raw filings + manifest (Phase-1 "FinGround_data"). Only needed to REBUILD the index or to
    # open source files locally; querying a downloaded index does not need it. Default: a sibling
    # ../FinGround_data if present (original dev layout), else data/source_data inside the clone.
    data_root: Path = field(default_factory=lambda: _env_path(
        "FINGROUND_DATA_DIR", PROJECT_ROOT.parent / "FinGround_data"
        if (PROJECT_ROOT.parent / "FinGround_data" / "manifest").exists() else PROJECT_ROOT / "data" / "source_data"))
    work_dir: Path = field(default_factory=lambda: _env_path(
        "FINGROUND_WORK_DIR", PROJECT_ROOT / "data"))
    index_name: str = field(default_factory=lambda: os.environ.get("FINGROUND_INDEX_NAME", "finground_main"))

    # Dense retrieval. BGE v1.5 expects this instruction on short queries (not on passages).
    embed_model: str = field(default_factory=lambda: os.environ.get(
        "FINGROUND_EMBED_MODEL", "BAAI/bge-small-en-v1.5"))
    embed_query_instruction: str = "Represent this sentence for searching relevant passages: "
    embed_batch_size: int = 32
    max_chunk_tokens: int = 480      # bge-small max length is 512 incl. special tokens

    # Reranking (cross-encoder over the fused candidates). Chosen on the 20 SEC dev questions
    # (reports/EXECUTION_REPORT.md): bge-reranker-base was the only candidate that improved
    # hit@1, hit@5 and MRR over plain hybrid; ~7 s/query on this CPU. Faster alternative:
    # FINGROUND_RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2 (~1 s, better hit@5, worse MRR).
    rerank_model: str = field(default_factory=lambda: os.environ.get(
        "FINGROUND_RERANK_MODEL", "BAAI/bge-reranker-base"))
    rerank_max_length: int = 512
    rerank_batch_size: int = field(default_factory=lambda: int(os.environ.get("FINGROUND_RERANK_BATCH_SIZE", "4")))
    # batch 16 x 512 tokens ran out of memory with bge-reranker-base on a 16 GB laptop; 4 is safe

    # Retrieval defaults
    candidate_pool: int = 50          # per retriever, before fusion
    rerank_pool: int = 30             # fused candidates sent to the reranker
    rrf_k: int = 60                   # Cormack et al. (2009) default

    @property
    def manifest_path(self) -> Path:
        return self.data_root / "manifest" / "manifest.csv"

    @property
    def parsed_dir(self) -> Path:
        return self.work_dir / "parsed"

    @property
    def chunks_dir(self) -> Path:
        return self.work_dir / "chunks"

    @property
    def index_dir(self) -> Path:
        return self.work_dir / "index" / self.index_name

    @property
    def embed_cache_dir(self) -> Path:
        return self.work_dir / "embed_cache"


def get_settings(**overrides) -> Settings:
    s = Settings()
    if overrides:
        from dataclasses import replace
        s = replace(s, **overrides)
    return s
