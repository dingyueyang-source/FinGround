import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
# Tests exercise the rerank code path with the small MiniLM cross-encoder (90 MB) so a fresh
# machine does not need the 1.1 GB default reranker just to run the suite.
os.environ.setdefault("FINGROUND_RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

from finground_rag.config import get_settings  # noqa: E402


@pytest.fixture(scope="session")
def settings():
    return get_settings()


@pytest.fixture(scope="session")
def raw_data(settings):
    """Raw filings + manifest (only on machines that ran the data pipeline)."""
    if not settings.manifest_path.exists():
        pytest.skip(f"raw filings not available at {settings.data_root} (only needed for rebuild tests)")
    return settings


@pytest.fixture(scope="session")
def retriever(settings):
    from finground_rag.api import FinGroundRetriever
    if not (settings.index_dir / "index_info.json").exists():
        pytest.skip("index not installed; run: python scripts/setup_data.py")
    return FinGroundRetriever(settings)
