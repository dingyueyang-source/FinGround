"""Validate the request boundary without downloading models or calling a provider."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("fastapi", reason="Install requirements-api.txt for API tests")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from app.main import app


@pytest.mark.parametrize("field, value", [
    ("fiscal_year", 1850), ("fiscal_year", 2101), ("filing_type", "invalid"),
    ("dataset", "invalid"), ("company", "  "), ("top_k", 0),
])
def test_invalid_filter(field, value):
    client = TestClient(app)
    for response in (
        client.post("/ask", json={"question": "Sales?", field: value}),
        client.get("/retrieve", params={"q": "Sales?", field: value}),
    ):
        assert response.status_code == 422
        assert response.json()["detail"][0]["loc"][-1] == field


def test_retrieval_passes_normalized_filters(monkeypatch):
    search = Mock()
    search.return_value.to_dict.return_value = {"results": []}
    qa = SimpleNamespace(retriever=SimpleNamespace(search=search))
    monkeypatch.setattr(app.state, "qa", qa, raising=False)
    response = TestClient(app).get("/retrieve", params={
        "q": "Sales?", "filing_type": "10k", "dataset": "financebench", "fiscal_year": 1990,
    })
    assert response.status_code == 200
    assert search.call_args.kwargs["filing_type"] == "10-K"
    assert search.call_args.kwargs["dataset"] == "financebench"


def test_qa_and_app_exclude_benchmark_labels():
    root = Path(__file__).resolve().parents[1]
    for folder in ("finground_qa", "app"):
        for path in (root / folder).rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            for marker in ("financebench_open_source", "evidence_text", "evidence_page_num", "test_final"):
                assert marker not in source, path
