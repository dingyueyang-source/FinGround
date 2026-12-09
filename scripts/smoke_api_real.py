"""Exercise the API using the installed release index and genuine evidence."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
from app.main import app

with TestClient(app) as client:
    assert "Ask a filing question" in client.get("/").text
    health = client.get("/health").json()
    assert health["index_ready"] and health["documents"] == 98
    assert len(client.get("/documents").json()) == 98
    question = "What was Boeing's net cash provided by operating activities in 2022?"
    payload = dict(question=question, company="Boeing", fiscal_year=2022, rerank=False)
    retrieved = client.get("/retrieve", params=dict(q=question, company="Boeing", fiscal_year=2022, rerank=False))
    retrieved.raise_for_status()
    evidence = retrieved.json()["results"]
    assert evidence and all(r["company"].lower() == "boeing" for r in evidence)
    answer = client.post("/ask", json=payload)
    answer.raise_for_status()
    result = answer.json()
    if not health["llm_configured"]:
        assert result["status"] == "retrieval_only"
    assert result["citations"] and result["citations"][0]["source_url"]
    assert client.post("/ask", json={"question":" "}).status_code == 422
    print(json.dumps(dict(health=health, query=question, status=result["status"],
                          first_citation=result["citations"][0]),indent=2))
