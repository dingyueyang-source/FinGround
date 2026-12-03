"""Guards for the data-isolation rules of this phase."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN = ("financebench_open_source", "evidence_text", "evidence_page_num", "test_final")


def test_code_never_reads_financebench_labels():
    for p in list((ROOT / "finground_rag").rglob("*.py")) + list((ROOT / "scripts").glob("*.py")):
        src = p.read_text(encoding="utf-8")
        for word in FORBIDDEN:
            assert word not in src, f"{p.name} references {word}"


def test_index_holds_only_filings_no_finqa(retriever):
    datasets = {c["dataset"] for c in retriever.index.chunks}
    assert datasets <= {"sec_edgar", "financebench"}
    assert not any("finqa" in c["document_id"].lower() for c in retriever.index.chunks)
