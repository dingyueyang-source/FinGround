"""Parser / chunker tests on real FinGround files (read-only)."""
import json
import shutil
from dataclasses import replace

import pytest

from finground_rag.chunking import chunk_document
from finground_rag.corpus import get_token_counter, process_document
from finground_rag.documents import load_documents, normalize_company, normalize_filing_type
from finground_rag.parsing.html_parser import parse_html
from finground_rag.parsing.pdf_parser import ParseError, parse_pdf


@pytest.fixture(scope="module")
def docs(raw_data):
    return {d.document_id: d for d in load_documents(raw_data)}


def test_registry_contains_only_filings(docs):
    assert len(docs) == 98
    assert {d.dataset for d in docs.values()} == {"sec_edgar", "financebench"}
    assert all(d.filing_type in ("10-K", "10-Q", "8-K", "EARNINGS") for d in docs.values())


def test_normalizers():
    assert normalize_filing_type("10k") == normalize_filing_type("10-K") == "10-K"
    assert normalize_company("PROCTER & GAMBLE Co") == normalize_company("Procter & Gamble") == "procter gamble"
    with pytest.raises(ValueError):
        normalize_filing_type("annual letter")


def test_aes_encrypted_pdf_is_parsed(settings, docs):
    d = docs["fb_ADOBE_2022_10K"]
    res = parse_pdf(d.absolute_path(settings))
    assert res["encrypted"] and res["stats"]["pages_with_text"] > 50


def test_pdf_physical_page_and_printed_label_are_separate(settings, docs):
    res = parse_pdf(docs["fb_BOEING_2022_10K"].absolute_path(settings))
    cash = [b for b in res["blocks"] if b["type"] == "table" and "Consolidated Statements of Cash Flows" in b["text"]
            and "Net loss" in b["text"]]
    assert cash, "cash-flow statement table not found"
    b = cash[0]
    assert b["page_number"] == 59 and b["printed_page_label"] == "56"
    assert b["section"].startswith("Item 8.")
    # row/column association: empty 2021 cell kept in place
    assert "Customer financing valuation adjustments | 37 |  | 12" in b["text"]
    assert "Years ended December 31, | 2022 | 2021 | 2020" in b["text"]
    assert res["stats"]["toc_pages_skipped"] >= 1
    assert not any(b["text"].strip() == "Table of Contents" for b in res["blocks"])


def test_html_has_no_invented_page_numbers(settings, docs):
    res = parse_html(docs["sec_NVDA_10-K_2024-01-28"].absolute_path(settings))
    assert all(b["page_number"] is None for b in res["blocks"])
    assert all(b["html_segment"] >= 1 for b in res["blocks"])
    bs = [b for b in res["blocks"] if b["type"] == "table" and "Total current assets" in b["text"]][0]
    assert "Cash and cash equivalents | $7,280 | $3,389" in bs["text"]
    assert not any("dei:" in b["text"] for b in res["blocks"])          # hidden XBRL removed


def test_corrupt_pdf_raises(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf")
    with pytest.raises(ParseError):
        parse_pdf(bad)


def test_process_document_records_errors(raw_data, docs, tmp_path):
    settings = raw_data
    s = replace(settings, work_dir=tmp_path)
    missing = replace(docs["sec_TXN_10-K_2023-12-31"], source_path="documents/does_not_exist.htm")
    rec = process_document(missing, s)
    assert rec["status"] == "error" and rec["error_type"] == "FileNotFoundError"
    wrong_hash = replace(docs["sec_TXN_10-K_2023-12-31"], sha256="0" * 64)
    rec = process_document(wrong_hash, s)
    assert rec["status"] == "error" and "sha256 mismatch" in rec["error"]
    assert not list(tmp_path.glob("chunks/*.jsonl"))                  # nothing written for failures


def test_chunks_respect_limits_and_carry_metadata(settings, docs):
    d = docs["sec_PG_10-Q_2023-12-31"]
    parsed = parse_html(d.absolute_path(settings))
    chunks, stats = chunk_document(d, parsed, get_token_counter(settings.embed_model), 480)
    assert chunks and stats["over_max_tokens"] == 0
    for c in chunks:
        assert c["company"] == d.company and c["fiscal_year"] == d.fiscal_year == 2024
        assert c["filing_type"] == "10-Q" and c["accession_number"] == d.accession_number
        assert c["page_start"] is None and c["html_segment_start"] is not None
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))
    tables = [c for c in chunks if c["chunk_type"] == "table"]
    multi = {}
    for c in tables:
        multi.setdefault(c["table_id"], []).append(c)
    split = [v for v in multi.values() if len(v) > 1]
    assert split, "expected at least one table split into several chunks"
    for pieces in split:   # title/units/header lines are repeated in every piece of a split table
        assert len({c["text"].splitlines()[0] for c in pieces}) == 1
        assert pieces[0]["table_rows"][1] + 1 == pieces[1]["table_rows"][0]   # contiguous, no lost rows
