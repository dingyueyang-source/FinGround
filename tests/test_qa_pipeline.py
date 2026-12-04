"""Answer pipeline end to end with a fake retriever and a scripted LLM (no index, no API key)."""
import json
from dataclasses import dataclass, field

import pytest

from finground_qa.llm import LLMClient
from finground_qa.pipeline import FinGroundQA


@dataclass
class _Chunk:
    chunk_id: str
    document_id: str
    text: str
    company: str = "3M"
    filing_type: str = "10-K"
    fiscal_year: int = 2018
    locator: str = "PDF page 60 (printed page 58); Item 8"
    table_units: str = "(Millions)"
    page_start: int = 60
    page_end: int = 60
    source_url: str = "https://example.org/3M_2018_10K.pdf"
    score: float = 1.0


@dataclass
class _Resp:
    results: list = field(default_factory=list)


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks, self.calls = chunks, []

    def search(self, question, **kw):
        self.calls.append(kw)
        if kw.get("company") == "Nobody":
            return _Resp([])
        return _Resp(list(self.chunks))

    def list_documents(self):
        return [{"document_id": "fb_3M_2018_10K", "company": "3M", "fiscal_year": 2018, "ticker": None},
                {"document_id": "fb_3M_2022_10K", "company": "3M", "fiscal_year": 2022, "ticker": None},
                {"document_id": "sec_PG_10-K", "company": "PROCTER & GAMBLE Co", "fiscal_year": 2023,
                 "ticker": "PG", "period_end_date": "2023-06-30"},
                {"document_id": "sec_PG_10-Q", "company": "PROCTER & GAMBLE Co", "fiscal_year": 2024,
                 "ticker": "PG", "period_end_date": "2023-12-31"}]


CHUNKS = [
    _Chunk("fb_3M_2018_10K::00001", "fb_3M_2018_10K",
           "Cash Flows from Investing Activities\n(Millions) | 2018 | 2017 | 2016\n"
           "Purchases of property, plant and equipment (PP&E) | (1,577) | (1,373) | (1,420)"),
    _Chunk("fb_3M_2018_10K::00002", "fb_3M_2018_10K", "Net sales | 32,765 | 31,657 | 30,109",
           locator="PDF page 58"),
]


def _qa(replies):
    replies = list(replies)
    llm = LLMClient(mock=lambda system, user: replies.pop(0) if len(replies) > 1 else replies[0])
    return FinGroundQA(retriever=FakeRetriever(CHUNKS), llm=llm)


GOOD = json.dumps({"answerable": True, "answer_type": "number",
                   "values": [{"name": "capex_2018", "value": 1577, "unit": "USD millions", "period": "FY2018",
                               "evidence_id": "E1", "quote": "Purchases of property, plant and equipment (PP&E) | (1,577)"},
                              {"name": "sales_2018", "value": 32765, "unit": "USD millions", "period": "FY2018",
                               "evidence_id": "E2", "quote": "Net sales | 32,765"}],
                   "formula": "capex_2018 / sales_2018 * 100", "result_unit": "%", "cited_evidence": ["E1", "E2"]})


def test_numeric_answer_is_computed_by_the_calculator():
    r = _qa([GOOD]).answer("What was 3M's capex as a % of net sales in FY2018?")
    assert r.status == "answered"
    assert r.value == pytest.approx(1577 / 32765 * 100)
    assert "4.81%" in r.answer and "1577 / 32765 * 100" in r.calculation
    assert [c["evidence_id"] for c in r.citations] == ["E1", "E2"]
    assert r.filters["company"] == "3M" and r.filters["fiscal_year"] == 2018
    assert all(v["verified"] for v in r.values)


def test_failed_check_is_retried_then_answered():
    bad = json.loads(GOOD)
    bad["values"][0]["value"] = 1588          # not on the page
    r = _qa([json.dumps(bad), GOOD]).answer("3M capex as % of sales FY2018")
    assert r.status == "answered"
    assert r.llm["calls"] == 2 and r.llm["attempts"][0]["errors"]


def test_refuses_when_checks_keep_failing():
    bad = json.loads(GOOD)
    bad["values"][0]["value"] = 1588
    r = _qa([json.dumps(bad)]).answer("3M capex as % of sales FY2018")
    assert r.status == "refused" and r.refusal_reason == "checks failed"
    assert r.value is None and "I don't know" in r.answer


def test_refuses_when_llm_says_unanswerable():
    r = _qa([json.dumps({"answerable": False, "reason": "the filing does not report 2030 figures"})]).answer(
        "What will 3M's sales be in 2030?")
    assert r.status == "refused" and "2030" in r.answer


def test_refuses_without_evidence():
    r = _qa([GOOD]).answer("anything", company="Nobody")
    assert r.status == "refused" and r.refusal_reason == "no evidence retrieved"


def test_invalid_json_is_retried():
    r = _qa(["not json at all", GOOD]).answer("3M capex as % of sales FY2018")
    assert r.status == "answered" and r.llm["calls"] == 1   # first reply failed to parse


def test_retrieval_only_without_llm():
    qa = FinGroundQA(retriever=FakeRetriever(CHUNKS), llm=None)
    qa.llm = None
    r = qa.answer("3M capex 2018")
    assert r.status == "retrieval_only" and len(r.citations) == 2


def test_text_answer():
    reply = json.dumps({"answerable": True, "answer_type": "text", "text_answer": "3M's sales grew in 2018.",
                        "quotes": [{"evidence_id": "E2", "quote": "Net sales | 32,765 | 31,657"}],
                        "cited_evidence": ["E2"]})
    r = _qa([reply]).answer("Did 3M's sales grow in 2018?")
    assert r.status == "answered" and r.answer.startswith("3M's sales grew") and "Source: 3M 10-K FY2018" in r.answer


def test_company_and_year_detection():
    qa = _qa([GOOD])
    assert qa.detect_company("What were P&G's net sales?") == "PROCTER & GAMBLE Co"
    assert qa.detect_company("What did Tesla earn?") is None
    assert qa.detect_years("FY2018 vs FY22, and 2019") == [2018, 2019, 2022]
    filters, _ = qa.resolve_filters("3M capex in FY2021")       # no 2021 filing -> next one within 2 years
    assert filters["fiscal_year"] == 2022
    filters, _ = qa.resolve_filters("3M capex", company="3M", fiscal_year=2018)
    assert filters["fiscal_year"] == 2018


def test_date_in_question_picks_the_filing_for_that_period():
    qa = _qa([GOOD])
    assert qa.detect_dates("quarter ended December 31, 2023 and Dec. 1 2026") == [
        __import__("datetime").date(2023, 12, 31), __import__("datetime").date(2026, 12, 1)]
    # P&G's fiscal year ends June 30: the quarter ended December 31, 2023 is fiscal 2024
    f, notes = qa.resolve_filters("What were P&G's net sales for the quarter ended December 31, 2023?")
    assert f["fiscal_year"] == 2024 and "fiscal 2024" in notes[-1]
    f, _ = qa.resolve_filters("P&G's cash as of June 30, 2023")
    assert f["fiscal_year"] == 2023
    f, _ = qa.resolve_filters("P&G's stock price on December 1, 2026")   # no filing for that date
    assert f["fiscal_year"] is None
