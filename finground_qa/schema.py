"""Data passed between the steps of the answer pipeline (all JSON-serialisable via to_dict)."""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

ANSWER_TYPES = ("number", "text")
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")


@dataclass
class Evidence:
    """One retrieved chunk as shown to the LLM, labelled E1, E2, ..."""
    evidence_id: str
    chunk_id: str
    document_id: str
    company: str
    filing_type: str
    fiscal_year: Optional[int]
    locator: str
    text: str
    table_units: Optional[str] = None
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    source_url: Optional[str] = None
    score: Optional[float] = None

    @classmethod
    def from_chunk(cls, evidence_id: str, chunk) -> "Evidence":
        return cls(evidence_id=evidence_id, chunk_id=chunk.chunk_id, document_id=chunk.document_id,
                   company=chunk.company, filing_type=chunk.filing_type, fiscal_year=chunk.fiscal_year,
                   locator=chunk.locator, text=chunk.text, table_units=chunk.table_units,
                   page_start=chunk.page_start, page_end=chunk.page_end,
                   source_url=chunk.source_url, score=chunk.score)

    def header(self) -> str:
        year = f" FY{self.fiscal_year}" if self.fiscal_year else ""
        units = f" | units: {self.table_units}" if self.table_units else ""
        return f"[{self.evidence_id}] {self.company} {self.filing_type}{year} | {self.locator}{units}"

    def citation(self) -> dict:
        return {"evidence_id": self.evidence_id, "chunk_id": self.chunk_id, "document_id": self.document_id,
                "company": self.company, "filing_type": self.filing_type, "fiscal_year": self.fiscal_year,
                "locator": self.locator, "page_start": self.page_start, "page_end": self.page_end,
                "source_url": self.source_url}


@dataclass
class ExtractedValue:
    name: str
    value: float
    unit: str
    evidence_id: str
    quote: str
    period: str = ""
    verified: Optional[bool] = None     # set by the checker
    matched_text: Optional[str] = None  # the printed number the checker found


@dataclass
class Extraction:
    """What the LLM read from the evidence. It never contains a computed result."""
    answerable: bool
    reason: str = ""
    answer_type: str = "number"
    values: list[ExtractedValue] = field(default_factory=list)
    formula: str = ""
    result_unit: str = ""
    text_answer: str = ""
    cited_evidence: list[str] = field(default_factory=list)
    quotes: list[dict] = field(default_factory=list)   # text answers: [{"evidence_id", "quote"}]

    @classmethod
    def from_json(cls, data: Any) -> "Extraction":
        """Validate the LLM's JSON. Raises ValueError with a readable message if malformed."""
        if not isinstance(data, dict):
            raise ValueError("LLM output is not a JSON object")
        answerable = data.get("answerable")
        if not isinstance(answerable, bool):
            raise ValueError("'answerable' must be true or false")
        answer_type = str(data.get("answer_type") or "number").lower()
        if answer_type not in ANSWER_TYPES:
            raise ValueError(f"'answer_type' must be one of {ANSWER_TYPES}")
        values = []
        for i, v in enumerate(data.get("values") or []):
            if not isinstance(v, dict):
                raise ValueError(f"values[{i}] is not an object")
            name = str(v.get("name", "")).strip()
            if not _NAME.match(name):
                raise ValueError(f"values[{i}].name '{name}' is not a valid variable name")
            raw = v.get("value")
            if isinstance(raw, str):
                from .numbers import parse_number
                raw = parse_number(raw)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
                raise ValueError(f"values[{i}].value is not a number")
            values.append(ExtractedValue(name=name, value=float(raw), unit=str(v.get("unit") or ""),
                                         evidence_id=str(v.get("evidence_id") or v.get("evidence") or ""),
                                         quote=str(v.get("quote") or ""), period=str(v.get("period") or "")))
        if len({v.name for v in values}) != len(values):
            raise ValueError("value names must be unique")
        quotes = [q for q in (data.get("quotes") or []) if isinstance(q, dict)]
        return cls(answerable=answerable, reason=str(data.get("reason") or ""), answer_type=answer_type,
                   values=values, formula=str(data.get("formula") or "").strip(),
                   result_unit=str(data.get("result_unit") or ""),
                   text_answer=str(data.get("text_answer") or "").strip(),
                   cited_evidence=[str(e) for e in (data.get("cited_evidence") or [])],
                   quotes=[{"evidence_id": str(q.get("evidence_id", "")), "quote": str(q.get("quote", ""))}
                           for q in quotes])

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CheckReport:
    passed: bool
    errors: list[str] = field(default_factory=list)     # any error -> the system refuses
    warnings: list[str] = field(default_factory=list)   # shown to the user, answer still given


@dataclass
class QAResult:
    question: str
    status: str                       # "answered" | "refused" | "retrieval_only"
    answer: str                       # one readable sentence (or the refusal message)
    answer_type: Optional[str] = None
    value: Optional[float] = None     # numeric answers only, computed by the calculator
    unit: Optional[str] = None
    formula: Optional[str] = None
    calculation: Optional[str] = None
    values: list[dict] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)
    checks: Optional[dict] = None
    refusal_reason: Optional[str] = None
    filters: dict = field(default_factory=dict)
    evidence: list[dict] = field(default_factory=list)
    llm: dict = field(default_factory=dict)
    timings_ms: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)
