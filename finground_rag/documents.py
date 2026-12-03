"""Document registry built from FinGround_data/manifest/manifest.csv.

Only rows with record_type == "filing_document" from the SEC EDGAR dev set and the
FinanceBench PDF corpus are indexable. FinQA rows are dataset files, not filings, and
are never returned here, so FinQA cannot leak into the retrieval index.
All metadata values are copied from the manifest; nothing is inferred.
"""
from __future__ import annotations

import csv
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from .config import Settings

INDEXABLE_DATASETS = ("sec_edgar", "financebench")

_FILING_TYPE_MAP = {
    "10K": "10-K", "10Q": "10-Q", "8K": "8-K", "EARNINGS": "EARNINGS",
    "10KANNUALREPORT": "10-K_ANNUAL_REPORT",
}


def normalize_filing_type(value: str) -> str:
    """'10k', '10-K', '10 K' -> '10-K'; 'Earnings' -> 'EARNINGS'. Raises on unknown types."""
    key = re.sub(r"[\s\-_]", "", str(value)).upper()
    if key not in _FILING_TYPE_MAP:
        raise ValueError(f"unknown filing_type {value!r}; expected one of "
                         f"{sorted(set(_FILING_TYPE_MAP.values()))}")
    return _FILING_TYPE_MAP[key]


_SUFFIX = re.compile(r"\b(inc|incorporated|corp|corporation|co|company|the|plc|ltd|group|holdings?|de)\b")


def normalize_company(name: str) -> str:
    """Case/punctuation/suffix-insensitive key: 'NVIDIA CORP' -> 'nvidia', 'PROCTER & GAMBLE Co' -> 'procter gamble'."""
    s = re.sub(r"[^a-z0-9 ]", " ", str(name).lower().replace("&", " "))
    s = _SUFFIX.sub(" ", s)
    return " ".join(s.split())


@dataclass(frozen=True)
class DocumentRecord:
    document_id: str
    dataset: str
    company: str
    ticker: Optional[str]
    cik: Optional[str]
    filing_type: str          # normalized, e.g. "10-K"
    filing_type_raw: str      # as written in the manifest
    fiscal_year: Optional[int]
    fiscal_period: Optional[str]
    period_end_date: Optional[str]
    filing_date: Optional[str]
    accession_number: Optional[str]
    source_path: str          # relative to the data root, as in the manifest
    source_url: Optional[str]
    original_doc_link: Optional[str]
    sha256: str
    sector: Optional[str]

    def absolute_path(self, settings: Settings) -> Path:
        return settings.data_root / self.source_path

    def to_dict(self) -> dict:
        return asdict(self)


def _none(v: str) -> Optional[str]:
    v = (v or "").strip()
    return v or None


def load_documents(settings: Settings, datasets=INDEXABLE_DATASETS) -> list[DocumentRecord]:
    path = settings.manifest_path
    if not path.exists():
        raise FileNotFoundError(f"manifest not found: {path} (set FINGROUND_DATA_DIR)")
    out = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["record_type"] != "filing_document" or r["dataset"] not in datasets:
                continue
            fy = _none(r["fiscal_year"])
            out.append(DocumentRecord(
                document_id=r["doc_id"], dataset=r["dataset"], company=r["company"],
                ticker=_none(r["ticker"]), cik=_none(r["cik"]),
                filing_type=normalize_filing_type(r["doc_type"]), filing_type_raw=r["doc_type"],
                fiscal_year=int(fy) if fy and fy.isdigit() else None,
                fiscal_period=_none(r["fiscal_period"]), period_end_date=_none(r["period_end_date"]),
                filing_date=_none(r["filing_date"]), accession_number=_none(r["accession_number"]),
                source_path=r["local_path"], source_url=_none(r["source_url"]),
                original_doc_link=_none(r["original_doc_link"]), sha256=r["sha256"],
                sector=_none(r["sector"])))
    return sorted(out, key=lambda d: d.document_id)
