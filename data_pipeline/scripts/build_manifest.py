"""Build the unified FinGround metadata manifest.

Reads only the provenance files written by the download scripts and the
official dataset files, so every value traces back to an official record:
  * FinanceBench: financebench_document_information.jsonl (company, type, period,
    GICS sector, original doc_link). CIK / accession are filled only when they
    can be read from an sec.gov doc_link or an accession-number pattern in it.
  * SEC EDGAR: submissions API + filing index + dei: cover tags.
  * FinQA: the official split files.

Outputs:
  manifest/manifest.jsonl   one JSON object per file (full detail)
  manifest/manifest.csv     same rows, flat columns (open in Excel)
  manifest/SHA256SUMS.txt   sha256 for every file listed, relative paths

Usage: python scripts/build_manifest.py
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MANIFEST, RAW, ROOT, SPLITS, get_logger, read_jsonl, sha256_file  # noqa: E402

log = get_logger("build_manifest")

COLUMNS = ["doc_id", "record_type", "dataset", "usage", "company", "ticker", "cik", "doc_type",
           "fiscal_year", "fiscal_period", "period_end_date", "filing_date", "accession_number",
           "source_url", "original_doc_link", "local_path", "bytes", "sha256", "git_blob_sha1",
           "num_records", "sector", "metadata_source", "notes"]


def rel(p: Path) -> str:
    return str(p.relative_to(ROOT)).replace("\\", "/")


def blank() -> dict:
    return {c: "" for c in COLUMNS}


def from_doc_link(link: str) -> tuple[str, str]:
    """(cik, accession) when they are literally present in an sec.gov doc_link."""
    cik = acc = ""
    m = re.search(r"sec\.gov/Archives/edgar/data/(\d+)/(\d{18})", link or "")
    if m:
        cik = m.group(1)
        a = m.group(2)
        acc = f"{a[:10]}-{a[10:12]}-{a[12:]}"
    m2 = re.search(r"\b(\d{10}-\d{2}-\d{6})\b", link or "")
    if m2 and not acc:
        acc = m2.group(1)
    return cik, acc


def financebench_rows() -> list[dict]:
    if not (RAW / "financebench/_provenance.json").exists():   # dataset not downloaded: skip (repo copy change)
        log.warning("financebench not downloaded; skipped")
        return []
    prov = json.loads((RAW / "financebench/_provenance.json").read_text(encoding="utf-8"))
    info = {d["doc_name"]: d for d in read_jsonl(RAW / "financebench/github/data/financebench_document_information.jsonl")}
    rows = []
    for f in prov["files"]:
        r = blank()
        r.update(dataset="financebench", source_url=f["url"], local_path=f["local_path"],
                 git_blob_sha1=f["git_blob_sha1"])
        if f["repo_path"].startswith("pdfs/"):
            name = f["doc_name"]
            d = info.get(name, {})
            cik, acc = from_doc_link(d.get("doc_link", ""))
            r.update(doc_id=f"fb_{name}", record_type="filing_document",
                     usage="final_test_corpus (retrieval index allowed; no tuning on its questions)",
                     company=d.get("company", ""), doc_type=d.get("doc_type", ""),
                     fiscal_year=str(d.get("doc_period", "")),
                     fiscal_period=(re.search(r"_(\d{4}(?:Q\d)?)_", name + "_") or [None, ""])[1],
                     original_doc_link=d.get("doc_link", ""), cik=cik, accession_number=acc,
                     sector=d.get("gics_sector", ""),
                     metadata_source="financebench_document_information.jsonl" + ("; cik/accession parsed from doc_link" if (cik or acc) else ""),
                     notes="" if d else "doc_name missing from financebench_document_information.jsonl")
        else:
            name = Path(f["repo_path"]).name
            r.update(doc_id=f"fb_file_{name}", record_type="dataset_file",
                     usage="final_test_questions" if name.endswith(".jsonl") else "documentation",
                     metadata_source="github repo file")
            if name.endswith(".jsonl"):
                r["num_records"] = str(len(read_jsonl(ROOT / f["local_path"])))
        rows.append(r)
    for f in prov.get("huggingface", {}).get("files", []):
        r = blank()
        name = f["repo_path"]
        r.update(doc_id=f"fb_hf_{name}", record_type="dataset_file", dataset="financebench",
                 usage="cross_check_copy_of_final_test_questions" if name.endswith(".jsonl") else "documentation (license card)",
                 source_url=f["url"], local_path=f["local_path"],
                 metadata_source=f"huggingface revision {prov['huggingface'].get('revision')}")
        if name.endswith(".jsonl"):
            r["num_records"] = str(len(read_jsonl(ROOT / f["local_path"])))
        rows.append(r)
    for fn in ("financebench_open_source.jsonl", "financebench_document_information.jsonl"):
        p = SPLITS / "test_final/financebench" / fn
        r = blank()
        r.update(doc_id=f"split_test_final_{fn}", record_type="dataset_file", dataset="financebench",
                 usage="final_test_questions (LOCKED)" if "open_source" in fn else "final_test_document_info",
                 local_path=rel(p), num_records=str(len(read_jsonl(p))),
                 metadata_source="byte-identical copy of raw/financebench/github/data/" + fn)
        rows.append(r)
    return rows


def finqa_rows() -> list[dict]:
    if not (RAW / "finqa/_provenance.json").exists():   # dataset not downloaded: skip (repo copy change)
        log.warning("finqa not downloaded; skipped")
        return []
    prov = json.loads((RAW / "finqa/_provenance.json").read_text(encoding="utf-8"))
    usage = {"train.json": "train (embedding fine-tuning)", "dev.json": "validation (tuning)",
             "test.json": "test_calc (calculation test with supplied evidence)",
             "private_test.json": "unlabeled leaderboard split (no gold answers; not used)"}
    rows = []
    for f in prov["files"]:
        name = Path(f["repo_path"]).name
        r = blank()
        r.update(doc_id=f"finqa_raw_{name}", record_type="dataset_file", dataset="finqa",
                 usage=usage.get(name, "documentation / license"), source_url=f["url"],
                 local_path=f["local_path"], git_blob_sha1=f["git_blob_sha1"],
                 metadata_source=f"github {prov['source']} commit {prov['commit']}")
        if name.endswith(".json"):
            r["num_records"] = str(len(json.loads((ROOT / f["local_path"]).read_text(encoding="utf-8"))))
        rows.append(r)
    for sub, fn, use in (("train", "train.json", "train (embedding fine-tuning)"),
                         ("validation", "dev.json", "validation (tuning)"),
                         ("test_calc", "test.json", "test_calc (calculation test with supplied evidence)")):
        p = SPLITS / sub / "finqa" / fn
        r = blank()
        r.update(doc_id=f"split_{sub}_finqa_{fn}", record_type="dataset_file", dataset="finqa", usage=use,
                 local_path=rel(p), num_records=str(len(json.loads(p.read_text(encoding="utf-8")))),
                 metadata_source="byte-identical copy of raw/finqa/github/dataset/" + fn)
        rows.append(r)
    return rows


def sec_rows() -> list[dict]:
    if not (RAW / "sec_edgar/_provenance.json").exists():   # dataset not downloaded: skip (repo copy change)
        log.warning("sec_edgar not downloaded; skipped")
        return []
    prov = json.loads((RAW / "sec_edgar/_provenance.json").read_text(encoding="utf-8"))
    rows = []
    for rec in prov["filings"]:
        dei = rec["dei"]
        for f in rec["files"]:
            r = blank()
            primary = f["role"] == "primary_document"
            r.update(doc_id=rec["doc_id"] if primary else f"{rec['doc_id']}__{f['role']}",
                     record_type="filing_document" if primary else "filing_supporting_file",
                     dataset="sec_edgar", usage="dev_corpus (own practice / unanswerable questions)",
                     company=rec["company_name_edgar"], ticker=",".join(rec.get("tickers_edgar") or []),
                     cik=str(rec["cik"]), doc_type=rec["form"],
                     fiscal_year=dei.get("DocumentFiscalYearFocus", ""),
                     fiscal_period=dei.get("DocumentFiscalPeriodFocus", ""),
                     period_end_date=rec["report_date"], filing_date=rec["filing_date"],
                     accession_number=rec["accession_number"], source_url=f["url"],
                     original_doc_link=rec["filing_index_url"], local_path=f["local_path"],
                     sector=f"SIC {rec.get('sic')} {rec.get('sic_description')}",
                     metadata_source="EDGAR submissions API + filing index; dei: cover tags",
                     notes="" if primary else f"role={f['role']}")
            rows.append(r)
    for name in ("company_tickers.json",):
        p = RAW / "sec_edgar" / name
        if p.exists():
            r = blank()
            r.update(doc_id=f"sec_ref_{name}", record_type="reference_file", dataset="sec_edgar",
                     usage="reference (ticker<->CIK, leakage audit)",
                     source_url="https://www.sec.gov/files/company_tickers.json", local_path=rel(p),
                     metadata_source="SEC official file")
            rows.append(r)
    p = SPLITS / "dev/sec_edgar/sec_dev_documents.jsonl"
    r = blank()
    r.update(doc_id="split_dev_sec_edgar_documents", record_type="dataset_file", dataset="sec_edgar",
             usage="dev document list", local_path=rel(p), num_records=str(len(read_jsonl(p))),
             metadata_source="generated from raw/sec_edgar/_provenance.json")
    rows.append(r)
    return rows


def main() -> int:
    rows = financebench_rows() + finqa_rows() + sec_rows()
    for r in rows:
        p = ROOT / r["local_path"]
        r["bytes"] = str(p.stat().st_size)
        r["sha256"] = sha256_file(p)
    MANIFEST.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST / "manifest.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(MANIFEST / "manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    with open(MANIFEST / "SHA256SUMS.txt", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(f"{r['sha256']}  {r['local_path']}\n")
    by = {}
    for r in rows:
        by.setdefault((r["dataset"], r["record_type"]), 0)
        by[(r["dataset"], r["record_type"])] += 1
    for k, v in sorted(by.items()):
        log.info("%s / %s: %d", k[0], k[1], v)
    log.info("manifest rows: %d", len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
