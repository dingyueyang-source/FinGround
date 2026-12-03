"""Validate the FinGround data folder and audit train/test leakage.

Checks
  1. every manifest file exists, is readable and matches its sha256
  2. FinanceBench: 150 records, required fields, document join, PDF readability,
     evidence page in range and evidence text found on that page, GitHub vs HF copy
  3. FinQA: official split sizes, required fields, unique ids, program re-execution
  4. SEC EDGAR: dei cover tags vs EDGAR records, statement presence, index/xlsx readable
  5. duplicates (identical files, repeated company/type/period)
  6. leakage: SEC dev vs FinanceBench companies; FinQA (all splits) vs FinanceBench
     documents by ticker/year and by shared sentences; question duplicates
  7. licenses as stated in the downloaded files
  optional: --check-links  reachability of FinanceBench original doc_link URLs

Outputs: reports/validation_results.json, reports/validation_summary.md,
         reports/finqa_financebench_overlap.csv
Usage:   python scripts/validate_data.py [--check-links]
         (set SEC_USER_AGENT for sec.gov links when using --check-links)
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import re
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CONFIG, MANIFEST, RAW, REPORTS, ROOT, SPLITS, get_logger,  # noqa: E402
                    read_jsonl, sha256_file, utc_now, write_json)

log = get_logger("validate_data")
EXPECTED_FINQA = {"train": 6251, "dev": 883, "test": 1147}  # FinQA paper / official repo, total 8,281
TOK = re.compile(r"[a-z0-9]+")


def toks(s: str) -> list[str]:
    return TOK.findall((s or "").lower())


def coverage(evidence: str, page: str) -> float:
    """Share of evidence tokens found on the page.

    pypdf often drops the spaces inside table rows ("costofgoodssold"), so a
    token of 4+ characters also counts when it occurs inside the page text
    with all non-alphanumerics removed.
    """
    e = set(toks(evidence))
    if not e:
        return 0.0
    p = set(toks(page))
    glued = "".join(toks(page))
    return sum(1 for t in e if t in p or (len(t) >= 4 and t in glued)) / len(e)


def sentences(text: str, min_len: int = 60) -> set[str]:
    out = set()
    for s in re.split(r"(?<=[.;:])\s+|\n+", text or ""):
        n = " ".join(toks(s))
        if len(n) >= min_len:
            out.add(n)
    return out


# ---------------------------------------------------------------- 1. manifest
def check_manifest(res: dict) -> list[dict]:
    rows = read_jsonl(MANIFEST / "manifest.jsonl")
    bad = []
    for r in rows:
        p = ROOT / r["local_path"]
        if not p.exists():
            bad.append({"path": r["local_path"], "problem": "missing"})
        elif sha256_file(p) != r["sha256"]:
            bad.append({"path": r["local_path"], "problem": "sha256 mismatch"})
    total = sum(int(r["bytes"]) for r in rows)
    res["manifest"] = {"rows": len(rows), "files_failed": bad, "total_bytes": total,
                       "by_dataset": {ds: {"files": sum(1 for r in rows if r["dataset"] == ds),
                                           "bytes": sum(int(r["bytes"]) for r in rows if r["dataset"] == ds)}
                                      for ds in sorted({r["dataset"] for r in rows})}}
    log.info("manifest: %d rows, %d failed", len(rows), len(bad))
    return rows


# ---------------------------------------------------------------- 2. FinanceBench
def check_financebench(res: dict) -> tuple[list[dict], list[dict]]:
    from pypdf import PdfReader

    qs = read_jsonl(SPLITS / "test_final/financebench/financebench_open_source.jsonl")
    info = {d["doc_name"]: d for d in read_jsonl(SPLITS / "test_final/financebench/financebench_document_information.jsonl")}
    req = ["financebench_id", "question", "answer", "company", "doc_name", "evidence",
           "question_type", "question_reasoning", "justification"]
    missing = collections.Counter()
    for q in qs:
        for k in req:
            if q.get(k) in (None, "", []):
                missing[k] += 1
    ids = [q["financebench_id"] for q in qs]
    docs = sorted({q["doc_name"] for q in qs} | {e["doc_name"] for q in qs for e in q["evidence"]})
    pdf_dir = ROOT / "documents/financebench_pdfs"

    pdf_stats, readers = {}, {}
    for d in docs:
        p = pdf_dir / f"{d}.pdf"
        st = {"present": p.exists()}
        if p.exists():
            try:
                rd = PdfReader(str(p))
                st.update(pages=len(rd.pages), encrypted=bool(rd.is_encrypted))
                sample = [0, len(rd.pages) // 2, len(rd.pages) - 1]
                st["sample_text_chars"] = sum(len(rd.pages[i].extract_text() or "") for i in sample)
                readers[d] = rd
            except Exception as e:
                st["error"] = str(e)
        pdf_stats[d] = st

    ev_rows = []
    for q in qs:
        for e in q["evidence"]:
            d, pg = e["doc_name"], e["evidence_page_num"]
            row = {"financebench_id": q["financebench_id"], "doc_name": d, "page_zero_indexed": pg}
            rd = readers.get(d)
            if rd is None:
                row["status"] = "pdf_unavailable"
            elif not (0 <= pg < len(rd.pages)):
                row["status"] = "page_out_of_range"
            else:
                cov = {}
                for off in (0, -1, 1):
                    if 0 <= pg + off < len(rd.pages):
                        cov[off] = coverage(e["evidence_text"], rd.pages[pg + off].extract_text() or "")
                row["coverage_at_page"] = round(cov[0], 3)
                best = max(cov, key=cov.get)
                if cov[0] >= 0.8:
                    row["status"] = "match"
                elif cov[best] >= 0.8:
                    row["status"] = f"match_at_offset_{best:+d}"
                elif max(cov.values()) == 0 and not (rd.pages[pg].extract_text() or "").strip():
                    row["status"] = "no_extractable_text"
                else:
                    row["status"] = "weak_match"
                row["best_coverage"] = round(cov[best], 3)
            ev_rows.append(row)

    # GitHub vs Hugging Face copy
    hf_path = RAW / "financebench/huggingface/financebench_merged.jsonl"
    hf_diff = None
    if hf_path.exists():
        hf = {x["financebench_id"]: x for x in read_jsonl(hf_path)}
        hf_diff = []
        for q in qs:
            h = hf.get(q["financebench_id"])
            if h is None:
                hf_diff.append({"id": q["financebench_id"], "field": "missing_in_hf"})
                continue
            for k in ("question", "answer", "doc_name", "company", "question_type"):
                if q.get(k) != h.get(k):
                    hf_diff.append({"id": q["financebench_id"], "field": k})
            if [e["evidence_page_num"] for e in q["evidence"]] != [e["evidence_page_num"] for e in h["evidence"]]:
                hf_diff.append({"id": q["financebench_id"], "field": "evidence_page_num"})
        hf_diff = {"hf_records": len(hf), "differences": hf_diff}

    res["financebench"] = {
        "records": len(qs), "unique_ids": len(set(ids)), "expected_records": 150,
        "missing_required_fields": dict(missing),
        "question_type_counts": dict(collections.Counter(q["question_type"] for q in qs)),
        "companies": len({q["company"] for q in qs}),
        "documents_cited": len(docs),
        "documents_missing_in_docinfo": [d for d in docs if d not in info],
        "doc_type_counts": dict(collections.Counter(info[d]["doc_type"] for d in docs if d in info)),
        "doc_period_range": [min(info[d]["doc_period"] for d in docs if d in info),
                             max(info[d]["doc_period"] for d in docs if d in info)],
        "pdfs_present": sum(1 for s in pdf_stats.values() if s["present"]),
        "pdfs_readable": sum(1 for s in pdf_stats.values() if "pages" in s),
        "pdfs_encrypted": [d for d, s in pdf_stats.items() if s.get("encrypted")],
        "pdfs_without_text_in_sample_pages": [d for d, s in pdf_stats.items() if s.get("sample_text_chars", 1) == 0],
        "total_pages": sum(s.get("pages", 0) for s in pdf_stats.values()),
        "evidence_items": len(ev_rows),
        "evidence_status_counts": dict(collections.Counter(r["status"] for r in ev_rows)),
        "evidence_not_matched": [r for r in ev_rows if r["status"] != "match"],
        "github_vs_huggingface": hf_diff,
        "pdf_stats": pdf_stats,
    }
    log.info("financebench: %d records, %d/%d PDFs readable, evidence %s", len(qs),
             res["financebench"]["pdfs_readable"], len(docs), res["financebench"]["evidence_status_counts"])
    return qs, list(info.values())


# ---------------------------------------------------------------- 3. FinQA
def num(s):
    s = str(s).strip().replace(",", "").replace("$", "")
    if s.startswith("const_"):
        s = s[6:]
        return -1.0 if s == "m1" else float(s)
    neg = s.startswith("(") and s.endswith(")")
    s = s.strip("()")
    pct = s.endswith("%")  # FinQA's executor reads "23.6%" as 0.236
    v = float(s.rstrip("%")) / (100 if pct else 1)
    return -v if neg else v


def run_program(prog: str, table: list[list[str]]):
    steps = re.findall(r"(\w+)\(([^)]*)\)", prog)
    if not steps:
        raise ValueError("unparsable program")
    vals = []
    for op, argstr in steps:
        args = [a.strip() for a in argstr.split(",")]

        def a(i):
            x = args[i]
            return vals[int(x[1:])] if x.startswith("#") else num(x)
        if op in ("add", "subtract", "multiply", "divide", "exp", "greater"):
            x, y = a(0), a(1)
            vals.append({"add": lambda: x + y, "subtract": lambda: x - y, "multiply": lambda: x * y,
                         "divide": lambda: x / y, "exp": lambda: x ** y,
                         "greater": lambda: "yes" if x > y else "no"}[op]())
        elif op.startswith("table_"):
            row = next((r for r in table if r and r[0].strip().lower() == args[0].lower()), None)
            if row is None:
                raise ValueError("table row not found")
            nums = []
            for c in row[1:]:
                m = re.search(r"-?\(?\$?\s*[\d,]*\.?\d+%?\)?", c.replace(" ", ""))
                if m:
                    try:
                        nums.append(num(m.group(0)))
                    except ValueError:
                        pass
            if not nums:
                raise ValueError("no numbers in row")
            vals.append({"table_max": max, "table_min": min, "table_sum": sum,
                         "table_average": lambda v: sum(v) / len(v)}[op](nums))
        else:
            raise ValueError(f"unsupported op {op}")
    return vals[-1]


def close(a, b) -> bool:
    if isinstance(a, str) or isinstance(b, str):
        return str(a).lower() == str(b).lower()
    return abs(a - b) <= max(1e-4, 1e-3 * abs(b))


def check_finqa(res: dict) -> dict[str, list[dict]]:
    files = {"train": SPLITS / "train/finqa/train.json", "dev": SPLITS / "validation/finqa/dev.json",
             "test": SPLITS / "test_calc/finqa/test.json"}
    data = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in files.items()}
    private = json.loads((RAW / "finqa/github/dataset/private_test.json").read_text(encoding="utf-8"))
    out = {"splits": {}, "private_test_records": len(private),
           "private_test_has_answers": any("answer" in x.get("qa", {}) for x in private)}
    for k, d in data.items():
        miss = collections.Counter()
        for x in d:
            for f in ("pre_text", "post_text", "table", "filename", "id"):
                if f not in x:
                    miss[f] += 1
            qa = x.get("qa", {})
            for f in ("question", "program", "exe_ans", "gold_inds"):
                if qa.get(f) in (None, "", []) and qa.get(f) != 0:
                    miss["qa." + f] += 1
        ok = err = mism = 0
        for x in d:
            try:
                v = run_program(x["qa"]["program"], x["table"])
                ok += close(v, x["qa"]["exe_ans"])
                mism += not close(v, x["qa"]["exe_ans"])
            except Exception:
                err += 1
        out["splits"][k] = {
            "records": len(d), "expected": EXPECTED_FINQA[k], "count_ok": len(d) == EXPECTED_FINQA[k],
            "unique_ids": len({x["id"] for x in d}), "missing_fields": dict(miss),
            "source_reports": len({x["filename"].rsplit("/", 1)[0] for x in d}),
            "source_pages": len({x["filename"] for x in d}),
            "year_range": [min(int(x["filename"].split("/")[1]) for x in d),
                           max(int(x["filename"].split("/")[1]) for x in d)],
            "program_reexecution": {"matches_exe_ans": ok, "mismatch": mism, "not_executable_by_checker": err},
        }
    ids = {k: {x["id"] for x in d} for k, d in data.items()}
    pages = {k: {x["filename"] for x in d} for k, d in data.items()}
    reports = {k: {x["filename"].rsplit("/", 1)[0] for x in d} for k, d in data.items()}
    qkey = {k: {(" ".join(toks(x["qa"]["question"])), x["filename"]) for x in d} for k, d in data.items()}
    cross = {}
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        cross[f"{a}-{b}"] = {"shared_ids": len(ids[a] & ids[b]),
                             "shared_question_and_page": len(qkey[a] & qkey[b]),
                             "shared_source_pages": len(pages[a] & pages[b]),
                             "shared_source_reports(company/year)": len(reports[a] & reports[b])}
    out["cross_split"] = cross
    out["total_labeled"] = sum(len(d) for d in data.values())
    res["finqa"] = out
    log.info("finqa: %s", {k: v["records"] for k, v in out["splits"].items()})
    return data


# ---------------------------------------------------------------- 4. SEC EDGAR
STATEMENT_PATTERNS = {
    "balance_sheet": r"balance\s+sheets?|statements?\s+of\s+financial\s+(position|condition)",
    "income_statement": r"statements?\s+of\s+(consolidated\s+)?(income|operations|earnings|results\s+of\s+operations)|income\s+statements?",
    "cash_flow": r"statements?\s+of\s+(consolidated\s+)?cash\s+flows?",
}


def check_sec(res: dict) -> list[dict]:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from download_sec_edgar import extract_dei, parse_date

    prov = json.loads((RAW / "sec_edgar/_provenance.json").read_text(encoding="utf-8"))
    sel = json.loads((CONFIG / "sec_filings_selection.json").read_text(encoding="utf-8"))["filings"]
    out = []
    for rec in prov["filings"]:
        prim = ROOT / rec["files"][0]["local_path"]
        dei = extract_dei(prim)
        text = re.sub(r"<[^>]+>", " ", prim.read_text(encoding="utf-8", errors="replace"))
        text = re.sub(r"\s+", " ", text)
        idx = json.loads((prim.parent / "index.json").read_text(encoding="utf-8"))
        names = {x["name"] for x in idx["directory"]["item"]}
        xlsx = prim.parent / "Financial_Report.xlsx"
        xlsx_ok = None
        if xlsx.exists():
            try:
                with zipfile.ZipFile(xlsx) as z:
                    xlsx_ok = "xl/workbook.xml" in z.namelist() and z.testzip() is None
            except zipfile.BadZipFile:
                xlsx_ok = False
        period = dei.get("DocumentPeriodEndDate_context_endDate") or parse_date(dei.get("DocumentPeriodEndDate"))
        out.append({
            "doc_id": rec["doc_id"], "company_edgar": rec["company_name_edgar"],
            "registrant_name_in_file": dei.get("EntityRegistrantName"),
            "form": rec["form"], "form_in_file": dei.get("DocumentType"),
            "report_date": rec["report_date"], "period_in_file": period,
            "fiscal_year_focus": dei.get("DocumentFiscalYearFocus"),
            "fiscal_period_focus": dei.get("DocumentFiscalPeriodFocus"),
            "cik_in_file": (dei.get("EntityCentralIndexKey") or "").lstrip("0"),
            "form_ok": dei.get("DocumentType") == rec["form"],
            "period_ok": period == rec["report_date"],
            "cik_ok": (dei.get("EntityCentralIndexKey") or "").lstrip("0") == str(rec["cik"]),
            "amendment_flag": dei.get("AmendmentFlag"),
            "primary_doc_listed_in_index": rec["primary_document"] in names,
            "text_chars": len(text),
            "statements_found": {k: bool(re.search(p, text, flags=re.I)) for k, p in STATEMENT_PATTERNS.items()},
            "financial_report_xlsx_ok": xlsx_ok,
        })
    res["sec_edgar"] = {"selected": len(sel), "downloaded": len(prov["filings"]),
                        "failures": prov["failures"], "filings": out,
                        "all_checks_pass": all(o["form_ok"] and o["period_ok"] and o["cik_ok"]
                                               and o["primary_doc_listed_in_index"]
                                               and all(o["statements_found"].values()) for o in out)}
    log.info("sec: %d filings, all checks pass=%s", len(out), res["sec_edgar"]["all_checks_pass"])
    return prov["filings"]


# ---------------------------------------------------------------- 5. duplicates
def check_duplicates(res: dict, rows: list[dict]) -> None:
    docs = [r for r in rows if r["record_type"] == "filing_document"]
    by_sha = collections.defaultdict(list)
    for r in docs:
        by_sha[r["sha256"]].append(r["doc_id"])
    by_key = collections.defaultdict(list)
    for r in docs:
        by_key[(r["dataset"], r["company"].lower(), r["doc_type"].lower(),
                r["fiscal_period"] or r["fiscal_year"], r["period_end_date"])].append(r["doc_id"])
    res["duplicates"] = {
        "filing_documents": len(docs),
        "identical_file_groups": [v for v in by_sha.values() if len(v) > 1],
        "same_company_type_period_groups": [v for v in by_key.values() if len(v) > 1],
    }


# ---------------------------------------------------------------- 6. leakage
def norm_name(s: str) -> str:
    s = re.sub(r"[^a-z0-9 ]", " ", s.lower())
    s = re.sub(r"\b(inc|incorporated|corp|corporation|co|company|the|plc|ltd|de|group|holdings?)\b", " ", s)
    return " ".join(s.split())


def check_leakage(res: dict, fb_q: list[dict], fb_info: list[dict], finqa: dict, sec: list[dict]) -> None:
    cfg = json.loads((CONFIG / "financebench_company_tickers.json").read_text(encoding="utf-8"))["tickers"]
    sec_list = json.loads((RAW / "sec_edgar/company_tickers.json").read_text(encoding="utf-8")).values()
    by_ticker = {x["ticker"].upper(): x for x in sec_list}
    ticker_check = {}
    fb_ciks = set()
    for comp, tks in cfg.items():
        ticker_check[comp] = []
        for t in tks:
            x = by_ticker.get(t)
            ticker_check[comp].append({"ticker": t, "edgar_title": x["title"] if x else None,
                                       "cik": x["cik_str"] if x else None})
            if x:
                fb_ciks.add(int(x["cik_str"]))
    fb_companies_all = {d["company"] for d in fb_info}
    unmapped = sorted(fb_companies_all - set(cfg))

    # SEC dev vs FinanceBench (all 361 FinanceBench documents, not only the 150 questions)
    fb_names = {norm_name(c) for c in fb_companies_all}
    fb_tickers = {t for tks in cfg.values() for t in tks}
    sec_overlap = []
    for s in sec:
        hit = []
        if int(s["cik"]) in fb_ciks:
            hit.append("cik")
        if set(s.get("tickers_edgar") or []) & fb_tickers:
            hit.append("ticker")
        if norm_name(s["company_name_edgar"]) in fb_names:
            hit.append("name")
        if hit:
            sec_overlap.append({"doc_id": s["doc_id"], "matched_on": hit})

    # FinQA vs FinanceBench documents
    fb_doc_keys = collections.defaultdict(set)  # ticker -> years of FinanceBench docs
    for d in fb_info:
        for t in cfg.get(d["company"], []):
            fb_doc_keys[t].add(int(d["doc_period"]))
    q_docs = {q["doc_name"] for q in fb_q}
    q_keys = collections.defaultdict(set)
    q_doc_by_key = collections.defaultdict(list)  # (ticker, year) -> test-question doc_names
    for d in fb_info:
        if d["doc_name"] in q_docs:
            for t in cfg.get(d["company"], []):
                q_keys[t].add(int(d["doc_period"]))
                q_doc_by_key[(t, int(d["doc_period"]))].append(d["doc_name"])
    fulltext_cache: dict[str, set[str]] = {}

    def doc_sentences(name: str) -> set[str]:
        if name not in fulltext_cache:
            from pypdf import PdfReader
            p = ROOT / "documents/financebench_pdfs" / f"{name}.pdf"
            txt = "\n".join((pg.extract_text() or "") for pg in PdfReader(str(p)).pages) if p.exists() else ""
            fulltext_cache[name] = sentences(txt)
        return fulltext_cache[name]
    fb_sents = set()
    for q in fb_q:
        for e in q["evidence"]:
            fb_sents |= sentences(e.get("evidence_text_full_page", ""))
    fb_questions = {" ".join(toks(q["question"])) for q in fb_q}

    rows, summary = [], {}
    for split, d in finqa.items():
        c = collections.Counter()
        for x in d:
            tk, yr = x["filename"].split("/")[0].upper(), int(x["filename"].split("/")[1])
            match = None
            if yr in q_keys.get(tk, ()):
                match = "same_company_year_as_test_question_doc"
            elif yr in fb_doc_keys.get(tk, ()):
                match = "same_company_year_as_other_financebench_doc"
            elif {yr - 1, yr + 1} & q_keys.get(tk, set()):
                match = "adjacent_year_of_test_question_doc"
            elif tk in fb_doc_keys:
                match = "same_company_other_year"
            ex_sents = sentences(" ".join(x["pre_text"] + x["post_text"]))
            shared = len(ex_sents & fb_sents)
            shared_full = 0
            if match == "same_company_year_as_test_question_doc":
                shared_full = max(len(ex_sents & doc_sentences(n)) for n in q_doc_by_key[(tk, yr)])
                if shared_full:
                    c["same_company_year_and_shares_sentences_with_test_doc_fulltext"] += 1
            if shared:
                c["examples_sharing_sentences_with_test_evidence"] += 1
            if " ".join(toks(x["qa"]["question"])) in fb_questions:
                c["identical_question_text"] += 1
            if match:
                c[match] += 1
            if match or shared:
                rows.append({"split": split, "id": x["id"], "ticker": tk, "year": yr,
                             "match_type": match or "", "shared_sentences_with_test_evidence": shared,
                             "shared_sentences_with_test_doc_fulltext": shared_full,
                             "example_sentences": len(ex_sents)})
        summary[split] = dict(c)
    with open(REPORTS / "finqa_financebench_overlap.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "id", "ticker", "year", "match_type",
                                          "shared_sentences_with_test_evidence",
                                          "shared_sentences_with_test_doc_fulltext", "example_sentences"])
        w.writeheader()
        w.writerows(rows)
    res["leakage"] = {
        "financebench_ticker_lookup_check": ticker_check,
        "financebench_companies_without_ticker_lookup": unmapped,
        "sec_dev_vs_financebench_company_overlap": sec_overlap,
        "finqa_vs_financebench": summary,
        "finqa_overlap_rows_written": len(rows),
        "financebench_evidence_sentences_indexed": len(fb_sents),
    }
    log.info("leakage: sec overlap=%d, finqa=%s", len(sec_overlap), summary)


# ---------------------------------------------------------------- 7. licenses
def check_licenses(res: dict) -> None:
    finqa_lic = (RAW / "finqa/github/LICENSE").read_text(encoding="utf-8")
    hf_card = (RAW / "financebench/huggingface/README.md").read_text(encoding="utf-8")
    m = re.search(r"^license:\s*(\S+)", hf_card, flags=re.M)
    res["licenses"] = {
        "finqa": {"license_file_first_line": finqa_lic.strip().splitlines()[0],
                  "copyright_line": next((l for l in finqa_lic.splitlines() if "Copyright" in l), ""),
                  "citation": "Chen et al., FinQA: A Dataset of Numerical Reasoning over Financial Data, EMNLP 2021"},
        "financebench": {"hf_card_license": m.group(1) if m else None,
                         "github_repo_has_license_file": (RAW / "financebench/github/LICENSE").exists(),
                         "citation": "Islam et al., FinanceBench: A New Benchmark for Financial Question Answering, arXiv:2311.11944, 2023"},
        "sec_edgar": {"terms": "EDGAR filings are public records; automated access must follow SEC fair-access policy "
                               "(declared User-Agent, <=10 requests/second).",
                      "policy_url": "https://www.sec.gov/os/accessing-edgar-data"},
    }


# ---------------------------------------------------------------- optional link check
def check_links(res: dict, fb_info: list[dict], fb_q: list[dict]) -> None:
    import requests
    cited = {q["doc_name"] for q in fb_q}
    links = {d["doc_name"]: d["doc_link"] for d in fb_info if d["doc_name"] in cited}
    sec_ua = os.environ.get("SEC_USER_AGENT", "")
    out = {}
    for name, url in sorted(links.items()):
        is_sec = "sec.gov" in url
        if is_sec and "@" not in sec_ua:
            out[name] = {"url": url, "status": "skipped (no SEC_USER_AGENT)"}
            continue
        ua = sec_ua if is_sec else "Mozilla/5.0 (compatible; FinGround-link-check/1.0)"
        try:
            r = requests.get(url, headers={"User-Agent": ua}, timeout=25, stream=True, allow_redirects=True)
            out[name] = {"url": url, "status": r.status_code, "final_url": r.url,
                         "content_type": r.headers.get("Content-Type", "")}
            r.close()
        except Exception as e:
            out[name] = {"url": url, "status": f"error: {type(e).__name__}"}
    res["financebench_doc_links"] = {
        "checked": len(out),
        "status_counts": dict(collections.Counter(str(v["status"]) for v in out.values())),
        "not_ok": {k: v for k, v in out.items() if v["status"] != 200},
    }
    log.info("links: %s", res["financebench_doc_links"]["status_counts"])


# ---------------------------------------------------------------- summary
def write_summary(res: dict) -> None:
    fb, fq, sec, lk = res["financebench"], res["finqa"], res["sec_edgar"], res["leakage"]
    L = [f"# FinGround data validation summary (auto-generated {res['generated_at_utc']})", "",
         f"Manifest: {res['manifest']['rows']} files, {res['manifest']['total_bytes']/1e6:.1f} MB, "
         f"failed (missing / checksum): {len(res['manifest']['files_failed'])}", ""]
    for ds, v in res["manifest"]["by_dataset"].items():
        L.append(f"- {ds}: {v['files']} files, {v['bytes']/1e6:.1f} MB")
    L += ["", "## FinanceBench (final test)",
          f"- records {fb['records']}/150, unique ids {fb['unique_ids']}, missing required fields {fb['missing_required_fields'] or 'none'}",
          f"- cited documents {fb['documents_cited']}, PDFs present {fb['pdfs_present']}, readable {fb['pdfs_readable']}, total pages {fb['total_pages']}",
          f"- evidence items {fb['evidence_items']}: {fb['evidence_status_counts']}",
          f"- GitHub vs Hugging Face differences: {len((fb['github_vs_huggingface'] or {}).get('differences', [])) if fb['github_vs_huggingface'] else 'HF copy unavailable'}",
          "", "## FinQA"]
    for k, v in fq["splits"].items():
        L.append(f"- {k}: {v['records']} (expected {v['expected']}, ok={v['count_ok']}), unique ids {v['unique_ids']}, "
                 f"years {v['year_range'][0]}-{v['year_range'][1]}, program re-execution {v['program_reexecution']}")
    L.append(f"- private_test: {fq['private_test_records']} records, has answers: {fq['private_test_has_answers']}")
    L.append(f"- cross-split: {fq['cross_split']}")
    L += ["", "## SEC EDGAR (dev)", f"- selected {sec['selected']}, downloaded {sec['downloaded']}, failures {len(sec['failures'])}, all checks pass: {sec['all_checks_pass']}"]
    for o in sec["filings"]:
        L.append(f"- {o['doc_id']}: {o['registrant_name_in_file']} | {o['form_in_file']} | period {o['period_in_file']} | "
                 f"FY{o['fiscal_year_focus']} {o['fiscal_period_focus']} | statements {o['statements_found']}")
    L += ["", "## Duplicates", f"- identical files: {res['duplicates']['identical_file_groups'] or 'none'}",
          f"- same company/type/period: {res['duplicates']['same_company_type_period_groups'] or 'none'}",
          "", "## Leakage", f"- SEC dev vs FinanceBench companies: {lk['sec_dev_vs_financebench_company_overlap'] or 'no overlap'}",
          f"- FinQA vs FinanceBench: {lk['finqa_vs_financebench']}",
          f"- FinanceBench companies without ticker lookup: {lk['financebench_companies_without_ticker_lookup'] or 'none'}",
          "", "## Licenses", "```", json.dumps(res["licenses"], indent=2), "```"]
    if "financebench_doc_links" in res:
        L += ["", "## FinanceBench original doc_link check", f"- {res['financebench_doc_links']['status_counts']}"]
    (REPORTS / "validation_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-links", action="store_true")
    args = ap.parse_args()
    REPORTS.mkdir(parents=True, exist_ok=True)
    res = {"generated_at_utc": utc_now()}
    rows = check_manifest(res)
    fb_q, fb_info = check_financebench(res)
    finqa = check_finqa(res)
    sec = check_sec(res)
    check_duplicates(res, rows)
    check_leakage(res, fb_q, fb_info, finqa, sec)
    check_licenses(res)
    if args.check_links:
        check_links(res, fb_info, fb_q)
    write_json(REPORTS / "validation_results.json", res)
    write_summary(res)
    critical = (res["manifest"]["files_failed"] or res["financebench"]["records"] != 150
                or not all(v["count_ok"] for v in res["finqa"]["splits"].values())
                or not res["sec_edgar"]["all_checks_pass"])
    log.info("validation finished; critical problems: %s", bool(critical))
    return 1 if critical else 0


if __name__ == "__main__":
    sys.exit(main())
