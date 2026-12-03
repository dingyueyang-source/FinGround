"""Download selected 10-K / 10-Q filings from SEC EDGAR for FinGround development.

Follows the SEC "Accessing EDGAR Data" fair-access policy
(https://www.sec.gov/os/accessing-edgar-data):
  * a declared User-Agent with a contact e-mail is REQUIRED; pass it with
    --user-agent "Name Surname you@university.edu" or the SEC_USER_AGENT
    environment variable. The script refuses to run without one.
  * at most 5 requests per second (SEC limit is 10/s), retries with backoff
    on 429/5xx, no retry and no workaround on 403.

Selection comes from config/sec_filings_selection.json (cik + form + report date
as lookup keys only). All recorded metadata is taken from the official
submissions API (data.sec.gov) and the filing index, then cross-checked against
the dei: cover-page tags in the downloaded inline-XBRL document.

Per filing it saves, under documents/sec_edgar/<TICKER>_<FORM>_<REPORTDATE>/ :
  <primary document>.htm   the filing as filed (inline XBRL HTML)
  index.json               EDGAR filing index (file list of the accession)
  Financial_Report.xlsx    EDGAR-rendered XBRL statements, when EDGAR provides it

Usage:
  set SEC_USER_AGENT=Your Name your.email@example.edu
  python scripts/download_sec_edgar.py
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CONFIG, DOCS, RAW, SPLITS, RateLimitedSession, get_logger,  # noqa: E402
                    sha256_file, utc_now, write_json)

log = get_logger("download_sec_edgar")
DEI_TAGS = ["DocumentType", "DocumentPeriodEndDate", "EntityRegistrantName",
            "EntityCentralIndexKey", "DocumentFiscalYearFocus", "DocumentFiscalPeriodFocus",
            "TradingSymbol", "AmendmentFlag", "CurrentFiscalYearEndDate"]


def extract_dei(path: Path) -> dict:
    """Read cover-page dei: facts from an inline-XBRL document (first occurrence)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    out = {}
    for tag in DEI_TAGS:
        m = re.search(r'<ix:nonNumeric\b([^>]*\bname="dei:%s"[^>]*)>(.*?)</ix:nonNumeric>' % tag,
                      text, flags=re.S | re.I)
        if m:
            val = re.sub(r"<[^>]+>", " ", m.group(2))
            out[tag] = re.sub(r"\s+", " ", html.unescape(val)).strip()
            if tag == "DocumentPeriodEndDate":
                # Cover pages often tag only "January 28" and put the year in another
                # tag; the XBRL context of this fact carries the full end date.
                ctx = re.search(r'contextRef="([^"]+)"', m.group(1))
                if ctx:
                    c = re.search(r'<xbrli:context\b[^>]*\bid="%s"[^>]*>(.*?)</xbrli:context>'
                                  % re.escape(ctx.group(1)), text, flags=re.S | re.I)
                    if c:
                        e = re.search(r"<xbrli:endDate>\s*([0-9-]+)\s*</xbrli:endDate>", c.group(1))
                        if e:
                            out["DocumentPeriodEndDate_context_endDate"] = e.group(1)
    return out


def parse_date(s: str | None) -> str | None:
    if not s:
        return None
    s = s.replace(" ", " ").strip().rstrip(".")
    for fmt in ("%B %d, %Y", "%B %d %Y", "%Y-%m-%d", "%m/%d/%Y", "%b %d, %Y", "%b. %d, %Y"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def submissions_rows(http: RateLimitedSession, cik: int, save_dir: Path) -> tuple[dict, list[dict]]:
    url = f"https://data.sec.gov/submissions/CIK{cik:010d}.json"
    sub = http.get(url).json()
    (save_dir / f"CIK{cik:010d}.json").write_text(json.dumps(sub), encoding="utf-8")
    pages = [sub["filings"]["recent"]]
    for f in sub["filings"].get("files", []):
        older = http.get(f"https://data.sec.gov/submissions/{f['name']}").json()
        (save_dir / f["name"]).write_text(json.dumps(older), encoding="utf-8")
        pages.append(older)
    rows = []
    for p in pages:
        keys = list(p.keys())
        for i in range(len(p["accessionNumber"])):
            rows.append({k: p[k][i] for k in keys})
    return sub, rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user-agent", default=os.environ.get("SEC_USER_AGENT"))
    ap.add_argument("--config", default=str(CONFIG / "sec_filings_selection.json"))
    args = ap.parse_args()
    ua = (args.user_agent or "").strip()
    if "@" not in ua:
        log.error("SEC requires a declared User-Agent with a contact e-mail. "
                  "Set SEC_USER_AGENT='Name email@domain' or pass --user-agent.")
        return 1

    http = RateLimitedSession(ua, min_interval=0.2, logger=log)  # <= 5 req/s
    sel = json.loads(Path(args.config).read_text(encoding="utf-8"))["filings"]
    sub_dir = RAW / "sec_edgar" / "submissions"
    sub_dir.mkdir(parents=True, exist_ok=True)
    out_root = DOCS / "sec_edgar"
    prov = {"source": "https://www.sec.gov/edgar", "api": "https://data.sec.gov/submissions/",
            "policy": "https://www.sec.gov/os/accessing-edgar-data",
            "rate_limit": "<= 5 requests/second", "downloaded_at_utc": utc_now(),
            "filings": [], "failures": []}
    cache: dict[int, tuple[dict, list[dict]]] = {}

    # official ticker <-> CIK reference list (used by the leakage audit)
    tick_url = "https://www.sec.gov/files/company_tickers.json"
    try:
        http.download(tick_url, RAW / "sec_edgar" / "company_tickers.json")
        prov["company_tickers"] = {"url": tick_url, "sha256": sha256_file(RAW / "sec_edgar" / "company_tickers.json")}
    except Exception as e:
        prov["failures"].append({"selection": "company_tickers.json", "reason": str(e)})
        log.error("company_tickers.json FAILED: %s", e)

    for item in sel:
        cik, form, rdate, ticker = item["cik"], item["form"], item["report_date"], item["ticker"]
        label = f"{ticker}_{form}_{rdate}"
        try:
            if cik not in cache:
                cache[cik] = submissions_rows(http, cik, sub_dir)
            sub, rows = cache[cik]
            hits = [r for r in rows if r["form"] == form and r["reportDate"] == rdate]
            if len(hits) != 1:
                raise RuntimeError(f"expected exactly 1 {form} with reportDate {rdate}, found {len(hits)}")
            r = hits[0]
            acc = r["accessionNumber"]
            acc_nd = acc.replace("-", "")
            base = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc_nd}"
            folder = out_root / label
            folder.mkdir(parents=True, exist_ok=True)

            idx_url = f"{base}/index.json"
            http.download(idx_url, folder / "index.json")
            idx_names = {x["name"] for x in json.loads((folder / "index.json").read_text(encoding="utf-8"))["directory"]["item"]}
            doc_url = f"{base}/{r['primaryDocument']}"
            if not (folder / r["primaryDocument"]).exists():  # filings are immutable once filed
                http.download(doc_url, folder / r["primaryDocument"])
            files = [{"role": "primary_document", "url": doc_url,
                      "local_path": str((folder / r["primaryDocument"]).relative_to(RAW.parent)).replace("\\", "/"),
                      "bytes": (folder / r["primaryDocument"]).stat().st_size,
                      "sha256": sha256_file(folder / r["primaryDocument"])},
                     {"role": "filing_index", "url": idx_url,
                      "local_path": str((folder / "index.json").relative_to(RAW.parent)).replace("\\", "/"),
                      "bytes": (folder / "index.json").stat().st_size,
                      "sha256": sha256_file(folder / "index.json")}]
            if "Financial_Report.xlsx" in idx_names:
                x_url = f"{base}/Financial_Report.xlsx"
                if not (folder / "Financial_Report.xlsx").exists():
                    http.download(x_url, folder / "Financial_Report.xlsx")
                files.append({"role": "xbrl_financial_report", "url": x_url,
                              "local_path": str((folder / "Financial_Report.xlsx").relative_to(RAW.parent)).replace("\\", "/"),
                              "bytes": (folder / "Financial_Report.xlsx").stat().st_size,
                              "sha256": sha256_file(folder / "Financial_Report.xlsx")})

            dei = extract_dei(folder / r["primaryDocument"])
            checks = {
                "form_matches_dei": dei.get("DocumentType") == form,
                "period_matches_dei": (dei.get("DocumentPeriodEndDate_context_endDate")
                                       or parse_date(dei.get("DocumentPeriodEndDate"))) == rdate,
                "cik_matches_dei": dei.get("EntityCentralIndexKey", "").lstrip("0") == str(cik),
                "not_amendment": dei.get("AmendmentFlag", "").lower() in ("false", ""),
            }
            rec = {"doc_id": f"sec_{label}", "ticker_lookup_key": ticker, "cik": cik,
                   "company_name_edgar": sub.get("name"), "tickers_edgar": sub.get("tickers"),
                   "sic": sub.get("sic"), "sic_description": sub.get("sicDescription"),
                   "fiscal_year_end_mmdd": sub.get("fiscalYearEnd"),
                   "form": r["form"], "accession_number": acc, "filing_date": r["filingDate"],
                   "report_date": r["reportDate"], "acceptance_datetime": r.get("acceptanceDateTime"),
                   "primary_document": r["primaryDocument"], "is_inline_xbrl": r.get("isInlineXBRL"),
                   "filing_index_url": f"{base}/{acc}-index.htm", "dei": dei, "checks": checks,
                   "files": files}
            prov["filings"].append(rec)
            log.info("%s -> %s filed %s, %d files, checks=%s", label, acc, r["filingDate"], len(files), checks)
        except Exception as e:  # record the real reason; never substitute another filing
            prov["failures"].append({"selection": item, "reason": str(e)})
            log.error("%s FAILED: %s", label, e)

    write_json(RAW / "sec_edgar" / "_provenance.json", prov)
    dev = SPLITS / "dev" / "sec_edgar" / "sec_dev_documents.jsonl"
    dev.parent.mkdir(parents=True, exist_ok=True)
    with open(dev, "w", encoding="utf-8") as f:
        for rec in prov["filings"]:
            f.write(json.dumps({k: rec[k] for k in ("doc_id", "company_name_edgar", "cik", "form",
                                                     "report_date", "filing_date", "accession_number")}
                               | {"primary_document_path": rec["files"][0]["local_path"]},
                               ensure_ascii=False) + "\n")
    log.info("done: %d filings, %d failures", len(prov["filings"]), len(prov["failures"]))
    return 0 if not prov["failures"] else 2


if __name__ == "__main__":
    sys.exit(main())
