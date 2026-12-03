"""Download the FinanceBench open-source sample (150 questions) and its PDFs.

Sources (official):
  * GitHub  https://github.com/patronus-ai/financebench  (questions, doc info, PDFs)
  * Hugging Face  https://huggingface.co/datasets/PatronusAI/financebench  (dataset card
    with the license, and the HF copy of the data, kept for cross-checking)

The GitHub commit is pinned at run time and recorded; every PDF is checked
against the git blob SHA-1 the GitHub tree API reports, so a local file is
only accepted when it is byte-identical to the official repository copy.

Usage:
  python scripts/download_financebench.py            # PDFs cited by the 150 questions
  python scripts/download_financebench.py --all-pdfs # all PDFs in the repository
  python scripts/download_financebench.py --commit <sha>  # reproduce a pinned commit
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DOCS, RAW, SPLITS, RateLimitedSession, get_logger,  # noqa: E402
                    git_blob_sha1, read_jsonl, sha256_file, utc_now, write_json)

REPO = "patronus-ai/financebench"
HF_REPO = "PatronusAI/financebench"
UA = "FinGround-data-prep/1.0 (APANPS5560 course project)"

log = get_logger("download_financebench")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", help="pin a specific GitHub commit sha (default: current main)")
    ap.add_argument("--all-pdfs", action="store_true",
                    help="download every PDF in the repo, not only those cited by the 150 questions")
    ap.add_argument("--skip-hf", action="store_true", help="skip the Hugging Face copy")
    args = ap.parse_args()

    http = RateLimitedSession(UA, min_interval=0.2, logger=log)
    out_raw = RAW / "financebench"
    out_pdf = DOCS / "financebench_pdfs"
    out_test = SPLITS / "test_final" / "financebench"
    for d in (out_raw / "github" / "data", out_pdf, out_test):
        d.mkdir(parents=True, exist_ok=True)

    # 1. pin commit and read the tree (paths, sizes, blob shas)
    commit = args.commit or http.get(f"https://api.github.com/repos/{REPO}/commits/main").json()["sha"]
    tree = http.get(f"https://api.github.com/repos/{REPO}/git/trees/{commit}?recursive=1").json()
    if tree.get("truncated"):
        log.error("GitHub tree listing truncated; cannot verify all files")
        return 1
    blobs = {t["path"]: t for t in tree["tree"] if t["type"] == "blob"}
    raw_base = f"https://raw.githubusercontent.com/{REPO}/{commit}"
    log.info("FinanceBench commit %s: %d blobs", commit, len(blobs))

    prov = {"source": f"https://github.com/{REPO}", "commit": commit,
            "downloaded_at_utc": utc_now(), "files": [], "pdf_failures": []}

    def fetch(path: str, dest):
        meta = blobs[path]
        if dest.exists() and git_blob_sha1(dest) == meta["sha"]:
            status = "already_present_verified"
        else:
            http.download(f"{raw_base}/{quote(path)}", dest)
            if git_blob_sha1(dest) != meta["sha"]:
                dest.unlink()
                raise RuntimeError(f"git blob sha mismatch for {path}")
            status = "downloaded_verified"
        return {"repo_path": path, "url": f"{raw_base}/{quote(path)}",
                "local_path": str(dest.relative_to(RAW.parent)).replace("\\", "/"),
                "bytes": dest.stat().st_size, "git_blob_sha1": meta["sha"],
                "sha256": sha256_file(dest), "status": status}

    # 2. metadata files (questions, document information, README)
    for path in ("README.md", "data/financebench_open_source.jsonl",
                 "data/financebench_document_information.jsonl"):
        prov["files"].append(fetch(path, out_raw / "github" / path))

    questions = read_jsonl(out_raw / "github/data/financebench_open_source.jsonl")
    cited = {q["doc_name"] for q in questions}
    for q in questions:
        for ev in q.get("evidence") or []:
            if ev.get("doc_name"):
                cited.add(ev["doc_name"])
    repo_pdfs = {p[len("pdfs/"):-len(".pdf")] for p in blobs if p.startswith("pdfs/") and p.endswith(".pdf")}
    wanted = sorted(repo_pdfs if args.all_pdfs else cited)
    log.info("questions=%d, cited documents=%d, PDFs in repo=%d, to fetch=%d",
             len(questions), len(cited), len(repo_pdfs), len(wanted))

    # 3. PDFs
    for i, name in enumerate(wanted, 1):
        path = f"pdfs/{name}.pdf"
        if path not in blobs:
            prov["pdf_failures"].append({"doc_name": name, "reason": "not present in official repo pdfs/ folder"})
            log.warning("[%d/%d] %s: not in repo", i, len(wanted), name)
            continue
        try:
            rec = fetch(path, out_pdf / f"{name}.pdf")
            rec["doc_name"] = name
            prov["files"].append(rec)
            log.info("[%d/%d] %s %s (%d bytes)", i, len(wanted), name, rec["status"], rec["bytes"])
        except Exception as e:  # record, never substitute
            prov["pdf_failures"].append({"doc_name": name, "reason": str(e)})
            log.error("[%d/%d] %s FAILED: %s", i, len(wanted), name, e)
    prov["cited_doc_names"] = sorted(cited)
    prov["repo_pdf_count"] = len(repo_pdfs)
    prov["mode"] = "all_pdfs" if args.all_pdfs else "cited_by_open_source_questions"

    # 4. Hugging Face copy (dataset card carries the license)
    hf = {"source": f"https://huggingface.co/datasets/{HF_REPO}", "files": []}
    if not args.skip_hf:
        try:
            info = http.get(f"https://huggingface.co/api/datasets/{HF_REPO}").json()
            hf["revision"] = info.get("sha")
            hf["card_license"] = (info.get("cardData") or {}).get("license")
            for sib in info.get("siblings", []):
                fn = sib["rfilename"]
                if fn.startswith(".git"):
                    continue
                url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{hf['revision']}/{quote(fn)}"
                dest = out_raw / "huggingface" / fn
                http.download(url, dest)
                hf["files"].append({"repo_path": fn, "url": url, "bytes": dest.stat().st_size,
                                    "sha256": sha256_file(dest),
                                    "local_path": str(dest.relative_to(RAW.parent)).replace("\\", "/")})
                log.info("HF %s (%d bytes)", fn, dest.stat().st_size)
        except Exception as e:
            hf["error"] = str(e)
            log.error("Hugging Face download failed: %s", e)
    prov["huggingface"] = hf
    write_json(out_raw / "_provenance.json", prov)

    # 5. final test split: byte-identical copies, plus a lock notice
    for fn in ("financebench_open_source.jsonl", "financebench_document_information.jsonl"):
        shutil.copyfile(out_raw / "github/data" / fn, out_test / fn)
    (out_test / "LOCKED_FINAL_TEST_README.md").write_text(
        "# FinanceBench open-source sample: FINAL TEST ONLY\n\n"
        "These 150 questions, answers, justifications and evidence annotations are the\n"
        "FinGround final test set. Do NOT use them for prompt engineering, hyper-parameter\n"
        "tuning, retrieval tuning, fine-tuning or any other development decision.\n"
        "Building the document index over the FinanceBench PDFs is allowed; reading these\n"
        "questions/answers/evidence during development is not.\n\n"
        f"Source: https://github.com/{REPO} (commit {commit}); license CC BY-NC 4.0 per the\n"
        f"Hugging Face dataset card https://huggingface.co/datasets/{HF_REPO}.\n"
        "Files are byte-identical copies of raw/financebench/github/data/.\n",
        encoding="utf-8")

    n_ok = sum(1 for f in prov["files"] if f["repo_path"].startswith("pdfs/"))
    log.info("done: %d PDFs verified, %d failures", n_ok, len(prov["pdf_failures"]))
    return 0 if not prov["pdf_failures"] else 2


if __name__ == "__main__":
    sys.exit(main())
