"""Download the official FinQA dataset (Chen et al., EMNLP 2021).

Source: https://github.com/czyssrs/FinQA (linked from https://finqasite.github.io/)
Files are fetched at a pinned commit and checked against the git blob SHA-1
from the GitHub tree API (byte-identical to the official repository).

Split layout produced (copies are byte-identical, splits are never merged):
  raw/finqa/github/dataset/{train,dev,test,private_test}.json   original files
  splits/train/finqa/train.json        -> embedding fine-tuning (proposal)
  splits/validation/finqa/dev.json     -> tuning / development
  splits/test_calc/finqa/test.json     -> calculation test with supplied evidence
  private_test.json has no gold answers (leaderboard split); it stays in raw/ only.

Usage:  python scripts/download_finqa.py [--commit <sha>]
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (RAW, SPLITS, RateLimitedSession, get_logger,  # noqa: E402
                    git_blob_sha1, sha256_file, utc_now, write_json)

REPO = "czyssrs/FinQA"
UA = "FinGround-data-prep/1.0 (APANPS5560 course project)"
FILES = ["LICENSE", "README.md", "dataset/train.json", "dataset/dev.json",
         "dataset/test.json", "dataset/private_test.json"]
SPLIT_COPIES = {"dataset/train.json": SPLITS / "train/finqa/train.json",
                "dataset/dev.json": SPLITS / "validation/finqa/dev.json",
                "dataset/test.json": SPLITS / "test_calc/finqa/test.json"}

log = get_logger("download_finqa")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit")
    args = ap.parse_args()
    http = RateLimitedSession(UA, min_interval=0.2, logger=log)
    commit = args.commit or http.get(f"https://api.github.com/repos/{REPO}/commits/main").json()["sha"]
    tree = http.get(f"https://api.github.com/repos/{REPO}/git/trees/{commit}?recursive=1").json()
    blobs = {t["path"]: t for t in tree["tree"] if t["type"] == "blob"}
    raw_base = f"https://raw.githubusercontent.com/{REPO}/{commit}"
    out = RAW / "finqa" / "github"
    prov = {"source": f"https://github.com/{REPO}", "project_site": "https://finqasite.github.io/",
            "commit": commit, "downloaded_at_utc": utc_now(), "files": [], "failures": []}

    for path in FILES:
        dest = out / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            if not (dest.exists() and git_blob_sha1(dest) == blobs[path]["sha"]):
                http.download(f"{raw_base}/{path}", dest)
            if git_blob_sha1(dest) != blobs[path]["sha"]:
                raise RuntimeError("git blob sha mismatch")
            prov["files"].append({"repo_path": path, "url": f"{raw_base}/{path}",
                                  "local_path": str(dest.relative_to(RAW.parent)).replace("\\", "/"),
                                  "bytes": dest.stat().st_size, "git_blob_sha1": blobs[path]["sha"],
                                  "sha256": sha256_file(dest)})
            log.info("%s ok (%d bytes)", path, dest.stat().st_size)
        except Exception as e:
            prov["failures"].append({"repo_path": path, "reason": str(e)})
            log.error("%s FAILED: %s", path, e)

    for src, dst in SPLIT_COPIES.items():
        if (out / src).exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(out / src, dst)
    write_json(RAW / "finqa" / "_provenance.json", prov)
    log.info("done: %d files, %d failures", len(prov["files"]), len(prov["failures"]))
    return 0 if not prov["failures"] else 2


if __name__ == "__main__":
    sys.exit(main())
