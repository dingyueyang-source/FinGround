"""Shared helpers for the FinGround data-preparation scripts.

All paths are resolved relative to the FinGround_data root (the parent of this
scripts/ folder), so the scripts can be run from any working directory.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

# Copied from the Phase-1 FinGround_data/scripts. Change for the code repository: the data
# folder is the same one the retriever uses (FINGROUND_DATA_DIR, see finground_rag/config.py),
# and the selection configs live in data_pipeline/config/ inside the repository.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from finground_rag.config import get_settings  # noqa: E402

ROOT = get_settings().data_root
RAW = ROOT / "raw"
DOCS = ROOT / "documents"
SPLITS = ROOT / "splits"
MANIFEST = ROOT / "manifest"
REPORTS = ROOT / "reports"
LOGS = ROOT / "logs"
CONFIG = Path(__file__).resolve().parent.parent / "config"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_logger(name: str) -> logging.Logger:
    LOGS.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh = logging.FileHandler(LOGS / f"{name}.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_sha1(path: Path) -> str:
    """SHA-1 of a file computed the way git does for blobs.

    Comparing it with the blob sha listed by the GitHub tree API proves the
    local file is byte-identical to the file in the official repository.
    """
    data = path.read_bytes()
    h = hashlib.sha1()
    h.update(b"blob %d\0" % len(data))
    h.update(data)
    return h.hexdigest()


class RateLimitedSession:
    """requests.Session with a minimum interval between calls and retries.

    Retries use exponential backoff on network errors, 429 and 5xx responses.
    A 403 is NOT retried: it usually means an access policy refusal, and we do
    not try to work around access restrictions.
    """

    def __init__(self, user_agent: str, min_interval: float = 0.0,
                 max_retries: int = 4, timeout: float = 120.0,
                 logger: logging.Logger | None = None):
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": user_agent,
                               "Accept-Encoding": "gzip, deflate"})
        self.min_interval = min_interval
        self.max_retries = max_retries
        self.timeout = timeout
        self._last = 0.0
        self.log = logger or logging.getLogger("http")

    def get(self, url: str, **kw) -> requests.Response:
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                r = self.s.get(url, timeout=self.timeout, **kw)
            except requests.RequestException as e:  # network error
                last_exc = e
                self.log.warning("GET %s failed (attempt %d/%d): %s",
                                 url, attempt, self.max_retries, e)
            else:
                if r.status_code == 200:
                    return r
                if r.status_code in (429, 500, 502, 503, 504):
                    self.log.warning("GET %s -> HTTP %d (attempt %d/%d)",
                                     url, r.status_code, attempt, self.max_retries)
                    last_exc = requests.HTTPError(f"HTTP {r.status_code}")
                else:
                    r.raise_for_status()
                    return r
            time.sleep(min(60, 2 ** attempt))
        raise RuntimeError(f"GET {url} failed after {self.max_retries} attempts: {last_exc}")

    def download(self, url: str, dest: Path) -> int:
        """Download url to dest atomically (temp file then rename)."""
        r = self.get(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(r.content)
        os.replace(tmp, dest)
        return len(r.content)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
