"""End-to-end tests of scripts/package_data.py + scripts/setup_data.py on a tiny synthetic index
(no network, no models): install, skip when present, tamper detection, version conflict,
bad URL, corrupt archive, HTTP download."""
import functools
import hashlib
import http.server
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import faiss
import numpy as np
import pytest

from finground_rag.bm25 import BM25Index, tokenize
from finground_rag.data_release import IndexVersionMismatchError, check_installed_index
from finground_rag.index_store import INDEX_FORMAT, _write_faiss, corpus_fingerprint

ROOT = Path(__file__).resolve().parent.parent
TEXTS = ["Net sales were $82,006 million in fiscal 2023", "Capital expenditures of $5,071 million",
         "Total deposits at year end"]


def _make_index(index_dir: Path) -> None:
    index_dir.mkdir(parents=True)
    chunks = []
    for i, t in enumerate(TEXTS):
        chunks.append({"chunk_id": f"sec_TEST::{i:05d}", "document_id": "sec_TEST", "dataset": "sec_edgar",
                       "company": "TEST CORP", "text": t, "context_header": "TEST CORP | 10-K",
                       "content_hash": hashlib.sha1(t.encode()).hexdigest(), "source_path": "documents/x.htm",
                       "source_url": "https://www.sec.gov/x", "original_doc_link": None, "ticker": "TST",
                       "cik": "1", "filing_type": "10-K", "fiscal_year": 2023, "fiscal_period": "FY",
                       "period_end_date": "2023-12-31", "filing_date": "2024-02-01", "accession_number": "a",
                       "doc_sha256": "0" * 64})
    with open(index_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    vecs = np.random.default_rng(0).random((3, 4)).astype("float32")
    idx = faiss.IndexFlatIP(4)
    idx.add(vecs)
    _write_faiss(idx, index_dir / "faiss.index")
    bm = BM25Index.build([tokenize(t) for t in TEXTS])
    bm.save(index_dir)
    (index_dir / "index_info.json").write_text(json.dumps({
        "index_format": INDEX_FORMAT, "index_name": "finground_main", "datasets": ["sec_edgar"],
        "embed_model": "test/model", "embed_model_revision": "r", "embed_dim": 4,
        "embed_query_instruction": "", "faiss_index_type": "IndexFlatIP", "faiss_version": faiss.__version__,
        "bm25_params": bm.params, "num_chunks": 3, "num_documents": 1,
        "corpus_fingerprint": corpus_fingerprint(chunks), "built_at_utc": "2026-01-01T00:00:00Z"}),
        encoding="utf-8")


def _run(script: str, env: dict, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / script), *args],
                          env={**os.environ, **env}, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=300)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    base = tmp_path_factory.mktemp("rel")
    _make_index(base / "build" / "index" / "finground_main")
    env = {"FINGROUND_WORK_DIR": str(base / "build"), "FINGROUND_RELEASE_MANIFEST": str(base / "release.json"),
           "FINGROUND_INDEX_NAME": "finground_main"}
    p = _run("package_data.py", env, "--version", "9.9.9", "--out", str(base / "dist"))
    assert p.returncode == 0, p.stderr
    archive = base / "dist" / "finground_index-v9.9.9.tar.gz"
    assert archive.exists()
    return {"base": base, "archive": archive, "manifest": base / "release.json"}


def _env(bundle, work: Path) -> dict:
    return {"FINGROUND_WORK_DIR": str(work), "FINGROUND_RELEASE_MANIFEST": str(bundle["manifest"]),
            "FINGROUND_INDEX_NAME": "finground_main"}


def test_install_then_skip_then_verify(bundle, tmp_path):
    env = _env(bundle, tmp_path / "w")
    p = _run("setup_data.py", env, "--url", bundle["archive"].as_uri())
    assert p.returncode == 0, p.stderr
    idx = tmp_path / "w" / "index" / "finground_main"
    assert (idx / ".finground_bundle.json").exists() and (idx / "documents.jsonl").exists()
    assert not (tmp_path / "w" / "downloads" / bundle["archive"].name).exists()   # archive removed after install
    again = _run("setup_data.py", env)                      # no URL needed: already installed
    assert again.returncode == 0 and "already installed" in again.stderr
    assert _run("setup_data.py", env, "--verify-only").returncode == 0


def test_tampered_install_is_detected_and_force_replaces(bundle, tmp_path):
    env = _env(bundle, tmp_path / "w")
    assert _run("setup_data.py", env, "--archive", str(bundle["archive"])).returncode == 0
    chunks = tmp_path / "w" / "index" / "finground_main" / "chunks.jsonl"
    with open(chunks, "a", encoding="utf-8") as f:
        f.write("\n")
    assert _run("setup_data.py", env, "--verify-only").returncode == 1
    assert _run("setup_data.py", env).returncode == 2               # will not silently reuse / mix
    p = _run("setup_data.py", env, "--archive", str(bundle["archive"]), "--force")
    assert p.returncode == 0, p.stderr
    assert list((tmp_path / "w" / "index").glob("finground_main.backup-*"))


def test_bad_url_and_missing_url_fail_clearly(bundle, tmp_path):
    env = _env(bundle, tmp_path / "w")
    p = _run("setup_data.py", env, "--url", (tmp_path / "nope.tar.gz").as_uri())
    assert p.returncode == 1 and "could not download" in p.stderr
    p = _run("setup_data.py", env)                           # manifest has no URL
    assert p.returncode == 1 and "no download URL configured" in p.stderr
    assert not (tmp_path / "w" / "index" / "finground_main").exists()


def test_corrupt_archive_rejected(bundle, tmp_path):
    bad = tmp_path / "bad.tar.gz"
    data = bytearray(bundle["archive"].read_bytes())
    data[len(data) // 2] ^= 0xFF
    bad.write_bytes(bytes(data))
    p = _run("setup_data.py", _env(bundle, tmp_path / "w"), "--archive", str(bad))
    assert p.returncode == 1 and "checksum mismatch" in p.stderr
    assert not (tmp_path / "w" / "index" / "finground_main").exists()


def test_http_download(bundle, tmp_path):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(bundle["archive"].parent))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/{bundle['archive'].name}"
        p = _run("setup_data.py", _env(bundle, tmp_path / "w"), "--url", url)
        assert p.returncode == 0, p.stderr
        p404 = _run("setup_data.py", _env(bundle, tmp_path / "w2"), "--url", url + ".missing")
        assert p404.returncode == 1 and "HTTP 404" in p404.stderr
    finally:
        srv.shutdown()


def test_retriever_rejects_other_data_version(bundle, tmp_path):
    env = _env(bundle, tmp_path / "w")
    assert _run("setup_data.py", env, "--archive", str(bundle["archive"])).returncode == 0
    idx = tmp_path / "w" / "index" / "finground_main"
    info = json.loads((idx / "index_info.json").read_text(encoding="utf-8"))
    release = json.loads(bundle["manifest"].read_text(encoding="utf-8"))
    assert check_installed_index(idx, info, release) == "release:9.9.9"
    newer = {**release, "data_version": "10.0.0", "archive": {**release["archive"], "sha256": "f" * 64}}
    with pytest.raises(IndexVersionMismatchError):
        check_installed_index(idx, info, newer)
