"""Package the built index into a versioned, checksummed data bundle (maintainers only).

  python scripts/package_data.py --version 1.0.0
  python scripts/package_data.py --version 1.0.0 --url https://github.com/<org>/<repo>/releases/download/data-v1.0.0/finground_index-v1.0.0.tar.gz

Produces dist/finground_index-v<version>.tar.gz (+ .sha256) containing
  finground_index-v<version>/
    index/<index_name>/{chunks.jsonl, faiss.index, bm25_weights.npz, bm25_vocab.json, index_info.json}
    documents.jsonl        one record per filing: ids, company, form, period, official source URLs, sha256
    ATTRIBUTION.md         sources, licenses, what is / is not included
    bundle_manifest.json   version, build info, size + SHA-256 of every file
and rewrites finground_rag/resources/data_release.json, which setup_data.py uses to
download and verify the bundle. Nothing is re-parsed or re-embedded.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import shutil
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from finground_rag.config import CHUNKER_VERSION, PARSER_VERSION, PROJECT_ROOT, get_settings  # noqa: E402
from finground_rag.data_release import RUNTIME_FILES, release_manifest_path  # noqa: E402
from finground_rag.index_store import CorpusIndex  # noqa: E402

# FinanceBench label fields that must never appear in a packaged chunk
LABEL_FIELDS = ("question", "answer", "evidence", "justification", "financebench_id")
# Local paths must not leak into the bundle: JSON-escaped Windows drive paths ("D:\\Users...")
# or the packaging user's home-folder name. (URLs inside filings such as ".../home/2023..." are fine.)
LOCAL_PATH_RE = re.compile(r"[A-Za-z]:\\\\[A-Za-z]|\b" + re.escape(Path.home().name) + r"\b")

ATTRIBUTION = """# FinGround prebuilt retrieval index — attribution and license

This bundle is a derived search index (text chunks, BM25 weights, embedding vectors) built
by APANPS5560 Group 14 (Columbia University) for non-commercial course research.
Changes made: the source filings were parsed, cleaned (headers/footers/tables of contents
removed), split into chunks and embedded with BAAI/bge-small-en-v1.5.

## Sources

* FinanceBench open-source sample, Patronus AI — the 84 filings (10-K, 10-Q, 8-K, earnings
  releases) cited by its 150 public questions, from https://github.com/patronus-ai/financebench
  (commit cc39aeb4afdf33909ee1412188bf89035950c2eb). Dataset license: CC BY-NC 4.0
  (https://huggingface.co/datasets/PatronusAI/financebench). This derived index is shared under the
  same terms: attribution required, NON-COMMERCIAL use only. Cite: Islam et al., "FinanceBench: A New
  Benchmark for Financial Question Answering", arXiv:2311.11944 (2023). The filings themselves are
  documents of the respective companies; each chunk keeps its source URL.
* U.S. SEC EDGAR — 14 10-K/10-Q filings (public records), https://www.sec.gov/edgar .

## Not included

* No FinanceBench questions, answers, justifications or evidence annotations (evaluation labels).
* No FinQA data. No original PDF/HTML files (each chunk links to its official source URL).
* No model weights (downloaded from Hugging Face at run time), no credentials, no personal data.
"""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def audit(index: CorpusIndex) -> None:
    for c in index.chunks:
        bad = [k for k in LABEL_FIELDS if k in c]
        if bad:
            raise SystemExit(f"refusing to package: chunk {c['chunk_id']} has label fields {bad}")
    for name in RUNTIME_FILES:
        if name.endswith((".jsonl", ".json")):
            text = (index.directory / name).read_text(encoding="utf-8")
            m = LOCAL_PATH_RE.search(text)
            if m:
                raise SystemExit(f"refusing to package: {name} contains a local path ({m.group(0)!r})")


def documents_from_chunks(chunks: list[dict]) -> list[dict]:
    docs: dict[str, dict] = {}
    for c in chunks:
        d = docs.setdefault(c["document_id"], {
            "document_id": c["document_id"], "dataset": c["dataset"], "company": c["company"],
            "ticker": c["ticker"], "cik": c["cik"], "filing_type": c["filing_type"],
            "fiscal_year": c["fiscal_year"], "fiscal_period": c["fiscal_period"],
            "period_end_date": c["period_end_date"], "filing_date": c["filing_date"],
            "accession_number": c["accession_number"], "source_relpath": c["source_path"],
            "source_url": c["source_url"], "original_doc_link": c["original_doc_link"],
            "source_sha256": c["doc_sha256"], "num_chunks": 0})
        d["num_chunks"] += 1
    return [docs[k] for k in sorted(docs)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True, help="data version, e.g. 1.0.0")
    ap.add_argument("--url", action="append", default=[], help="download URL(s) of the archive once published")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "dist"))
    args = ap.parse_args()
    s = get_settings()
    index = CorpusIndex.load(s.index_dir)                       # consistency + fingerprint check
    audit(index)
    name = f"finground_index-v{args.version}"
    out = Path(args.out)
    stage = out / name
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "index" / s.index_name).mkdir(parents=True)
    for f in RUNTIME_FILES:
        shutil.copy2(index.directory / f, stage / "index" / s.index_name / f)
    with open(stage / "documents.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for d in documents_from_chunks(index.chunks):
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
    (stage / "ATTRIBUTION.md").write_text(ATTRIBUTION, encoding="utf-8", newline="\n")
    files = {}
    for p in sorted(stage.rglob("*")):
        if p.is_file():
            files[p.relative_to(stage).as_posix()] = {"size": p.stat().st_size, "sha256": sha256(p)}
    info = index.info
    bundle = {
        "data_version": args.version, "bundle_name": name,
        # no wall-clock time in the bundle: re-packaging the same index gives a byte-identical archive
        "created_utc": index.info["built_at_utc"],
        "index_name": s.index_name, "index_relpath": f"index/{s.index_name}",
        "corpus_fingerprint": info["corpus_fingerprint"], "num_chunks": info["num_chunks"],
        "num_documents": info["num_documents"], "datasets": info["datasets"],
        "embed_model": info["embed_model"], "embed_model_revision": info["embed_model_revision"],
        "embed_dim": info["embed_dim"], "faiss_index_type": info["faiss_index_type"],
        "faiss_version": info["faiss_version"], "bm25_params": info["bm25_params"],
        "parser_version": PARSER_VERSION, "chunker_version": CHUNKER_VERSION,
        "index_built_at_utc": info["built_at_utc"], "license": "CC BY-NC 4.0 (see ATTRIBUTION.md)",
        "files": files,
    }
    (stage / "bundle_manifest.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8", newline="\n")

    # deterministic tar.gz: sorted members, fixed mtime/owner, gzip header without timestamp
    archive = out / f"{name}.tar.gz"
    with open(archive, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0,
                                                   compresslevel=6) as gz, \
            tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for p in [stage] + sorted(stage.rglob("*")):
            ti = tar.gettarinfo(str(p), arcname=p.relative_to(out).as_posix())
            ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = 0, 0, 0, "", ""
            ti.mode = 0o755 if p.is_dir() else 0o644
            if p.is_file():
                with open(p, "rb") as fh:
                    tar.addfile(ti, fh)
            else:
                tar.addfile(ti)
    digest = sha256(archive)
    (out / f"{name}.tar.gz.sha256").write_text(f"{digest}  {archive.name}\n", encoding="utf-8")

    RELEASE_MANIFEST = release_manifest_path()
    old = json.loads(RELEASE_MANIFEST.read_text(encoding="utf-8")) if RELEASE_MANIFEST.exists() else {}
    urls = args.url or ((old.get("archive") or {}).get("urls", []) if old.get("data_version") == args.version else [])
    release = {k: bundle[k] for k in ("data_version", "bundle_name", "index_name", "index_relpath",
                                      "corpus_fingerprint", "num_chunks", "num_documents", "embed_model",
                                      "embed_model_revision", "embed_dim", "license")}
    release["archive"] = {"file": archive.name, "size": archive.stat().st_size, "sha256": digest, "urls": urls}
    release["files"] = files
    RELEASE_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    RELEASE_MANIFEST.write_text(json.dumps(release, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"archive": str(archive), "size_bytes": archive.stat().st_size, "sha256": digest,
                      "files": len(files), "uncompressed_bytes": sum(v["size"] for v in files.values()),
                      "urls": urls}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
