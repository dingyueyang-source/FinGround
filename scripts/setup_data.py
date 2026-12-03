"""Download, verify and install the prebuilt FinGround index (normal first-run step).

  python scripts/setup_data.py                      # install the version pinned in the code
  python scripts/setup_data.py --verify-only        # re-hash the installed files, change nothing
  python scripts/setup_data.py --smoke-test         # also run one retrieval query after install
  python scripts/setup_data.py --url <https-url>    # use another mirror of the same archive
  python scripts/setup_data.py --archive <file>     # install from an already downloaded archive
  python scripts/setup_data.py --force              # replace an index of another version (old one kept as backup)

Source of truth: finground_rag/resources/data_release.json (version, URLs, archive SHA-256,
SHA-256 of every file). Download URL precedence: --url, FINGROUND_DATA_URL, manifest "urls".
FINGROUND_DATA_TOKEN, if set, is sent as a Bearer token (private mirrors, e.g. a Hugging Face
dataset); it is never logged. Install target: <FINGROUND_WORK_DIR>/index/<index_name>
(default FinGround_rag/data/index/finground_main). Parsing and embedding are never run here.

Exit codes: 0 ready, 1 error (download / checksum / load failure), 2 conflicting index present.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import sys
import tarfile
import time
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from finground_rag.config import get_settings  # noqa: E402
from finground_rag.data_release import MARKER_NAME, load_release_manifest, read_marker  # noqa: E402

log = logging.getLogger("setup_data")


class SetupError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_files(index_dir: Path, release: dict, deep: bool) -> list[str]:
    """Problems with the installed runtime files (missing, size or hash mismatch)."""
    problems = []
    prefix = release["index_relpath"] + "/"
    for rel, meta in release["files"].items():
        p = index_dir / (rel[len(prefix):] if rel.startswith(prefix) else Path(rel).name)
        if not p.exists():
            problems.append(f"missing {p.name}")
        elif p.stat().st_size != meta["size"]:
            problems.append(f"size mismatch {p.name}: {p.stat().st_size} != {meta['size']}")
        elif deep and sha256(p) != meta["sha256"]:
            problems.append(f"sha256 mismatch {p.name}")
    return problems


def download(urls: list[str], dest: Path, expected_size: int, retries: int = 5) -> str:
    """Stream to dest.part with HTTP Range resume and retries; returns the URL that worked."""
    import requests
    headers = {"User-Agent": "FinGround-setup/1.0"}
    token = os.environ.get("FINGROUND_DATA_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    part = dest.with_suffix(dest.suffix + ".part")
    errors = []
    for url in urls:
        if urlparse(url).scheme not in ("http", "https"):          # file:///... URL or plain local path
            src = Path(url2pathname(urlparse(url).path)) if url.startswith("file:") else Path(url)
            if not src.exists():
                errors.append(f"{url}: file not found")
                continue
            shutil.copyfile(src, part)
            part.replace(dest)
            return url
        for attempt in range(1, retries + 1):
            have = part.stat().st_size if part.exists() else 0
            h = dict(headers)
            if have:
                h["Range"] = f"bytes={have}-"
            try:
                with requests.get(url, headers=h, stream=True, timeout=(15, 120), allow_redirects=True) as r:
                    if r.status_code == 416 and have >= expected_size:       # already complete
                        part.replace(dest)
                        return url
                    if r.status_code in (401, 403, 404):
                        raise SetupError(f"HTTP {r.status_code} (not retried)")
                    r.raise_for_status()
                    mode = "ab" if have and r.status_code == 206 else "wb"
                    done = have if mode == "ab" else 0
                    last = time.time()
                    with open(part, mode) as f:
                        for block in r.iter_content(1 << 20):
                            f.write(block)
                            done += len(block)
                            if time.time() - last > 5:
                                log.info("downloaded %.1f / %.1f MB", done / 1e6, expected_size / 1e6)
                                last = time.time()
                if part.stat().st_size >= expected_size:
                    part.replace(dest)
                    return url
                raise SetupError(f"incomplete download ({part.stat().st_size} of {expected_size} bytes)")
            except SetupError as e:
                if "not retried" in str(e):
                    errors.append(f"{url}: {e}")
                    break
                errors.append(f"{url} attempt {attempt}: {e}")
            except Exception as e:      # network errors: retry with backoff, resume from .part
                errors.append(f"{url} attempt {attempt}: {type(e).__name__}: {e}")
            if attempt < retries:
                wait = min(30, 2 ** attempt)
                log.warning("download failed (%s); retrying in %ds", errors[-1], wait)
                time.sleep(wait)
    raise SetupError("could not download the data bundle:\n  " + "\n  ".join(errors[-6:]))


def safe_extract(archive: Path, target: Path, bundle_name: str) -> Path:
    with tarfile.open(archive, "r:gz") as tar:
        for m in tar.getmembers():
            if not (m.name == bundle_name or m.name.startswith(bundle_name + "/")) or ".." in Path(m.name).parts:
                raise SetupError(f"unexpected path in archive: {m.name!r}")
            if not (m.isfile() or m.isdir()):
                raise SetupError(f"links/devices not allowed in archive: {m.name!r}")
        tar.extractall(target, filter="data")           # Python >= 3.12 safe-extraction filter
    return target / bundle_name


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", help="download URL of the archive (overrides the manifest)")
    ap.add_argument("--archive", help="local path of an already downloaded archive")
    ap.add_argument("--force", action="store_true", help="replace an index of another version (kept as backup)")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--smoke-test", action="store_true", help="run one retrieval query after install")
    ap.add_argument("--keep-archive", action="store_true", help="keep the downloaded .tar.gz")
    ap.add_argument("--prefetch-models", action="store_true",
                    help="also download the embedding + reranker models into the Hugging Face cache "
                         "(for Docker images / offline machines)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("httpx", "huggingface_hub", "sentence_transformers", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    release = load_release_manifest()
    s = get_settings()
    if s.index_name != release["index_name"]:
        log.error("FINGROUND_INDEX_NAME=%s but the data release provides index %s", s.index_name,
                  release["index_name"])
        return 1
    index_dir = s.index_dir
    log.info("data release %s (%d chunks, %d documents) -> %s", release["data_version"],
             release["num_chunks"], release["num_documents"], index_dir)

    marker = read_marker(index_dir) if index_dir.exists() else None
    same_version = bool(marker) and marker.get("data_version") == release["data_version"] \
        and marker.get("archive_sha256") == release["archive"]["sha256"]
    if args.verify_only:
        if not same_version:
            log.error("no installed bundle of version %s at %s", release["data_version"], index_dir)
            return 1
        problems = verify_files(index_dir, release, deep=True)
        for p in problems:
            log.error(p)
        log.info("verify-only: %s", "OK" if not problems else f"{len(problems)} problem(s)")
        return 0 if not problems else 1

    if same_version and not verify_files(index_dir, release, deep=False):
        log.info("data %s already installed and complete; nothing to download", release["data_version"])
        return _final_checks(s, release, args.smoke_test, args.prefetch_models)
    if index_dir.exists() and any(index_dir.iterdir()):
        what = ("an incomplete or modified install of this version" if same_version else
                f"bundle version {marker.get('data_version')}" if marker else "a locally built index (no bundle marker)")
        if not args.force:
            log.error("%s already contains %s. Not mixing data versions: rerun with --force to replace it "
                      "(the old directory is kept as a backup).", index_dir, what)
            return 2
        backup = index_dir.with_name(f"{index_dir.name}.backup-{time.strftime('%Y%m%d-%H%M%S')}")
        index_dir.rename(backup)
        log.warning("moved existing index to %s", backup)

    dl_dir = s.work_dir / "downloads"
    dl_dir.mkdir(parents=True, exist_ok=True)
    archive = dl_dir / release["archive"]["file"]
    try:
        if args.archive:
            archive = Path(args.archive)
            if not archive.exists():
                raise SetupError(f"--archive file not found: {archive}")
        elif not (archive.exists() and sha256(archive) == release["archive"]["sha256"]):
            urls = [u for u in [args.url, os.environ.get("FINGROUND_DATA_URL")] if u] or release["archive"]["urls"]
            if not urls:
                raise SetupError(
                    f"no download URL configured for data {release['data_version']}. Pass --url, set "
                    f"FINGROUND_DATA_URL, or use --archive <file>. (Maintainers: add the published URL to "
                    f"finground_rag/resources/data_release.json.)")
            used = download(urls, archive, release["archive"]["size"])
            log.info("downloaded from %s", used)
        size, digest = archive.stat().st_size, sha256(archive)
        if size != release["archive"]["size"] or digest != release["archive"]["sha256"]:
            if not args.archive:
                archive.unlink(missing_ok=True)
            raise SetupError(f"archive checksum mismatch: sha256 {digest} size {size}; expected "
                             f"{release['archive']['sha256']} size {release['archive']['size']}. "
                             f"The file was rejected (deleted if downloaded).")
        log.info("archive sha256 OK (%s)", digest[:16])

        tmp = s.work_dir / "index" / f".extract-{os.getpid()}"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        try:
            root = safe_extract(archive, tmp, release["bundle_name"])
            problems = []
            for rel, meta in release["files"].items():
                p = root / rel
                if not p.exists():
                    problems.append(f"missing {rel}")
                elif p.stat().st_size != meta["size"] or sha256(p) != meta["sha256"]:
                    problems.append(f"checksum mismatch {rel}")
            # bundle_manifest.json cannot contain its own hash; everything else must be listed
            extra = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} \
                - set(release["files"]) - {"bundle_manifest.json"}
            if extra:
                problems.append(f"unexpected files {sorted(extra)}")
            if problems:
                raise SetupError("bundle content check failed: " + "; ".join(problems))
            log.info("all %d files verified", len(release["files"]))
            staged = root / release["index_relpath"]
            for extra_file in ("documents.jsonl", "bundle_manifest.json", "ATTRIBUTION.md"):
                shutil.copy2(root / extra_file, staged / extra_file)
            (staged / MARKER_NAME).write_text(json.dumps({
                "data_version": release["data_version"], "archive_sha256": release["archive"]["sha256"],
                "corpus_fingerprint": release["corpus_fingerprint"],
                "installed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=2),
                encoding="utf-8")
            index_dir.parent.mkdir(parents=True, exist_ok=True)
            staged.rename(index_dir)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        if not args.archive and not args.keep_archive:
            archive.unlink(missing_ok=True)
    except SetupError as e:
        log.error("%s", e)
        return 1
    return _final_checks(s, release, args.smoke_test, args.prefetch_models)


def _prefetch_models(settings, release: dict) -> None:
    from sentence_transformers import CrossEncoder, SentenceTransformer
    SentenceTransformer(release["embed_model"], revision=release.get("embed_model_revision"), device="cpu")
    CrossEncoder(settings.rerank_model, device="cpu")
    log.info("models cached: %s, %s", release["embed_model"], settings.rerank_model)


def _final_checks(settings, release: dict, smoke: bool, prefetch: bool = False) -> int:
    from finground_rag.data_release import check_installed_index
    from finground_rag.index_store import CorpusIndex
    try:
        idx = CorpusIndex.load(settings.index_dir)   # parts consistent + fingerprint matches chunks
        source = check_installed_index(settings.index_dir, idx.info, release)
    except Exception as e:
        log.error("installed index failed to load: %s: %s", type(e).__name__, e)
        return 1
    log.info("index loads OK: %d chunks, %d documents, model %s (dim %d), source %s",
             idx.info["num_chunks"], idx.info["num_documents"], idx.info["embed_model"],
             idx.info["embed_dim"], source)
    if prefetch:
        _prefetch_models(settings, release)
    if smoke:
        from finground_rag.api import FinGroundRetriever
        r = FinGroundRetriever(settings).retrieve("total net sales", company="Procter & Gamble",
                                                  fiscal_year=2023, top_k=1, rerank=False)
        if not r:
            log.error("smoke test returned no result")
            return 1
        log.info("smoke test OK: %s | %s", r[0].document_id, r[0].locator)
    print(json.dumps({"status": "ready", "data_version": release["data_version"],
                      "index_dir": str(settings.index_dir), "num_chunks": idx.info["num_chunks"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
