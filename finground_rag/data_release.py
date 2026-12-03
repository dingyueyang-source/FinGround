"""Versioned prebuilt-index release: manifest, installed-bundle marker and version checks.

The release manifest (finground_rag/resources/data_release.json) is part of the code
repository and pins, for one data version: archive file name, download URL(s), SHA-256,
size, the corpus fingerprint and the SHA-256 of every file inside the archive.
`scripts/setup_data.py` installs the archive into Settings.index_dir and writes a marker
(.finground_bundle.json). `check_installed_index` compares that marker with the manifest
so an index from another data version is never used silently.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Optional

from .config import PACKAGE_ROOT

log = logging.getLogger(__name__)
RELEASE_MANIFEST = PACKAGE_ROOT / "resources" / "data_release.json"
MARKER_NAME = ".finground_bundle.json"
RUNTIME_FILES = ("chunks.jsonl", "faiss.index", "bm25_weights.npz", "bm25_vocab.json", "index_info.json")


class IndexVersionMismatchError(RuntimeError):
    pass


def release_manifest_path() -> Path:
    """The pinned manifest in the package, or FINGROUND_RELEASE_MANIFEST (mirrors, tests)."""
    return Path(os.environ.get("FINGROUND_RELEASE_MANIFEST") or RELEASE_MANIFEST)


def load_release_manifest(path: Optional[Path] = None) -> dict:
    return json.loads(Path(path or release_manifest_path()).read_text(encoding="utf-8"))


def read_marker(index_dir: Path) -> Optional[dict]:
    p = Path(index_dir) / MARKER_NAME
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def check_installed_index(index_dir: Path, index_info: dict, release: Optional[dict] = None) -> str:
    """Return "release:<version>" or "local_build"; raise if a bundle of another version is installed."""
    release = release or load_release_manifest()
    marker = read_marker(index_dir)
    if marker is None:
        if index_info.get("corpus_fingerprint") == release["corpus_fingerprint"]:
            return "local_build_matching_release"
        log.warning("using a locally built index (fingerprint %s), not release %s",
                    str(index_info.get("corpus_fingerprint"))[:12], release["data_version"])
        return "local_build"
    if marker.get("data_version") != release["data_version"] or \
            marker.get("archive_sha256") != release["archive"]["sha256"]:
        raise IndexVersionMismatchError(
            f"installed data bundle {marker.get('data_version')} does not match the code's release "
            f"{release['data_version']}. Run: python scripts/setup_data.py --force")
    if index_info.get("corpus_fingerprint") != release["corpus_fingerprint"]:
        raise IndexVersionMismatchError("installed index files do not match the bundle marker "
                                        "(files changed after install). Run: python scripts/setup_data.py --force")
    return f"release:{release['data_version']}"
