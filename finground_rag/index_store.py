"""Persistent corpus index: chunk metadata + FAISS + BM25, kept in lock-step.

Directory layout (Settings.index_dir):
  chunks.jsonl          chunk records; line i  <->  FAISS vector id i  <->  BM25 row i
  faiss.index           IndexFlatIP over L2-normalised embeddings (exact cosine search)
  bm25_weights.npz      sparse BM25 weights; bm25_vocab.json
  index_info.json       model name/revision/dimension, counts, corpus fingerprint, build time

Building is idempotent: the index is always rebuilt from the full chunk set (never
appended), chunk ids must be unique, and if the corpus fingerprint and model are unchanged
the build is skipped. Embeddings come from a content-hash cache, so re-runs are cheap.
The new index is written to a temporary directory and swapped in at the end.
"""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import faiss
import numpy as np

from .bm25 import BM25Index, tokenize
from .config import Settings
from .corpus import load_chunks
from .embedding import Embedder, EmbeddingCache, model_revision

log = logging.getLogger(__name__)
INDEX_FORMAT = 1


class IndexNotFoundError(FileNotFoundError):
    pass


class IndexCorruptError(RuntimeError):
    pass


def _write_faiss(index: faiss.Index, path: Path) -> None:
    # faiss.write_index uses C fopen, which fails on non-ASCII Windows paths (e.g. this
    # project lives under a Chinese folder name), so serialise in memory and let Python write.
    faiss.serialize_index(index).tofile(str(path))


def _read_faiss(path: Path) -> faiss.Index:
    return faiss.deserialize_index(np.fromfile(str(path), dtype=np.uint8))


def index_text(chunk: dict) -> str:
    """Text that is embedded and BM25-indexed: context header (company, form, year, section) + chunk."""
    return chunk["context_header"] + "\n" + chunk["text"]


def corpus_fingerprint(chunks: list[dict]) -> str:
    h = hashlib.sha1()
    for c in chunks:
        h.update(f"{c['chunk_id']}\t{c['content_hash']}\n".encode("utf-8"))
    return h.hexdigest()


def build_index(settings: Settings, datasets: Iterable[str], force: bool = False) -> dict:
    datasets = tuple(sorted(datasets))
    chunks = load_chunks(settings, datasets)
    if not chunks:
        raise ValueError(f"no chunks found for {datasets} in {settings.chunks_dir}; run parse_documents.py first")
    ids = [c["chunk_id"] for c in chunks]
    if len(ids) != len(set(ids)):
        dup = [k for k in set(ids) if ids.count(k) > 1][:5]
        raise ValueError(f"duplicate chunk ids, refusing to build: {dup}")
    fp = corpus_fingerprint(chunks)
    info_path = settings.index_dir / "index_info.json"
    if not force and info_path.exists():
        old = json.loads(info_path.read_text(encoding="utf-8"))
        if old.get("corpus_fingerprint") == fp and old.get("embed_model") == settings.embed_model \
                and old.get("index_format") == INDEX_FORMAT:
            log.info("index up to date (%d chunks, fingerprint %s); skipping build", len(chunks), fp[:12])
            return {**old, "status": "skipped_unchanged"}

    t0 = time.time()
    texts = [index_text(c) for c in chunks]
    embedder = Embedder(settings.embed_model, settings.embed_query_instruction, settings.embed_batch_size)
    cache = EmbeddingCache(settings.embed_cache_dir, settings.embed_model)
    vecs = cache.get_or_compute([hashlib.sha1(t.encode("utf-8")).hexdigest() for t in texts], texts, embedder)
    t1 = time.time()
    findex = faiss.IndexFlatIP(embedder.dim)
    findex.add(vecs)
    bm25 = BM25Index.build([tokenize(t) for t in texts])
    t2 = time.time()

    tmp = settings.index_dir.with_name(settings.index_dir.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    with open(tmp / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    _write_faiss(findex, tmp / "faiss.index")
    bm25.save(tmp)
    docs = sorted({c["document_id"] for c in chunks})
    info = {
        "index_format": INDEX_FORMAT, "index_name": settings.index_name, "datasets": list(datasets),
        "embed_model": settings.embed_model, "embed_model_revision": model_revision(settings.embed_model),
        "embed_dim": embedder.dim, "embed_max_seq_length": embedder.max_seq_length,
        "embed_normalized": True, "embed_query_instruction": settings.embed_query_instruction,
        "faiss_index_type": "IndexFlatIP", "faiss_version": faiss.__version__,
        "bm25_params": bm25.params, "bm25_vocab_size": len(bm25.vocab),
        "num_chunks": len(chunks), "num_documents": len(docs), "documents": docs,
        "chunk_types": {t: sum(c["chunk_type"] == t for c in chunks) for t in ("text", "table")},
        "corpus_fingerprint": fp, "built_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "embed_seconds": round(t1 - t0, 1), "index_seconds": round(t2 - t1, 1),
    }
    (tmp / "index_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    if settings.index_dir.exists():
        shutil.rmtree(settings.index_dir)
    tmp.rename(settings.index_dir)
    log.info("index built: %d chunks / %d documents in %.0fs", len(chunks), len(docs), time.time() - t0)
    return {**info, "status": "built"}


@dataclass
class CorpusIndex:
    directory: Path
    chunks: list[dict]
    faiss_index: faiss.Index
    bm25: BM25Index
    info: dict

    @classmethod
    def load(cls, directory: Path) -> "CorpusIndex":
        needed = ["chunks.jsonl", "faiss.index", "bm25_weights.npz", "bm25_vocab.json", "index_info.json"]
        missing = [n for n in needed if not (directory / n).exists()]
        if missing:
            raise IndexNotFoundError(
                f"index at {directory} is missing {missing}. Download the prebuilt index with: "
                f"python scripts/setup_data.py   (or rebuild it: see README, section 'Full rebuild')")
        info = json.loads((directory / "index_info.json").read_text(encoding="utf-8"))
        if info.get("index_format") != INDEX_FORMAT:
            raise IndexCorruptError(f"index format {info.get('index_format')} != {INDEX_FORMAT}; rebuild it")
        with open(directory / "chunks.jsonl", encoding="utf-8") as f:
            chunks = [json.loads(l) for l in f if l.strip()]
        findex = _read_faiss(directory / "faiss.index")
        bm25 = BM25Index.load(directory)
        n = len(chunks)
        if not (findex.ntotal == bm25.n_docs == n == info["num_chunks"]):
            raise IndexCorruptError(f"index parts disagree: chunks={n}, faiss={findex.ntotal}, "
                                    f"bm25={bm25.n_docs}, info={info['num_chunks']}")
        if corpus_fingerprint(chunks) != info["corpus_fingerprint"]:
            raise IndexCorruptError("chunks.jsonl does not match the recorded corpus fingerprint")
        if findex.d != info["embed_dim"]:
            raise IndexCorruptError(f"FAISS dimension {findex.d} != embed_dim {info['embed_dim']}")
        return cls(directory, chunks, findex, bm25, info)

    def vectors_for(self, rows: np.ndarray) -> np.ndarray:
        return np.vstack([self.faiss_index.reconstruct(int(r)) for r in rows])
