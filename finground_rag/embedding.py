"""Local sentence-transformers embedder (no API key) with an on-disk vector cache.

Model choice: BAAI/bge-small-en-v1.5 (33M params, 384-d, English, MIT license). It runs on
this CPU-only machine fast enough to embed the whole FinanceBench + SEC corpus; larger
models (bge-base, 768-d) would roughly triple build time. Passages are embedded as-is,
queries with the BGE retrieval instruction, both L2-normalised so inner product = cosine.
"""
from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def _load_model(name: str):
    import os
    import torch
    from sentence_transformers import SentenceTransformer
    # On hybrid Intel CPUs, using only the performance cores is fastest (measured: 6 threads
    # 14.2 chunks/s vs 20 threads 13.2 on an i7-13700H). Optional override.
    if os.environ.get("FINGROUND_TORCH_THREADS"):
        torch.set_num_threads(int(os.environ["FINGROUND_TORCH_THREADS"]))
    return SentenceTransformer(name, device="cpu")


def model_revision(name: str) -> Optional[str]:
    """Commit hash of the locally cached Hugging Face snapshot (recorded in index_info.json)."""
    try:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(name, local_files_only=True)).name
    except Exception:
        return None


class Embedder:
    def __init__(self, model_name: str, query_instruction: str = "", batch_size: int = 32):
        self.model_name = model_name
        self.query_instruction = query_instruction
        self.batch_size = batch_size
        self.model = _load_model(model_name)
        dim_fn = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = int(dim_fn())
        self.max_seq_length = int(self.model.max_seq_length)

    def embed_passages(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        v = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=show_progress)
        return v.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        v = self.model.encode([self.query_instruction + query], normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False)
        return v.astype(np.float32)


class EmbeddingCache:
    """content_hash -> vector, so rebuilding the index never re-embeds unchanged chunks."""

    def __init__(self, directory: Path, model_name: str):
        self.dir = directory / model_name.replace("/", "__")
        self.keys_path = self.dir / "keys.json"
        self.vecs_path = self.dir / "vectors.npy"
        self.keys: list[str] = []
        self.vecs: Optional[np.ndarray] = None
        if self.keys_path.exists() and self.vecs_path.exists():
            self.keys = json.loads(self.keys_path.read_text(encoding="utf-8"))
            self.vecs = np.load(self.vecs_path)
            if len(self.keys) != len(self.vecs):
                log.warning("embedding cache inconsistent (%d keys, %d vectors); ignoring it",
                            len(self.keys), len(self.vecs))
                self.keys, self.vecs = [], None
        self.pos = {k: i for i, k in enumerate(self.keys)}

    def get_or_compute(self, keys: list[str], texts: list[str], embedder: Embedder,
                       batch: int = 2048) -> np.ndarray:
        missing = [i for i, k in enumerate(keys) if k not in self.pos]
        log.info("embedding cache: %d hits, %d to embed", len(keys) - len(missing), len(missing))
        for start in range(0, len(missing), batch):
            idx = missing[start:start + batch]
            new = embedder.embed_passages([texts[i] for i in idx], show_progress=True)
            self._append([keys[i] for i in idx], new)
            log.info("embedded %d / %d", min(start + batch, len(missing)), len(missing))
        return np.stack([self.vecs[self.pos[k]] for k in keys]) if keys else np.zeros((0, embedder.dim), np.float32)

    def _append(self, keys: list[str], vecs: np.ndarray) -> None:
        self.vecs = vecs if self.vecs is None else np.vstack([self.vecs, vecs])
        for k in keys:
            self.pos[k] = len(self.keys)
            self.keys.append(k)
        self.dir.mkdir(parents=True, exist_ok=True)
        np.save(self.vecs_path, self.vecs)          # saved after every batch: a crash loses at most one batch
        self.keys_path.write_text(json.dumps(self.keys), encoding="utf-8")
