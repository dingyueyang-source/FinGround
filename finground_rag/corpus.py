"""Parse + chunk the filings listed in the manifest, with caching and explicit error records.

Outputs (under Settings.work_dir):
  parsed/<document_id>.json     parsed blocks + parse stats
  chunks/<document_id>.jsonl    chunks with metadata
  parse_log.jsonl               one record per document per run (ok / skipped / error)
A document is re-processed only if its source sha256, the parser/chunker versions or the
tokenizer changed (or --force). Failures are logged with the reason; they are never
silently skipped, and no placeholder chunks are written for them.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional

from .chunking import chunk_document
from .config import CHUNKER_VERSION, PARSER_VERSION, Settings
from .documents import DocumentRecord, load_documents
from .parsing.html_parser import parse_html
from .parsing.pdf_parser import parse_pdf

log = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def get_token_counter(model_name: str):
    """Token counter of the embedding model's own tokenizer (chunk limits are in its tokens)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)

    def count(text: str) -> int:
        return len(tok(text, add_special_tokens=True, truncation=False)["input_ids"])
    return count


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def process_document(doc: DocumentRecord, settings: Settings, force: bool = False) -> dict:
    """Parse and chunk one document. Returns a log record; raises nothing."""
    rec = {"document_id": doc.document_id, "dataset": doc.dataset, "source_path": doc.source_path,
           "parser_version": PARSER_VERSION, "chunker_version": CHUNKER_VERSION,
           "tokenizer": settings.embed_model, "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    src = doc.absolute_path(settings)
    parsed_path = settings.parsed_dir / f"{doc.document_id}.json"
    chunk_path = settings.chunks_dir / f"{doc.document_id}.jsonl"
    try:
        if not src.exists():
            raise FileNotFoundError(f"source file missing: {src}")
        sha = _sha256(src)
        if sha != doc.sha256:
            raise ValueError(f"sha256 mismatch with manifest ({sha} != {doc.sha256}); file changed?")
        if not force and parsed_path.exists() and chunk_path.exists():
            meta = json.loads(parsed_path.read_text(encoding="utf-8")).get("meta", {})
            if (meta.get("source_sha256"), meta.get("parser_version"), meta.get("chunker_version"),
                    meta.get("tokenizer")) == (sha, PARSER_VERSION, CHUNKER_VERSION, settings.embed_model):
                rec.update(status="skipped_unchanged", chunks=meta.get("n_chunks"))
                return rec
        t0 = time.time()
        suffix = src.suffix.lower()
        if suffix == ".pdf":
            parsed, parser = parse_pdf(src), "pymupdf_layout"
        elif suffix in (".htm", ".html"):
            parsed, parser = parse_html(src), "edgar_html"
        else:
            raise ValueError(f"unsupported file type {suffix}")
        t1 = time.time()
        chunks, cstats = chunk_document(doc, parsed, get_token_counter(settings.embed_model),
                                        settings.max_chunk_tokens)
        if not chunks:
            raise ValueError("parser produced no chunks")
        meta = {"document_id": doc.document_id, "parser": parser, "parser_version": PARSER_VERSION,
                "chunker_version": CHUNKER_VERSION, "tokenizer": settings.embed_model,
                "source_path": doc.source_path, "source_sha256": sha, "n_chunks": len(chunks),
                "parse_seconds": round(t1 - t0, 2), "chunk_seconds": round(time.time() - t1, 2)}
        settings.parsed_dir.mkdir(parents=True, exist_ok=True)
        settings.chunks_dir.mkdir(parents=True, exist_ok=True)
        parsed_path.write_text(json.dumps({"meta": meta, "document": doc.to_dict(), **parsed},
                                          ensure_ascii=False), encoding="utf-8")
        tmp = chunk_path.with_suffix(".jsonl.part")
        with open(tmp, "w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        tmp.replace(chunk_path)
        rec.update(status="ok", parser=parser, chunks=len(chunks), parse_stats=parsed["stats"],
                   chunk_stats=cstats, warnings=parsed.get("warnings", []),
                   seconds=round(time.time() - t0, 2))
    except Exception as e:  # recorded, never swallowed silently
        rec.update(status="error", error_type=type(e).__name__, error=str(e))
        log.error("%s: %s: %s", doc.document_id, type(e).__name__, e)
    return rec


def process_corpus(settings: Settings, datasets: Iterable[str], force: bool = False,
                   only: Optional[list[str]] = None) -> list[dict]:
    docs = [d for d in load_documents(settings, tuple(datasets))
            if not only or d.document_id in only]
    settings.work_dir.mkdir(parents=True, exist_ok=True)
    records = []
    with open(settings.work_dir / "parse_log.jsonl", "a", encoding="utf-8") as logf:
        for i, d in enumerate(docs, 1):
            r = process_document(d, settings, force=force)
            records.append(r)
            logf.write(json.dumps(r, ensure_ascii=False) + "\n")
            log.info("[%d/%d] %s %s chunks=%s", i, len(docs), d.document_id, r["status"], r.get("chunks"))
    return records


def load_chunks(settings: Settings, datasets: Iterable[str]) -> list[dict]:
    """All chunks of successfully processed documents of the given datasets, sorted by chunk_id."""
    wanted = {d.document_id for d in load_documents(settings, tuple(datasets))}
    out = []
    for p in sorted(settings.chunks_dir.glob("*.jsonl")):
        if p.stem not in wanted:
            continue
        with open(p, encoding="utf-8") as f:
            out.extend(json.loads(l) for l in f if l.strip())
    out.sort(key=lambda c: c["chunk_id"])
    return out
