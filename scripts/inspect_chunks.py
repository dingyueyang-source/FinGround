"""Print corpus statistics and sample chunks (quality inspection, no side effects).

  python scripts/inspect_chunks.py --datasets sec_edgar --sample 3 --grep "Total current assets"
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from finground_rag.config import get_settings  # noqa: E402
from finground_rag.corpus import load_chunks  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["sec_edgar", "financebench"])
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--grep")
    ap.add_argument("--max-chars", type=int, default=900)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    s = get_settings()
    ch = load_chunks(s, args.datasets)
    toks = [c["n_tokens"] for c in ch]
    by_doc = collections.Counter(c["document_id"] for c in ch)
    print(json.dumps({
        "chunks": len(ch), "documents": len(by_doc),
        "chunk_type": dict(collections.Counter(c["chunk_type"] for c in ch)),
        "tokens": {"min": min(toks), "median": statistics.median(toks), "p95": sorted(toks)[int(.95 * len(toks))],
                   "max": max(toks), "over_480": sum(t > 480 for t in toks), "under_20": sum(t < 20 for t in toks)},
        "with_section": sum(bool(c["section"]) for c in ch),
        "with_page": sum(c["page_start"] is not None for c in ch),
        "with_printed_label": sum(c["printed_page_start"] is not None for c in ch),
        "with_table_units": sum(bool(c.get("table_units")) for c in ch if c["chunk_type"] == "table"),
        "unique_chunk_ids": len({c["chunk_id"] for c in ch}),
    }, indent=1))
    pool = [c for c in ch if args.grep.lower() in c["text"].lower()] if args.grep else ch
    random.seed(0)
    for c in (pool[: args.sample] if args.grep else random.sample(pool, min(args.sample, len(pool)))):
        print("=" * 100)
        print(c["chunk_id"], c["chunk_type"], c["n_tokens"], "tok |", c["locator"])
        print("HEADER:", c["context_header"])
        print(c["text"][: args.max_chars])


if __name__ == "__main__":
    main()
