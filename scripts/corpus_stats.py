"""Corpus statistics per dataset from data/parse_log.jsonl and the built index -> reports/corpus_stats.json."""
from __future__ import annotations

import collections
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from finground_rag.config import PROJECT_ROOT, get_settings  # noqa: E402


def main() -> int:
    s = get_settings()
    latest = {}
    for l in open(s.work_dir / "parse_log.jsonl", encoding="utf-8"):
        r = json.loads(l)
        latest[r["document_id"]] = r
    with open(s.index_dir / "chunks.jsonl", encoding="utf-8") as f:
        chunks = [json.loads(l) for l in f]
    out = {}
    for ds in ("sec_edgar", "financebench"):
        recs = [r for r in latest.values() if r["dataset"] == ds]
        ch = [c for c in chunks if c["dataset"] == ds]
        ps = collections.Counter()
        for r in recs:
            ps.update({k: v for k, v in (r.get("parse_stats") or {}).items() if isinstance(v, int)})
        toks = [c["n_tokens"] for c in ch]
        out[ds] = {
            "documents": len(recs), "parsed_ok": sum(r["status"] in ("ok", "skipped_unchanged") for r in recs),
            "errors": [r for r in recs if r["status"] == "error"],
            "warnings": {r["document_id"]: r["warnings"] for r in recs if r.get("warnings")},
            "indexed_documents": len({c["document_id"] for c in ch}), "chunks": len(ch),
            "chunk_types": dict(collections.Counter(c["chunk_type"] for c in ch)),
            "tokens_median": statistics.median(toks), "tokens_max": max(toks),
            "with_section": sum(bool(c["section"]) for c in ch),
            "with_pdf_page": sum(c["page_start"] is not None for c in ch),
            "with_printed_page_label": sum(c["printed_page_start"] is not None for c in ch),
            "table_chunks_with_units": sum(bool(c.get("table_units")) for c in ch if c["chunk_type"] == "table"),
            "parse_stats_total": dict(ps),
            "parse_seconds_total": round(sum(r.get("seconds") or 0 for r in recs), 1),
        }
    p = PROJECT_ROOT / "reports" / "corpus_stats.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
