"""Parse and chunk FinGround filings (step 1 of 2; step 2 is build_index.py).

  python scripts/parse_documents.py                          # SEC dev + FinanceBench PDFs
  python scripts/parse_documents.py --datasets sec_edgar     # SEC dev filings only
  python scripts/parse_documents.py --force                  # ignore the cache
Exit code 0 if every document parsed, 2 if some failed (see data/parse_log.jsonl).
"""
from __future__ import annotations

import argparse
import collections
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from finground_rag.config import get_settings  # noqa: E402
from finground_rag.corpus import process_corpus  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["sec_edgar", "financebench"],
                    choices=["sec_edgar", "financebench"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", nargs="*", help="document ids to process")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    s = get_settings()
    recs = process_corpus(s, args.datasets, force=args.force, only=args.only)
    status = collections.Counter(r["status"] for r in recs)
    summary = {"datasets": args.datasets, "documents": len(recs), "status": dict(status),
               "chunks_total": sum(r.get("chunks") or 0 for r in recs if r["status"] != "error"),
               "errors": [{k: r[k] for k in ("document_id", "error_type", "error")} for r in recs
                          if r["status"] == "error"]}
    (s.work_dir / f"parse_summary_{'_'.join(args.datasets)}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if not summary["errors"] else 2


if __name__ == "__main__":
    sys.exit(main())
