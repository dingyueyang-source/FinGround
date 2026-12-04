"""Ask FinGround a question from the command line.

    python scripts/ask.py "What was 3M's capital expenditure in FY2018?"
    python scripts/ask.py "..." --company "3M" --year 2018 --no-rerank --json

Needs OPENAI_API_KEY or ANTHROPIC_API_KEY for full answers; without a key it returns the most
relevant pages only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import finground_qa  # noqa: E402  (sets macOS OpenMP settings before finground_rag loads)
from finground_qa import FinGroundQA  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--company")
    ap.add_argument("--year", type=int)
    ap.add_argument("--filing-type")
    ap.add_argument("--document-id")
    ap.add_argument("--top-k", type=int, default=6)
    ap.add_argument("--mode", default="hybrid", choices=["hybrid", "bm25", "vector"])
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = ap.parse_args()

    qa = FinGroundQA()
    r = qa.answer(args.question, company=args.company, fiscal_year=args.year, filing_type=args.filing_type,
                  document_id=args.document_id, top_k=args.top_k, mode=args.mode, rerank=not args.no_rerank)
    if args.json:
        print(json.dumps(r.to_dict(), indent=2, ensure_ascii=False))
        return 0
    print(f"\n[{r.status}] {r.answer}\n")
    for v in r.values:
        mark = "ok" if v["verified"] else "NOT FOUND"
        print(f"  {v['name']} = {v['value']:g} {v['unit']}  ({v['evidence_id']}, {mark}): {v['quote'][:100]}")
    if r.checks and (r.checks["errors"] or r.checks["warnings"]):
        print("  checks:", r.checks)
    print("  filters:", r.filters)
    print("  sources:")
    for c in r.citations:
        print(f"    {c['evidence_id']} {c['document_id']} | {c['locator']}")
    print("  time (ms):", r.timings_ms)
    return 0


if __name__ == "__main__":
    sys.exit(main())
