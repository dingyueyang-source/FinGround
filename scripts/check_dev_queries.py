"""Verify that every dev question's expected evidence string really occurs in the expected
SEC filing's chunks (so the dev set is grounded in the files, not in memory)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from finground_rag.config import PROJECT_ROOT, get_settings  # noqa: E402


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    s = get_settings()
    qs = json.loads((PROJECT_ROOT / "config" / "dev_queries_sec.json").read_text(encoding="utf-8"))["queries"]
    bad = 0
    for q in qs:
        path = s.chunks_dir / f"{q['expected_document']}.jsonl"
        chunks = [json.loads(l) for l in open(path, encoding="utf-8")]
        hits = {e: sum(e in c["text"] for c in chunks) for e in q["evidence_any"]}
        ok = any(hits.values())
        bad += not ok
        print(f"{q['id']} {'OK ' if ok else 'MISSING'} {hits}")
    print(f"{len(qs) - bad}/{len(qs)} dev questions grounded in their filing")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
