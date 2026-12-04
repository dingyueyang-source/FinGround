"""End-to-end development test of the answer module on the SEC development corpus.

Two question sets, neither from FinanceBench (which is kept for the final test):
  config/dev_queries_sec.json   20 answerable questions with the expected figure
  config/qa_unanswerable.json   30 questions the filings cannot answer

Reports: accuracy on answerable questions (expected figure within 1%), false refusals, and how
often the system correctly says "I don't know" on unanswerable ones.

    python scripts/eval_qa_dev.py                 # hybrid + rerank (default retrieval)
    python scripts/eval_qa_dev.py --no-rerank     # faster
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import finground_qa  # noqa: E402,F401
from finground_qa import FinGroundQA  # noqa: E402
from finground_qa.metrics import amount_correct  # noqa: E402
from finground_qa.numbers import parse_number, unit_scale  # noqa: E402


def figure_matches(value, unit, expected: list[str]) -> bool:
    """The answer matches an expected figure, allowing a different scale ("26.3 billion" vs 26,272 in millions)."""
    if value is None:
        return False
    preds = {abs(value)}
    if unit_scale(unit):
        preds.add(abs(value) * unit_scale(unit))
    for s in expected:
        gold = parse_number(s)
        if gold is None:
            continue
        golds = {abs(gold), abs(parse_number(s.split()[0]) or gold)}
        for g in golds:
            for p in preds:
                for k in (1, 1e3, 1e6, 1e9, 1e-3, 1e-6, 1e-9):
                    if g and amount_correct(p * k, g):
                        return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--top-k", type=int, default=6)
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "qa")
    args = ap.parse_args()

    answerable = json.loads((ROOT / "config" / "dev_queries_sec.json").read_text(encoding="utf-8"))["queries"]
    unanswerable = json.loads((ROOT / "config" / "qa_unanswerable.json").read_text(encoding="utf-8"))["queries"]
    qa = FinGroundQA()
    if qa.llm is None:
        print("No LLM configured: set OPENAI_API_KEY or ANTHROPIC_API_KEY first.")
        return 1
    print(f"LLM {qa.llm.provider}/{qa.llm.model}; {len(answerable)} answerable + {len(unanswerable)} "
          f"unanswerable questions; rerank={not args.no_rerank}", flush=True)

    rows = []
    t0 = time.perf_counter()
    for kind, items in (("answerable", answerable), ("unanswerable", unanswerable)):
        for q in items:
            r = qa.answer(q["question"], top_k=args.top_k, rerank=not args.no_rerank, dataset="sec_edgar")
            row = {"id": q["id"], "kind": kind, "type": q.get("type", ""), "question": q["question"],
                   "status": r.status, "answer": r.answer, "value": r.value, "unit": r.unit,
                   "refusal_reason": r.refusal_reason, "checks": r.checks, "filters": r.filters,
                   "citations": [c["document_id"] + " | " + c["locator"] for c in r.citations],
                   "llm_calls": r.llm.get("calls"), "seconds": round(r.timings_ms.get("total", 0) / 1000, 1)}
            if kind == "answerable":
                expected_doc = q.get("expected_document")
                row["expected"] = q.get("evidence_any")
                row["cited_expected_document"] = any(c["document_id"] == expected_doc for c in r.citations)
                if r.answer_type == "text" or not any(ch.isdigit() for ch in "".join(q.get("evidence_any", []))):
                    row["correct"] = r.status == "answered" and row["cited_expected_document"]
                else:
                    row["correct"] = r.status == "answered" and figure_matches(r.value, r.unit or "",
                                                                               q.get("evidence_any", []))
            else:
                row["correct"] = r.status == "refused"
            rows.append(row)
            mark = "OK " if row["correct"] else "XX "
            print(f"  {mark}{q['id']} [{r.status}] {r.answer[:110]}", flush=True)

    ans = [r for r in rows if r["kind"] == "answerable"]
    una = [r for r in rows if r["kind"] == "unanswerable"]
    summary = {
        "llm": f"{qa.llm.provider}/{qa.llm.model}", "rerank": not args.no_rerank, "top_k": args.top_k,
        "answerable": {"n": len(ans), "correct": sum(r["correct"] for r in ans),
                       "accuracy": sum(r["correct"] for r in ans) / len(ans),
                       "refused": sum(r["status"] == "refused" for r in ans),
                       "answered_wrong": sum(r["status"] == "answered" and not r["correct"] for r in ans),
                       "cited_expected_document": sum(r["cited_expected_document"] for r in ans)},
        "unanswerable": {"n": len(una), "correctly_refused": sum(r["correct"] for r in una),
                         "refusal_rate": sum(r["correct"] for r in una) / len(una),
                         "by_type": {}},
        "median_seconds": sorted(r["seconds"] for r in rows)[len(rows) // 2],
        "total_minutes": round((time.perf_counter() - t0) / 60, 1),
    }
    for r in una:
        t = summary["unanswerable"]["by_type"].setdefault(r["type"], {"n": 0, "refused": 0})
        t["n"] += 1
        t["refused"] += int(r["correct"])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "qa_dev_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (args.out / "qa_dev_predictions.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    a, u = summary["answerable"], summary["unanswerable"]
    print(f"\nAnswerable:   {a['correct']}/{a['n']} correct ({a['accuracy']:.0%}), {a['refused']} refused, "
          f"{a['answered_wrong']} answered wrong")
    print(f"Unanswerable: {u['correctly_refused']}/{u['n']} correctly refused ({u['refusal_rate']:.0%})")
    for t, c in u["by_type"].items():
        print(f"   {t}: {c['refused']}/{c['n']}")
    print(f"Saved: {args.out / 'qa_dev_summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
