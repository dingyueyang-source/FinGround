"""Are the numbers right? FinQA test split with its supplied evidence (proposal, section 5).

Each FinQA question comes with the page it was written from (text before the table, the table,
text after it). We give that page to two systems and score the final number with the fixed
tolerance rules (finground_qa/metrics.py):

  direct     the LLM reads the page and states the final number itself
  finground  the LLM extracts figures + formula, the restricted calculator computes, the checks
             verify every figure against the page, and the system refuses if they fail

Only numeric questions are used (FinQA's 20 yes/no comparison questions are skipped). A random
sample (default 200, seed 42) keeps the cost small; LLM replies are cached, so re-runs are free.

    python scripts/download_finqa.py            # once (data_pipeline/scripts/download_finqa.py)
    python scripts/eval_finqa_calc.py --n 200
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import finground_qa  # noqa: E402,F401
from finground_qa.llm import LLMClient, LLMError  # noqa: E402
from finground_qa.metrics import finqa_correct  # noqa: E402
from finground_qa.pipeline import answer_from_evidence, direct_answer  # noqa: E402
from finground_qa.schema import Evidence  # noqa: E402


def default_test_path() -> Path:
    from finground_rag.config import get_settings
    return get_settings().data_root / "splits" / "test_calc" / "finqa" / "test.json"


def finqa_evidence(example: dict) -> list[Evidence]:
    """FinQA's page as three evidence blocks: text before the table, the table, text after."""
    filename = example.get("filename", "")              # e.g. "ETR/2016/page_23.pdf"
    parts = filename.split("/")
    company = parts[0] if parts else "unknown"
    year = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
    page = parts[2].replace(".pdf", "").replace("_", " ") if len(parts) > 2 else ""
    rows = [" | ".join(str(c).strip() for c in row) for row in example.get("table", [])]
    blocks = [("text before the table", " ".join(example.get("pre_text", []))),
              ("table", "\n".join(rows)),
              ("text after the table", " ".join(example.get("post_text", [])))]
    out = []
    for i, (where, text) in enumerate(blocks, 1):
        if text.strip():
            out.append(Evidence(evidence_id=f"E{i}", chunk_id=f"finqa::{example['id']}::{i}",
                                document_id=f"finqa::{filename}", company=company, filing_type="10-K",
                                fiscal_year=year, locator=f"{page}, {where}", text=text))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=None, help="FinQA test.json (default: data root)")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--systems", default="direct,finground")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "qa")
    args = ap.parse_args()

    path = args.data or default_test_path()
    if not path.exists():
        print(f"FinQA test file not found: {path}\nRun: python data_pipeline/scripts/download_finqa.py")
        return 1
    data = json.loads(path.read_text(encoding="utf-8"))
    numeric = [e for e in data if isinstance(e["qa"].get("exe_ans"), (int, float))]
    sample = random.Random(args.seed).sample(numeric, min(args.n, len(numeric)))
    systems = [s.strip() for s in args.systems.split(",")]

    from finground_rag.config import get_settings
    llm = LLMClient(cache_dir=get_settings().work_dir / "llm_cache")
    print(f"FinQA test: {len(data)} questions, {len(numeric)} numeric, sample {len(sample)} (seed {args.seed}); "
          f"LLM {llm.provider}/{llm.model}", flush=True)

    rows = []
    t0 = time.perf_counter()
    for i, ex in enumerate(sample, 1):
        q = ex["qa"]["question"]
        gold = float(ex["qa"]["exe_ans"])
        gold_ans = str(ex["qa"].get("answer", ""))
        gold_pct = gold_ans.strip().endswith("%")
        evidence = finqa_evidence(ex)
        row = {"id": ex["id"], "question": q, "gold": gold, "gold_answer": ex["qa"].get("answer"),
               "gold_is_percent": gold_pct, "gold_program": ex["qa"].get("program")}
        if "direct" in systems:
            try:
                d = direct_answer(llm, q, evidence)
            except (LLMError, ValueError) as e:
                d = {"answerable": False, "value": None, "unit": "", "raw": None, "error": str(e)}
            answered = d["answerable"] and d["value"] is not None
            row["direct"] = d | {"answered": answered,
                                 "correct": answered and finqa_correct(d["value"], d["unit"], gold, gold_pct, gold_ans)}
        if "finground" in systems:
            r = answer_from_evidence(llm, q, evidence)
            answered = r.status == "answered" and r.value is not None
            row["finground"] = {"status": r.status, "value": r.value, "unit": r.unit, "formula": r.formula,
                                "values": r.values, "refusal_reason": r.refusal_reason,
                                "checks": r.checks, "llm_calls": r.llm.get("calls"), "answered": answered,
                                "correct": answered and finqa_correct(r.value, r.unit or "", gold, gold_pct, gold_ans)}
        rows.append(row)
        if i % 20 == 0 or i == len(sample):
            print(f"  {i}/{len(sample)} done, {time.perf_counter() - t0:.0f}s", flush=True)

    summary = {"dataset": "FinQA test (supplied evidence)", "file": str(path), "n": len(rows),
               "seed": args.seed, "llm": f"{llm.provider}/{llm.model}", "systems": {}}
    for s in systems:
        n = len(rows)
        answered = sum(r[s]["answered"] for r in rows)
        correct = sum(r[s]["correct"] for r in rows)
        summary["systems"][s] = {
            "accuracy_all": correct / n,                      # refusals count as wrong
            "answered_rate": answered / n,
            "accuracy_when_answered": correct / answered if answered else None,
            "wrong_answers": answered - correct,
            "refused": n - answered,
        }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "finqa_calc_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (args.out / "finqa_calc_predictions.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n{'system':<10} {'accuracy':>9} {'answered':>9} {'acc|answered':>13} {'wrong':>6} {'refused':>8}")
    for s, m in summary["systems"].items():
        awa = f"{m['accuracy_when_answered']:.1%}" if m["accuracy_when_answered"] is not None else "-"
        print(f"{s:<10} {m['accuracy_all']:>9.1%} {m['answered_rate']:>9.1%} {awa:>13} "
              f"{m['wrong_answers']:>6} {m['refused']:>8}")
    print(f"\nSaved: {args.out / 'finqa_calc_summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
