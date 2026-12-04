"""Sanity check of the calculator, the checks and the scoring rules on FinQA, without an LLM.

FinQA annotates each question with the program that computes its answer, e.g.
"subtract(5829, 5735), divide(#0, 5735)". We turn each program into exactly what a perfect
extractor would return (the figures, the evidence block each appears in, and a formula), run it
through the same checks, calculator and scoring used for real answers, and count:

  - answers that match FinQA's gold result (tests the calculator + tolerance rules), and
  - correct extractions the checks wrongly reject (false alarms that would cause refusals).

Programs using table_sum/average/max/min or "greater" (about 5%) are skipped.

    python scripts/check_calculator_finqa.py --n 500
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import finground_qa  # noqa: E402,F401
from eval_finqa_calc import default_test_path, finqa_evidence  # noqa: E402
from finground_qa.llm import LLMClient  # noqa: E402
from finground_qa.metrics import finqa_correct  # noqa: E402
from finground_qa.numbers import value_in_text  # noqa: E402
from finground_qa.pipeline import answer_from_evidence  # noqa: E402

OPS = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/", "exp": "**"}


def program_to_formula(program: str):
    """FinQA program -> (formula, [figures]) or None if it uses an unsupported operation."""
    exprs, values = [], []
    for op, args in re.findall(r"(\w+)\(([^)]*)\)", program):
        if op not in OPS:
            return None
        parts = []
        for a in (x.strip() for x in args.split(",")):
            if a.startswith("#"):
                parts.append(f"({exprs[int(a[1:])]})")
            elif a.startswith("const_"):
                c = a[6:]
                parts.append("-1" if c == "m1" else c)
            else:
                raw = a.replace(",", "")
                value = float(raw[:-1]) / 100 if raw.endswith("%") else float(raw)
                name = f"v{len(values) + 1}"
                values.append({"name": name, "value": value, "unit": ""})
                parts.append(name)
        exprs.append(f" {OPS[op]} ".join(parts))
    return (exprs[-1], values) if exprs else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    path = args.data or default_test_path()
    data = json.loads(path.read_text(encoding="utf-8"))
    numeric = [e for e in data if isinstance(e["qa"].get("exe_ans"), (int, float))]
    sample = random.Random(args.seed).sample(numeric, min(args.n, len(numeric)))

    counts = {"sampled": len(sample), "skipped_unsupported_ops": 0, "evaluated": 0, "correct": 0,
              "wrong": 0, "false_alarms": 0}
    problems = []
    for ex in sample:
        conv = program_to_formula(ex["qa"]["program"])
        if conv is None:
            counts["skipped_unsupported_ops"] += 1
            continue
        formula, values = conv
        evidence = finqa_evidence(ex)
        for v in values:
            v["evidence_id"] = next((e.evidence_id for e in evidence if value_in_text(v["value"], e.text)),
                                    evidence[0].evidence_id)
        reply = json.dumps({"answerable": True, "answer_type": "number", "values": values, "formula": formula,
                            "result_unit": "", "cited_evidence": sorted({v["evidence_id"] for v in values})})
        r = answer_from_evidence(LLMClient(mock=lambda s, u, reply=reply: reply), ex["qa"]["question"],
                                 evidence, max_retries=0)
        counts["evaluated"] += 1
        if r.status != "answered":
            counts["false_alarms"] += 1
            problems.append({"id": ex["id"], "issue": "rejected", "errors": (r.checks or {}).get("errors")})
            continue
        gold_pct = str(ex["qa"].get("answer", "")).strip().endswith("%")
        if finqa_correct(r.value, r.unit or "", float(ex["qa"]["exe_ans"]), gold_pct,
                         str(ex["qa"].get("answer", ""))):
            counts["correct"] += 1
        else:
            counts["wrong"] += 1
            problems.append({"id": ex["id"], "issue": "wrong", "value": r.value, "gold": ex["qa"]["exe_ans"]})

    print(json.dumps(counts, indent=2))
    for p in problems[:10]:
        print(p)
    out = ROOT / "reports" / "qa"
    out.mkdir(parents=True, exist_ok=True)
    (out / "calculator_sanity_check.json").write_text(json.dumps({"counts": counts, "problems": problems},
                                                                 indent=2), encoding="utf-8")
    return 0 if counts["wrong"] == 0 and counts["false_alarms"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
