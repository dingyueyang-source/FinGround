"""Recompute paired outcomes from the committed, corrected FinQA predictions."""
import json
import random
import sys
from collections import Counter
from pathlib import Path
from statistics import mean


def compare(pairs):
    transitions = Counter(pairs)
    delta = [int(b == "correct") - int(a == "correct") for a, b in pairs]
    rng = random.Random(42)
    draws = sorted(mean(rng.choices(delta, k=len(delta))) for _ in range(10000))
    return dict(n=len(delta), transitions={f"{a} -> {b}": n for (a,b), n in transitions.items()},
                accuracy_gain=mean(delta), paired_bootstrap_95=[draws[249], draws[9749]])


def label(pred):
    return "correct" if pred["correct"] else ("wrong" if pred["answered"] else "refused")


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv)>1 else Path("reports/qa/finqa_calc_predictions.jsonl")
    rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    if len(rows) != 200 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected the 200 unique paired test items.")
    print(json.dumps(compare([(label(r["direct"]), label(r["finground"])) for r in rows]), indent=2))
