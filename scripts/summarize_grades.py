"""Summarize a completed copy of grading_template.csv."""
import csv
import math
import sys
from collections import Counter, defaultdict
from statistics import mean, median


def wilson(k, n):
    z = 1.96
    mid = (k + z*z/2)/(n + z*z)
    width = z*math.sqrt(k*(n-k)/n + z*z/4)/(n+z*z)
    return f"{100*(mid-width):.1f}–{100*(mid+width):.1f}%"


def main(path):
    groups = defaultdict(dict)
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rows = groups[row["system"]]
            if row["id"] in rows or row["human_grade"] not in {"correct", "wrong", "refused"}:
                raise ValueError("Each system needs one completed grade per question.")
            rows[row["id"]] = row
    if not groups:
        raise ValueError("Empty grading file")
    ids = set(next(iter(groups.values())))
    for system, mapping in groups.items():
        if len(ids) != 150 or set(mapping) != ids:
            raise ValueError("Expected the same 150 questions per system.")
        rows = list(mapping.values())
        counts = Counter(r["human_grade"] for r in rows)
        cited = [r for r in rows if r["citation_supported"] in ("yes", "no")]
        print(system, dict(counts), "accuracy", counts["correct"]/150,
              "95% CI", wilson(counts["correct"], 150),
              "supported citations", sum(r["citation_supported"]=="yes" for r in cited), "/", len(cited),
              "median seconds", median(float(r["seconds"]) for r in rows))
        for field in ("recall_at_5", "reciprocal_rank", "estimated_uncached_usd"):
            values = [float(r[field]) for r in rows if r[field]]
            print("  ", field, mean(values) if values else "N/A", "n =", len(values))


if __name__ == "__main__":
    main(sys.argv[1])
