"""Create the report from matched, saved FinanceBench predictions (no API calls)."""
import csv
import random
import sys
from pathlib import Path
from statistics import mean, median


def bootstrap_ci(values):
    rng = random.Random(42)
    n = len(values)
    draws = sorted(sum(rng.choices(values, k=n)) / n for _ in range(10000))
    return draws[249], draws[9749]


def main(folder):
    with (folder / "per_question.csv").open() as f:
        metrics = list(csv.DictReader(f))
    arms = ("basic_bm25", "hybrid", "hybrid_reranked")
    names = ("BM25", "BM25 + vector", "BM25 + vector + BGE reranking")
    data = {arm:{r["id"]:r for r in metrics if r["arm"] == arm} for arm in arms}
    ids = sorted(data[arms[0]])
    if len(metrics) != 450 or len(ids) != 150 or any(set(rows) != set(ids) for rows in data.values()):
        raise ValueError("Expected three matched sets of 150 predictions.")
    lines = ["# Finding cited pages in 150 held-out financial questions", "",
             "We evaluated three retrieval configurations on every question in the FinanceBench open-source sample. Each configuration saw only the question and the same collection of FinanceBench filings. The original FinGround pipeline inferred company and year from the question. Gold filing IDs, answers and annotated page numbers were reserved for scoring.", "",
             "| Retrieval | Questions with a hit in five pages | Macro page Recall@5 | MRR over returned pages | Median retrieval time |",
             "|---|---:|---:|---:|---:|"]
    for name, arm in zip(names, arms):
        rows = list(data[arm].values())
        recall = mean(float(r["recall_at_5"]) for r in rows)
        rr = mean(float(r["reciprocal_rank"]) for r in rows)
        speed = median(float(r["seconds"]) for r in rows)*1000
        hits = sum(int(r["hit_at_5"]) for r in rows)
        lines.append(f"| {name} | {hits}/150 ({hits/150:.1%}) | {recall:.1%} | {rr:.3f} | {speed:,.1f} ms |")
    lines += ["", "## What changed for the same questions", ""]
    for before, after, label in [(arms[0],arms[1],"Adding vector retrieval"),(arms[1],arms[2],"Adding BGE reranking")]:
        diff = [float(data[after][i]["recall_at_5"])-float(data[before][i]["recall_at_5"]) for i in ids]
        transitions = [int(data[after][i]["hit_at_5"])-int(data[before][i]["hit_at_5"]) for i in ids]
        lo, hi = bootstrap_ci(diff)
        lines.append(f"{label} brought a gold page into the first five for {transitions.count(1)} questions and moved all gold pages out of the first five for {transitions.count(-1)}. Mean page recall changed by {100*mean(diff):+.1f} percentage points (95% paired question bootstrap interval {100*lo:+.1f} to {100*hi:+.1f}).")
        lines.append("")
    persistently_missed = sum(all(data[a][i]["hit_at_5"]=="0" for a in arms) for i in ids)
    lines += [f"All three configurations missed the annotated pages in the first five for {persistently_missed} questions. Some filings may repeat the same information on other pages. A page miss alone does not establish an incorrect answer.", "",
              "## Interpretation and reproducibility", "",
              "Six chunks were retrieved per question. We expanded their one-based physical PDF page ranges, counted each filing/page pair once in first-seen order, and converted page numbering to the benchmark’s zero-based labels. Hit@5 counts questions with any annotated page among the first five distinct pages. Macro Recall@5 averages the fraction of distinct annotated pages recovered per question. MRR uses the first correct page among all returned pages, with zero for a miss. Timings cover the retrieval function on this Mac, including automatic filters. They exclude LLM calls and API transport; the first use of the reranker includes model loading.", "",
              "The paired intervals use 10,000 resamples of question IDs with seed 42. Questions can share filings, so the intervals do not quantify uncertainty across unseen companies. Three ranked evidence lists and a 450-row metrics file accompany the report.", "",
              "The full answer comparison still requires running the team’s Claude model on closed-book, basic RAG and full FinGround prompts. These retrieval measurements do not provide an answer accuracy, refusal rate, citation-support rate or token cost for those systems.", "",
              "Code revision 11d5d3690df8006308991b45e6797c4ae020dcd9. FinGround release index v1.0.0 contained 98 filings and 53,678 chunks across its two collections. The final run restricted retrieval to the FinanceBench collection. Query embedding was BAAI/bge-small-en-v1.5 (5c38ec7). Reranking used BAAI/bge-reranker-base (2cfc18c)."]
    (folder / "FINANCEBENCH_RETRIEVAL.md").write_text("\n".join(lines)+"\n")

if __name__=="__main__":
    main(Path(sys.argv[1]))
