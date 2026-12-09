"""Score the frozen retriever on FinanceBench. Writes predictions before joining labels."""
import csv
import json
import sys
import time
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.eval_financebench import page_scores

from finground_qa import FinGroundQA

def run(questions_path, output):
    output.mkdir(parents=True, exist_ok=True)
    questions = [json.loads(s) for s in questions_path.read_text().splitlines() if s.strip()]
    if len(questions) != 150 or len({q["financebench_id"] for q in questions}) != 150:
        raise ValueError("Expected 150 unique FinanceBench IDs")
    qa = FinGroundQA()
    metrics = []
    for arm, mode, rerank in [("basic_bm25","bm25",False),("hybrid","hybrid",False),("hybrid_reranked","hybrid",True)]:
        file = output / (arm + ".jsonl")
        saved = {r["id"]:r for r in (json.loads(s) for s in file.read_text().splitlines())} if file.exists() else {}
        with file.open("a") as f:
            for q in questions:
                key = q["financebench_id"]
                if key in saved:
                    continue
                start = time.perf_counter()
                chunks, filters, _ = qa.retrieve_evidence(q["question"], dataset="financebench", mode=mode, rerank=rerank, top_k=6)
                row = dict(id=key, seconds=time.perf_counter()-start, filters=filters,
                           evidence=[e.citation() for e in chunks])
                f.write(json.dumps(row)+"\n")
                f.flush()
                saved[key]=row
        for q in questions:
            gold={("fb_"+q["doc_name"],int(e["evidence_page_num"])) for e in q["evidence"]}
            if not gold:
                raise ValueError("Missing annotated page")
            row=saved[q["financebench_id"]]
            recall, rr=page_scores(row["evidence"],gold)
            metrics.append(dict(id=row["id"],arm=arm,recall_at_5=recall,hit_at_5=int(recall>0),
                                reciprocal_rank=rr,seconds=row["seconds"]))
        group=[r for r in metrics if r["arm"]==arm]
        print(arm,len(group),{k:mean(r[k] for r in group) for k in ("recall_at_5","hit_at_5","reciprocal_rank")},
              "median seconds",median(r["seconds"] for r in group), flush=True)
    with (output/"per_question.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=metrics[0])
        writer.writeheader()
        writer.writerows(metrics)

if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
