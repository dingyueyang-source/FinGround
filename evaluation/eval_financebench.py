"""Run once after freezing the system. Only the scoring stage reads gold evidence."""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SYSTEMS = ("closed_book", "basic_rag", "full", "no_rerank", "no_checks", "no_filters", "direct_same_evidence")


def predict(qa, question, system):
    from finground_qa.pipeline import direct_answer, answer_from_evidence
    options = dict(dataset="financebench", top_k=6, auto_filters=system != "no_filters",
                   mode="bm25" if system == "basic_rag" else "hybrid",
                   rerank=system not in ("basic_rag", "no_rerank"))
    evidence, filters, _ = ([], {}, {}) if system == "closed_book" else qa.retrieve_evidence(question, **options)
    pages = [dict(**e.citation(), text=e.text) for e in evidence]
    if system in ("closed_book", "basic_rag", "direct_same_evidence"):
        result = direct_answer(qa.llm, question, evidence, closed_book=system == "closed_book")
        return dict(status="answered" if result["answerable"] else "refused", answer=result["raw"],
                    value=result["value"], unit=result["unit"], evidence=pages,
                    citations=[], llm=dict(**result["usage"], calls=1, cached=int(result["cached"])))
    if not evidence:
        return dict(status="refused", answer="I don't know: no matching filing text.", evidence=[], citations=[])
    base = dict(question=question, evidence=pages, filters=filters)
    result = answer_from_evidence(qa.llm, question, evidence, qa.max_retries, base,
                                  run_checks=system != "no_checks").to_dict()
    if str(result.get("refusal_reason", "")).lower().startswith("llm error"):
        raise RuntimeError("Provider error. Resolve it before resuming.")
    return result


def page_scores(evidence, gold):
    # Rank distinct physical pages, preserving the order of first retrieval.
    pages = []
    for chunk in evidence:
        start = chunk.get("page_start")
        if start is None:
            continue
        for page in range(start, (chunk.get("page_end") or start) + 1):
            key = (chunk["document_id"], page - 1)
            if key not in pages:
                pages.append(key)
    ranks = [rank for rank, page in enumerate(pages, 1) if page in gold]
    return len(set(pages[:5]) & gold) / len(gold), 1 / min(ranks) if ranks else 0.0


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--final-test", action="store_true", required=True)
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=["closed_book", "basic_rag", "full"])
    parser.add_argument("--input-price", type=float, help="USD per million input tokens")
    parser.add_argument("--output-price", type=float, help="USD per million output tokens")
    args = parser.parse_args()
    if (args.input_price is None) != (args.output_price is None):
        parser.error("Specify both prices, or omit both.")
    questions = [json.loads(s) for s in args.questions.read_text().splitlines() if s.strip()]
    by_id = {q["financebench_id"]: q for q in questions}
    if len(by_id) != 150 or len(questions) != 150:
        parser.error("Expected 150 unique official FinanceBench questions.")
    from gemini_client import make_qa
    try:
        qa = make_qa(require_key=True)
    except ValueError as error:
        parser.error(str(error))
    args.out.mkdir(exist_ok=True, parents=True)
    manifest = dict(model=qa.llm.model, provider=qa.llm.provider, systems=args.systems,
                    dataset_sha256=hashlib.sha256(args.questions.read_bytes()).hexdigest(),
                    runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    reranker=os.getenv("FINGROUND_RERANK_MODEL") or "repository default")
    stamp = args.out / "manifest.json"
    if stamp.exists() and json.loads(stamp.read_text()) != manifest:
        parser.error("Run settings changed. Select a separate output directory.")
    stamp.write_text(json.dumps(manifest, indent=2))
    for qid, q in by_id.items():
        for system in args.systems:
            # Hash IDs rather than interpreting dataset strings as paths.
            key = hashlib.sha256(qid.encode()).hexdigest()
            dest = args.out / f"{system}-{key}.json"
            if dest.exists():
                continue
            start = time.perf_counter()
            result = predict(qa, q["question"], system)
            row = dict(id=qid, system=system, seconds=time.perf_counter()-start, result=result)
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, ensure_ascii=False))
            tmp.replace(dest)
    rows = []
    for system in args.systems:
        for dest in sorted(args.out.glob(f"{system}-*.json")):
            record = json.loads(dest.read_text())
            q = by_id[record["id"]]
            r = record["result"]
            gold = {("fb_" + q["doc_name"], int(e["evidence_page_num"])) for e in q["evidence"]}
            recall, rr = page_scores(r["evidence"], gold) if gold and system != "closed_book" else (None, None)
            usage = r.get("llm", {})
            cost = None if args.input_price is None else (
                usage.get("input_tokens", 0)*args.input_price + usage.get("output_tokens", 0)*args.output_price)/1e6
            rows.append(dict(id=record["id"], system=system, question=q["question"], answer=r["answer"],
                             unit=r.get("unit"), gold_answer=q["answer"], status=r["status"],
                             seconds=record["seconds"], estimated_uncached_usd=cost, cached_calls=usage.get("cached",0),
                             recall_at_5=recall, reciprocal_rank=rr, citations=json.dumps(r.get("citations",[])),
                             record=dest.name, human_grade="", citation_supported=""))
    # Keep manually completed grades safe on resume.
    with (args.out / "grading_template.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for system in args.systems:
        group = [r for r in rows if r["system"] == system]
        measured = [r for r in group if r["recall_at_5"] is not None]
        print(system, "n", len(group), "median seconds", round(median(r["seconds"] for r in group), 2),
              "recall@5", mean(r["recall_at_5"] for r in measured) if measured else None,
              "MRR (retrieved pages)", mean(r["reciprocal_rank"] for r in measured) if measured else None)


if __name__ == "__main__":
    run()
