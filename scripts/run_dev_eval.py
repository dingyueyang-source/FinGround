"""Small retrieval comparison on the hand-written SEC dev questions (config/dev_queries_sec.json).

A retrieved chunk is relevant if it comes from the expected filing and contains one of the
expected evidence strings. Two settings:
  filtered    company / fiscal_year / filing_type filters given (how the team will call it)
  unfiltered  no filters: search the whole index (SEC dev + FinanceBench PDFs)
Metrics: hit@1, hit@5, MRR@10 and doc-hit@5 (expected filing in top 5). 20 questions only:
use it as a sanity check and for coarse choices, not for fine-grained tuning.

  python scripts/run_dev_eval.py --rerank-models cross-encoder/ms-marco-MiniLM-L-6-v2 BAAI/bge-reranker-base
"""
from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from finground_rag.api import FinGroundRetriever  # noqa: E402
from finground_rag.config import PROJECT_ROOT, get_settings  # noqa: E402


def relevant(r, q) -> bool:
    return r.document_id == q["expected_document"] and any(e in r.text for e in q["evidence_any"])


def evaluate(ret: FinGroundRetriever, qs: list[dict], mode: str, rerank: bool, filtered: bool) -> dict:
    hit1 = hit5 = doc5 = 0
    rr, lat, per_q = [], [], []
    for q in qs:
        kw = dict(company=q["company"], fiscal_year=q["fiscal_year"], filing_type=q["filing_type"]) if filtered else {}
        t = time.perf_counter()
        res = ret.retrieve(q["question"], top_k=10, mode=mode, rerank=rerank, **kw)
        lat.append((time.perf_counter() - t) * 1000)
        ranks = [i for i, r in enumerate(res, 1) if relevant(r, q)]
        first = ranks[0] if ranks else None
        hit1 += first == 1
        hit5 += bool(first and first <= 5)
        rr.append(1 / first if first else 0.0)
        doc5 += any(r.document_id == q["expected_document"] for r in res[:5])
        per_q.append({"id": q["id"], "first_relevant_rank": first})
    n = len(qs)
    return {"mode": mode, "rerank": rerank, "filtered": filtered, "n": n,
            "hit@1": round(hit1 / n, 3), "hit@5": round(hit5 / n, 3), "mrr@10": round(sum(rr) / n, 3),
            "doc_hit@5": round(doc5 / n, 3), "median_latency_ms": round(statistics.median(lat), 1),
            "per_question": per_q}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerank-models", nargs="+", default=[get_settings().rerank_model])
    ap.add_argument("--rerank-batch-size", type=int, default=get_settings().rerank_batch_size)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "dev_retrieval_eval.json"))
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    sys.stdout.reconfigure(encoding="utf-8")
    qs = json.loads((PROJECT_ROOT / "config" / "dev_queries_sec.json").read_text(encoding="utf-8"))["queries"]
    base = FinGroundRetriever(get_settings())
    runs = []
    for filtered in (True, False):
        for mode in ("bm25", "vector", "hybrid"):
            runs.append(evaluate(base, qs, mode, False, filtered) | {"rerank_model": None})
        for m in args.rerank_models:
            base.settings = replace(base.settings, rerank_model=m)
            base._reranker = None
            try:
                base.reranker.batch_size = args.rerank_batch_size
                runs.append(evaluate(base, qs, "hybrid", True, filtered) | {"rerank_model": m})
            except (RuntimeError, MemoryError) as e:   # e.g. CPU out-of-memory for a large reranker
                runs.append({"mode": "hybrid", "rerank": True, "filtered": filtered, "rerank_model": m,
                             "error": f"{type(e).__name__}: {str(e)[:200]}"})
            base._reranker = None
    out = {"queries": len(qs), "index": base.index.info["index_name"],
           "num_chunks": base.index.info["num_chunks"], "runs": runs}
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"{'setting':<11}{'config':<52}{'hit@1':>7}{'hit@5':>7}{'MRR':>7}{'doc@5':>7}{'ms':>9}")
    for r in runs:
        if "error" in r:
            print(f"{'filtered' if r['filtered'] else 'unfiltered':<11}hybrid + rerank ({r['rerank_model']}): {r['error']}")
            continue
        cfg = r["mode"] + (f" + rerank ({r['rerank_model']})" if r["rerank"] else "")
        print(f"{'filtered' if r['filtered'] else 'unfiltered':<11}{cfg:<52}{r['hit@1']:>7}{r['hit@5']:>7}"
              f"{r['mrr@10']:>7}{r['doc_hit@5']:>7}{r['median_latency_ms']:>9}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
