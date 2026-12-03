"""Build the persistent FAISS + BM25 index from parsed chunks (step 2 of 2).

  python scripts/build_index.py                       # SEC dev + FinanceBench corpus
  python scripts/build_index.py --datasets sec_edgar  # dev corpus only
  python scripts/build_index.py --force               # rebuild even if unchanged
Use FINGROUND_INDEX_NAME to keep several indexes side by side.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from finground_rag.config import get_settings  # noqa: E402
from finground_rag.index_store import CorpusIndex, build_index  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["sec_edgar", "financebench"],
                    choices=["sec_edgar", "financebench"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("httpx", "huggingface_hub", "sentence_transformers", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    s = get_settings()
    info = build_index(s, args.datasets, force=args.force)
    idx = CorpusIndex.load(s.index_dir)          # reload = persistence check
    summary = {k: info[k] for k in ("status", "index_name", "num_chunks", "num_documents", "embed_model",
                                    "embed_model_revision", "embed_dim", "corpus_fingerprint")}
    summary["reloaded_ok"] = idx.faiss_index.ntotal == info["num_chunks"]
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
