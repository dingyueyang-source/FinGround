"""Compatibility entry point for the command documented in docs/qa_module.zh.md."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.eval_financebench import predict, run

if __name__ == "__main__":
    run()
