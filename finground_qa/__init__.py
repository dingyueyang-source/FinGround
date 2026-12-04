"""FinGround answer module: LLM extraction, restricted calculator, checks and refusal.

Builds on finground_rag (retrieval). Import this package before finground_rag in a new process:
on macOS, faiss and torch each ship an OpenMP runtime, and loading both crashes the process
(segmentation fault) unless OpenMP is limited to one thread, which is set here.
"""
import os
import sys

if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from .calculator import CalculatorError, evaluate  # noqa: E402
from .llm import LLMClient, LLMError  # noqa: E402
from .pipeline import FinGroundQA  # noqa: E402
from .schema import QAResult  # noqa: E402

__all__ = ["FinGroundQA", "QAResult", "LLMClient", "LLMError", "evaluate", "CalculatorError"]
