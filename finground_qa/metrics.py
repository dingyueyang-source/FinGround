"""Scoring rules fixed in the proposal (section 5), used by every evaluation script.

- Amounts and ratios: correct within 1% relative error, or within 0.01 absolute when the true
  value is between -1 and 1.
- Percentages: correct within 0.1 percentage points.
"""
from __future__ import annotations

import math
import re
from typing import Optional


def amount_correct(pred: Optional[float], gold: float) -> bool:
    if pred is None or not math.isfinite(pred):
        return False
    if -1 < gold < 1:
        return abs(pred - gold) <= 0.01
    return abs(pred - gold) <= 0.01 * abs(gold)


def percent_correct(pred_pct: Optional[float], gold_pct: float) -> bool:
    """Both in percentage points (14.46 means 14.46%)."""
    if pred_pct is None or not math.isfinite(pred_pct):
        return False
    return abs(pred_pct - gold_pct) <= 0.1 + 1e-9


def _gold_in_points(gold: float, gold_answer: str) -> bool:
    """FinQA stores most percentages as fractions (exe_ans 0.1446, answer "14.46%"), but when the gold
    program multiplies by 100 the stored value is already in points (15.53, answer "15.53%").
    The written answer tells which: the reading closer to it is the right one."""
    m = re.search(r"-?\d[\d,]*\.?\d*", gold_answer or "")
    if not m:
        return False
    written = float(m.group().replace(",", ""))
    return abs(gold - written) < abs(gold * 100 - written)


def finqa_correct(pred: Optional[float], pred_unit: str, gold: float, gold_is_percent: bool,
                  gold_answer: str = "") -> bool:
    """FinQA stores percentages as fractions (0.1446 for 14.46%), or in points when the gold program
    multiplies by 100 (see _gold_in_points; needs `gold_answer`).

    A prediction marked '%' is read in percentage points. An unmarked prediction may be a
    fraction (0.1446) or already in points (14.46); both readings are accepted for both systems,
    so the comparison does not depend on how the model chose to write a percentage.
    """
    if pred is None:
        return False
    if gold_is_percent:
        gold_pct = gold if _gold_in_points(gold, gold_answer) else gold * 100
        if "%" in (pred_unit or ""):
            return percent_correct(pred, gold_pct)
        return percent_correct(pred * 100, gold_pct) or percent_correct(pred, gold_pct)
    if "%" in (pred_unit or ""):
        return amount_correct(pred / 100, gold) or amount_correct(pred, gold)
    return amount_correct(pred, gold)
