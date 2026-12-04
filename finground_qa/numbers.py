"""Reading numbers the way they are printed in filings.

Filings write the same value in many ways: "1,577", "(1,577)" for a negative number,
"$ 1.6 billion", "12.5%", "−3.2" with a Unicode minus. These helpers find every number in a
piece of evidence so the checker can confirm that a figure the LLM extracted really appears on
the cited page, and parse the scale of a unit string ("in millions", "USD thousands").
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Optional

SCALE_WORDS = {
    "thousand": 1e3, "thousands": 1e3, "k": 1e3,
    "million": 1e6, "millions": 1e6, "mm": 1e6, "mn": 1e6, "m": 1e6,
    "billion": 1e9, "billions": 1e9, "bn": 1e9, "b": 1e9,
    "trillion": 1e12, "trillions": 1e12, "tn": 1e12,
}

# A number as printed: optional "(" or minus, optional "$", digits with thousands commas or plain,
# optional decimals, optional ")" and "%", optional scale word right after.
_NUMBER = re.compile(
    r"(?P<open>\()?\s*(?P<minus>[-−–])?\s*\$?\s*"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"\s*(?P<close>\))?\s*(?P<pct>%)?"
    r"(?:\s*(?P<scale>thousand|million|billion|trillion)s?\b)?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class NumberMention:
    value: float          # signed value as printed (parentheses or minus -> negative), before scale
    raw: str              # the matched text
    percent: bool
    scale: float          # 1 unless a scale word follows ("1.6 billion" -> 1e9)


def parse_number(text: str) -> Optional[float]:
    """Parse one printed number ("(1,234.5)", "$12", "−3%") into a float; None if not a number."""
    if text is None:
        return None
    s = str(text).strip()
    m = _NUMBER.fullmatch(s) or _NUMBER.search(s)
    if not m:
        return None
    mention = _to_mention(m)
    return mention.value * mention.scale if mention else None


def _to_mention(m: re.Match) -> Optional[NumberMention]:
    try:
        v = float(m.group("num").replace(",", ""))
    except ValueError:
        return None
    negative = bool(m.group("minus")) or (bool(m.group("open")) and bool(m.group("close")))
    scale = SCALE_WORDS.get((m.group("scale") or "").lower(), 1.0)
    return NumberMention(-v if negative else v, m.group(0).strip(), bool(m.group("pct")), scale)


def numbers_in_text(text: str) -> list[NumberMention]:
    """Every number in a block of evidence text."""
    out = []
    for m in _NUMBER.finditer(text or ""):
        mention = _to_mention(m)
        if mention is not None:
            out.append(mention)
    return out


def unit_scale(unit: Optional[str]) -> Optional[float]:
    """Scale named in a unit string: '(Dollars in millions)' -> 1e6, 'USD thousands' -> 1e3.

    Returns None when the string names no scale (e.g. 'USD', '%', 'shares').
    """
    if not unit:
        return None
    words = re.findall(r"[a-z]+", unit.lower())
    for w in words:
        if w in ("thousand", "thousands", "million", "millions", "billion", "billions",
                 "trillion", "trillions"):
            return SCALE_WORDS[w]
    return None


def _close(a: float, b: float, rel: float = 1e-6) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=1e-9)


def value_in_text(value: float, text: str, allow_rescale: bool = True) -> Optional[NumberMention]:
    """The printed number in `text` that `value` was read from, or None.

    Signs are ignored ("(1,577)" supports both 1577 and -1577, since a question may ask for an
    outflow as a positive amount). With allow_rescale, a value is also accepted when it equals a
    printed number times a power of 1000 ("1.6 billion" supports 1600 in millions), and a scale
    word next to the number is honoured.
    """
    if value is None or not math.isfinite(value):
        return None
    target = abs(value)
    for m in numbers_in_text(text):
        printed = abs(m.value)
        if _close(target, printed):
            return m
        if m.percent and _close(target * 100, printed):     # "66%" read as 0.66
            return m
        if allow_rescale:
            if m.scale != 1.0 and _close(target, printed * m.scale):
                return m
            for p in (1e3, 1e6, 1e9, 1e-3, 1e-6, 1e-9):
                if printed and _close(target, printed * p):
                    return m
    return None


def format_number(value: float, unit: Optional[str] = None) -> str:
    """Readable number: thousands separators, 2 decimals unless the value is whole."""
    if value is None or not math.isfinite(value):
        return str(value)
    unit = (unit or "").strip()
    if "%" in unit:
        return f"{value:,.2f}".rstrip("0").rstrip(".") + "%"
    if abs(value - round(value)) < 1e-9 and abs(value) < 1e15:
        text = f"{round(value):,}"
    elif abs(value) >= 100:
        text = f"{value:,.2f}"
    else:
        text = f"{value:,.4f}".rstrip("0").rstrip(".")
    if unit.lower() in ("x", "ratio", "times"):
        return f"{text}x"
    return f"{text} {unit}" if unit else text
