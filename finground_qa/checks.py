"""Checks run on every extraction before an answer is shown.

Errors make the system refuse ("I don't know"); warnings are returned with the answer.

1. Every cited evidence id (E1, E2, ...) was actually retrieved.
2. Every extracted number appears in the evidence it cites (signs and thousands commas
   ignored, the same number written with another scale accepted).
3. The quote the LLM copied appears in that evidence (warning only: small copy differences
   are common, and check 2 already ties the number to the page).
4. Unit scales agree: a value labelled "USD thousands" taken from a table "in millions" is an
   error; values with different scales in one formula get a warning.
5. The formula uses only the extracted variables and can be evaluated.
6. Text answers cite at least one retrieved evidence block.
"""
from __future__ import annotations

import re

from .calculator import CalculatorError, evaluate, variable_names
from .numbers import unit_scale, value_in_text
from .schema import CheckReport, Evidence, Extraction


def _normalize(s: str) -> str:
    s = s.lower().replace("’", "'").replace("−", "-")
    s = re.sub(r"[|$]", " ", s)
    return " ".join(s.split())


def quote_in_text(quote: str, text: str) -> bool:
    q = _normalize(quote)
    return bool(q) and q in _normalize(text)


def check_extraction(extraction: Extraction, evidence: dict[str, Evidence]) -> CheckReport:
    errors: list[str] = []
    warnings: list[str] = []

    if not extraction.answerable:
        return CheckReport(passed=True)

    for eid in extraction.cited_evidence:
        if eid not in evidence:
            errors.append(f"cites {eid}, which was not retrieved")

    if extraction.answer_type == "text":
        cited = [e for e in extraction.cited_evidence if e in evidence]
        cited += [q["evidence_id"] for q in extraction.quotes if q["evidence_id"] in evidence]
        if not extraction.text_answer:
            errors.append("text answer is empty")
        if not cited:
            errors.append("text answer cites no retrieved evidence")
        for q in extraction.quotes:
            ev = evidence.get(q["evidence_id"])
            if ev and q["quote"] and not quote_in_text(q["quote"], ev.text):
                warnings.append(f"quote not found verbatim in {q['evidence_id']}: \"{q['quote'][:80]}\"")
        return CheckReport(passed=not errors, errors=errors, warnings=warnings)

    # numeric answer
    if not extraction.values:
        errors.append("numeric answer has no extracted values")
    scales = {}
    for v in extraction.values:
        ev = evidence.get(v.evidence_id)
        if ev is None:
            errors.append(f"{v.name}: cites {v.evidence_id or 'no evidence'}, which was not retrieved")
            v.verified = False
            continue
        match = value_in_text(v.value, ev.text)
        v.verified = match is not None
        v.matched_text = match.raw if match else None
        if match is None:
            errors.append(f"{v.name} = {v.value:g} does not appear in {v.evidence_id} ({ev.locator})")
        if v.quote and not quote_in_text(v.quote, ev.text):
            warnings.append(f"{v.name}: quote not found verbatim in {v.evidence_id}")
        table_scale, value_scale = unit_scale(ev.table_units), unit_scale(v.unit)
        if table_scale and value_scale and table_scale != value_scale and match is not None \
                and abs(abs(v.value) - abs(match.value)) < 1e-9 * max(1.0, abs(v.value)):
            # same digits as printed but a different scale than the table states
            errors.append(f"{v.name}: unit '{v.unit}' disagrees with the table units {ev.table_units}")
        scales[v.name] = value_scale

    distinct = {s for s in scales.values() if s}
    if len(distinct) > 1:
        warnings.append("extracted values use different scales: " +
                        ", ".join(f"{n} ({u})" for n, u in
                                  ((v.name, v.unit) for v in extraction.values)))

    if not extraction.formula:
        errors.append("numeric answer has no formula")
    else:
        try:
            unknown = variable_names(extraction.formula) - {v.name for v in extraction.values}
            if unknown:
                errors.append(f"formula uses undefined names: {', '.join(sorted(unknown))}")
            else:
                evaluate(extraction.formula, {v.name: v.value for v in extraction.values})
        except CalculatorError as e:
            errors.append(f"formula error: {e}")

    return CheckReport(passed=not errors, errors=errors, warnings=warnings)
