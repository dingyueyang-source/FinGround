"""FinGround answer pipeline: retrieve -> extract (LLM) -> calculate (Python) -> check -> answer or refuse.

    from finground_qa import FinGroundQA
    qa = FinGroundQA()
    result = qa.answer("What was 3M's capital expenditure in FY2018?")
    print(result.answer)

Each step is visible in the result: the evidence shown to the LLM, the figures it extracted with
their quotes, the formula, the calculation done in Python, the checks, and the citations. If the
evidence is missing or a check fails (after one chance to correct itself), the system says
"I don't know" instead of guessing.
"""
from __future__ import annotations

import logging
import re
import time
from datetime import date
from typing import Optional

from .calculator import CalculatorError, evaluate, substitute
from .checks import check_extraction
from .llm import LLMClient, LLMError
from .numbers import format_number
from .prompts import PROMPT_VERSION, SYSTEM_PROMPT, build_user_prompt
from .schema import CheckReport, Evidence, Extraction, QAResult

log = logging.getLogger(__name__)

# First words that are too common to identify a company on their own.
_AMBIGUOUS_FIRST_WORDS = {"american", "general", "bank", "best", "block", "foot", "home", "texas",
                          "united", "procter", "johnson", "lockheed", "the", "coca"}
_EXTRA_ALIASES = {"p g": "procter gamble", "pg": "procter gamble", "j j": "johnson johnson",
                  "jpm": "jpmorgan", "jp morgan": "jpmorgan", "coke": "coca cola", "exxon": "exxon mobil",
                  "xom": "exxon mobil", "amex": "american express", "bofa": "bank of america",
                  "unh": "unitedhealth group", "ti": "texas instruments", "msft": "microsoft",
                  "nvda": "nvidia", "mmm": "3m", "kraft": "kraft heinz", "mgm": "mgm resorts",
                  "ulta": "ulta beauty", "paypal": "paypal", "visa": "visa"}
_MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct",
                                         "nov", "dec"], 1)}
_DATE = re.compile(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+(\d{1,2}),?\s+((?:19|20)\d{2})\b",
                   re.I)
_YEAR_PATTERNS = [
    re.compile(r"\bFY\s?'?((?:19|20)\d{2})\b", re.I),
    re.compile(r"\bFY\s?'?(\d{2})\b", re.I),
    re.compile(r"\b((?:19|20)\d{2})\b"),
]


def _norm(s: str) -> str:
    from finground_rag.documents import normalize_company
    return normalize_company(s)


class FinGroundQA:
    def __init__(self, retriever=None, llm: Optional[LLMClient] = None, max_retries: int = 1):
        """`retriever` defaults to finground_rag.get_retriever(); `llm` to an LLMClient built from
        the environment, or None (retrieval-only mode) if no API key is set."""
        if retriever is None:
            from finground_rag import get_retriever
            retriever = get_retriever()
        self.retriever = retriever
        if llm is None and LLMClient.available():
            from finground_rag.config import get_settings
            llm = LLMClient(cache_dir=get_settings().work_dir / "llm_cache")
        self.llm = llm
        self.max_retries = max_retries
        self._docs = retriever.list_documents()
        self._aliases = self._build_aliases(self._docs)

    # ------------------------------------------------------------------ filters
    @staticmethod
    def _build_aliases(docs: list[dict]) -> dict[str, str]:
        """normalized alias -> company name as in the manifest."""
        names = sorted({d["company"] for d in docs})
        aliases: dict[str, str] = {}
        firsts: dict[str, set] = {}
        for name in names:
            key = _norm(name)
            aliases[key] = name
            first = key.split()[0] if key else ""
            firsts.setdefault(first, set()).add(name)
        for first, owners in firsts.items():
            if len(owners) == 1 and len(first) >= 4 and first not in _AMBIGUOUS_FIRST_WORDS:
                aliases.setdefault(first, next(iter(owners)))
        by_key = {_norm(n): n for n in names}
        for alias, target in _EXTRA_ALIASES.items():
            match = by_key.get(target) or next((n for k, n in by_key.items() if k.startswith(target)), None)
            if match:
                aliases.setdefault(alias, match)
        for d in docs:
            if d.get("ticker"):
                aliases.setdefault(d["ticker"].lower(), d["company"])
        return aliases

    def detect_company(self, question: str) -> Optional[str]:
        q = f" {_norm(question)} "
        best = None
        for alias, name in self._aliases.items():
            if f" {alias} " in q and (best is None or len(alias) > len(best[0])):
                best = (alias, name)
        return best[1] if best else None

    @staticmethod
    def detect_years(question: str) -> list[int]:
        years = set()
        for pat in _YEAR_PATTERNS:
            for y in pat.findall(question):
                y = int(y)
                years.add(2000 + y if y < 100 else y)
        return sorted(y for y in years if 1990 <= y <= 2100)

    @staticmethod
    def detect_dates(question: str) -> list[date]:
        """Full dates such as "December 31, 2023" or "Dec. 31 2023"."""
        out = []
        for mon, day, year in _DATE.findall(question):
            try:
                out.append(date(int(year), _MONTHS[mon.lower()[:3]], int(day)))
            except ValueError:
                pass
        return out

    def resolve_filters(self, question: str, company=None, fiscal_year=None, filing_type=None,
                        document_id=None, auto: bool = True) -> tuple[dict, list[str]]:
        """Filters for retrieval: explicit arguments win; otherwise company and year are read
        from the question. Returns (filters, notes)."""
        notes: list[str] = []
        filters = {"company": company, "fiscal_year": fiscal_year, "filing_type": filing_type,
                   "document_id": document_id}
        if document_id or not auto:
            return filters, notes
        if company is None:
            company = self.detect_company(question)
            if company:
                filters["company"] = company
                notes.append(f"company detected from the question: {company}")
        if fiscal_year is None and company:
            # A full date names a reporting period. Fiscal and calendar years differ (P&G's quarter
            # ended December 31, 2023 is in its fiscal 2024), so match the filing whose period ends then.
            key = _norm(company)
            for d_q in self.detect_dates(question):
                for d in self._docs:
                    end = d.get("period_end_date")
                    if (end and d.get("fiscal_year") and _norm(d["company"]).startswith(key)
                            and abs((date.fromisoformat(str(end)[:10]) - d_q).days) <= 7):
                        filters["fiscal_year"] = d["fiscal_year"]
                        notes.append(f"fiscal year filter: {d['fiscal_year']} (the period ending {d_q} is in "
                                     f"the company's fiscal {d['fiscal_year']})")
                        return filters, notes
            years = self.detect_years(question)
            if years:
                target = max(years)
                key = _norm(company)
                doc_years = sorted({d["fiscal_year"] for d in self._docs
                                    if d.get("fiscal_year") and _norm(d["company"]).startswith(key)})
                chosen = target if target in doc_years else next(
                    (y for y in doc_years if target < y <= target + 2), None)
                if chosen:
                    filters["fiscal_year"] = chosen
                    notes.append(f"fiscal year filter: {chosen} (question mentions {target})")
        return filters, notes

    # ------------------------------------------------------------------ main
    def answer(self, question: str, company=None, fiscal_year=None, filing_type=None, document_id=None,
               top_k: int = 6, mode: str = "hybrid", rerank: bool = True, auto_filters: bool = True,
               use_llm: bool = True, dataset: Optional[str] = None, run_checks: bool = True) -> QAResult:
        """Answer one question. Explicit filters win over the ones read from the question;
        `dataset` ("sec_edgar" or "financebench") limits the search to one corpus;
        `run_checks=False` skips the checks and the retry (ablation only)."""
        t0 = time.perf_counter()
        evidence, filters_used, timings = self.retrieve_evidence(
            question, company, fiscal_year, filing_type, document_id, top_k, mode, rerank, auto_filters, dataset)
        base = dict(question=question, filters=filters_used, evidence=[_brief(e) for e in evidence])

        if not evidence:
            return self._done(QAResult(status="refused", answer="I don't know: no matching filing text "
                                       "was found for this question.", refusal_reason="no evidence retrieved",
                                       **base), t0, timings)
        if not use_llm or self.llm is None:
            return self._done(QAResult(status="retrieval_only",
                                       answer="No LLM is configured, so only the most relevant pages are "
                                              "returned (set an LLM API key for full answers; see the "
                                              "README).",
                                       citations=[e.citation() for e in evidence], **base), t0, timings)

        result = answer_from_evidence(self.llm, question, evidence, self.max_retries, base, run_checks)
        timings.update(result.timings_ms)
        return self._done(result, t0, timings)

    def retrieve_evidence(self, question: str, company=None, fiscal_year=None, filing_type=None,
                          document_id=None, top_k: int = 6, mode: str = "hybrid", rerank: bool = True,
                          auto_filters: bool = True, dataset: Optional[str] = None
                          ) -> tuple[list[Evidence], dict, dict]:
        """Filters + retrieval. Returns (evidence E1..Ek, filters used with notes, timings)."""
        filters, notes = self.resolve_filters(question, company, fiscal_year, filing_type, document_id,
                                              auto_filters)
        search_filters = {k: v for k, v in filters.items() if v is not None}
        if dataset:
            search_filters["dataset"] = dataset
        t = time.perf_counter()
        resp = self.retriever.search(question, top_k=top_k, mode=mode, rerank=rerank, **search_filters)
        if not resp.results and "fiscal_year" in search_filters and fiscal_year is None:
            search_filters.pop("fiscal_year")
            notes.append("no evidence with the year filter; searched all years")
            resp = self.retriever.search(question, top_k=top_k, mode=mode, rerank=rerank, **search_filters)
        timings = {"retrieval": (time.perf_counter() - t) * 1000}
        evidence = [Evidence.from_chunk(f"E{i}", c) for i, c in enumerate(resp.results, 1)]
        return evidence, search_filters | ({"notes": notes} if notes else {}), timings

    @staticmethod
    def _done(result: QAResult, t0: float, timings: dict) -> QAResult:
        timings["total"] = (time.perf_counter() - t0) * 1000
        result.timings_ms = {k: round(v, 1) for k, v in timings.items()}
        return result


def answer_from_evidence(llm: LLMClient, question: str, evidence: list[Evidence], max_retries: int = 1,
                         base: Optional[dict] = None, run_checks: bool = True) -> QAResult:
    """Extract -> check -> calculate -> answer, given evidence (used for retrieved pages and for
    FinQA's supplied evidence). A failed check gets one chance to be corrected (generate, verify,
    revise); if it still fails, or the LLM says the evidence is insufficient, the result is a refusal."""
    by_id = {e.evidence_id: e for e in evidence}
    if base is None:
        base = dict(question=question, evidence=[_brief(e) for e in evidence])
    timings: dict[str, float] = {}

    def done(result: QAResult) -> QAResult:
        result.timings_ms = {k: round(v, 1) for k, v in timings.items()}
        return result

    user = build_user_prompt(question, evidence)
    feedback = ""
    llm_info = {"provider": llm.provider, "model": llm.model, "prompt": PROMPT_VERSION,
                "calls": 0, "cached": 0, "input_tokens": 0, "output_tokens": 0, "attempts": []}
    base = dict(base, llm=llm_info)
    extraction: Optional[Extraction] = None
    report = CheckReport(passed=False, errors=["no extraction"])
    t = time.perf_counter()
    for _ in range(max_retries + 1):
        prompt = user if not feedback else (
            f"{user}\n\nYour previous answer failed these checks:\n{feedback}\n"
            "Fix them using only the evidence, or set \"answerable\": false.")
        try:
            data, r = llm.complete_json(SYSTEM_PROMPT, prompt)
            llm_info["calls"] += 1
            llm_info["cached"] += int(r.cached)
            for k in ("input_tokens", "output_tokens"):
                llm_info[k] += int((r.usage or {}).get(k, 0))
            extraction = Extraction.from_json(data)
        except (LLMError, ValueError) as e:
            # An invalid reply (bad JSON or schema) gets the retry; any other LLMError is a provider
            # failure and is reported as such rather than as failed checks.
            if isinstance(e, LLMError) and "not valid JSON" not in str(e):
                timings["llm"] = (time.perf_counter() - t) * 1000
                return done(QAResult(status="refused", answer=f"I don't know: the LLM call failed ({e}).",
                                     refusal_reason="llm error",
                                     citations=[c.citation() for c in evidence], **base))
            extraction = None
            report = CheckReport(passed=False, errors=[f"invalid LLM output: {e}"])
            llm_info["attempts"].append({"errors": report.errors})
            feedback = "- " + str(e)
            continue
        report = check_extraction(extraction, by_id)
        llm_info["attempts"].append({"answerable": extraction.answerable, "errors": report.errors})
        if not run_checks:                       # ablation: keep the first extraction, ignore failed checks
            if report.errors:
                report = CheckReport(passed=True, warnings=["checks disabled: " + e for e in report.errors])
            break
        if report.passed:
            break
        feedback = "\n".join(f"- {err}" for err in report.errors)
    timings["llm"] = (time.perf_counter() - t) * 1000

    if extraction is None or not report.passed:
        return done(QAResult(status="refused", answer="I don't know: the figures could not be verified "
                                                      "against the retrieved pages.",
                             refusal_reason="checks failed", checks=_checks(report), values=_values(extraction),
                             citations=[e.citation() for e in evidence], **base))
    if not extraction.answerable:
        reason = extraction.reason or "the retrieved pages do not contain the answer"
        return done(QAResult(status="refused", answer=f"I don't know: {reason}",
                             refusal_reason="evidence insufficient", checks=_checks(report),
                             citations=[e.citation() for e in evidence], **base))

    cited_ids = _cited_ids(extraction, by_id)
    citations = [by_id[i].citation() for i in cited_ids]
    sources = "; ".join(_short_source(by_id[i]) for i in cited_ids)

    if extraction.answer_type == "text":
        text = extraction.text_answer.rstrip()
        return done(QAResult(status="answered", answer=f"{text} (Source: {sources})", answer_type="text",
                             citations=citations, checks=_checks(report), **base))

    variables = {v.name: v.value for v in extraction.values}
    try:
        value = evaluate(extraction.formula, variables)
    except CalculatorError as e:   # already checked; kept for safety
        return done(QAResult(status="refused", answer=f"I don't know: calculation failed ({e}).",
                             refusal_reason="calculation error", checks=_checks(report), **base))
    unit = extraction.result_unit or (extraction.values[0].unit if len(extraction.values) == 1 else "")
    shown = format_number(value, unit)
    calculation = None
    sentence = f"{shown}."
    if extraction.formula.strip() not in variables:
        calculation = f"{substitute(extraction.formula, variables)} = {format_number(value)}"
        sentence = f"{shown}. Calculation: {calculation}."
    return done(QAResult(status="answered", answer=f"{sentence} (Source: {sources})", answer_type="number",
                         value=value, unit=unit, formula=extraction.formula, calculation=calculation,
                         values=_values(extraction), citations=citations, checks=_checks(report), **base))


def direct_answer(llm: LLMClient, question: str, evidence: list[Evidence], closed_book: bool = False) -> dict:
    """Baseline: the LLM reads the same evidence and gives the final number itself (no
    calculator, no checks). `closed_book=True`: no evidence, the LLM answers from memory.
    Returns {"answerable", "value", "unit", "raw"}."""
    from .numbers import parse_number
    from .prompts import DIRECT_SYSTEM_PROMPT
    user = (f"Question: {question}\n\nNo filing text is provided: answer from what you know. "
            "Return the JSON object.") if closed_book else build_user_prompt(question, evidence)
    data, r = llm.complete_json(DIRECT_SYSTEM_PROMPT, user)
    answer = data.get("answer")
    value = answer if isinstance(answer, (int, float)) and not isinstance(answer, bool) else (
        parse_number(str(answer)) if answer is not None else None)
    return {"answerable": bool(data.get("answerable", value is not None)), "value": value,
            "unit": str(data.get("unit") or ""), "raw": answer, "cached": r.cached, "usage": r.usage}


def _cited_ids(extraction: Extraction, by_id: dict) -> list[str]:
    ids = [v.evidence_id for v in extraction.values] + extraction.cited_evidence + \
          [q["evidence_id"] for q in extraction.quotes]
    seen: list[str] = []
    for i in ids:
        if i in by_id and i not in seen:
            seen.append(i)
    return seen


def _short_source(e: Evidence) -> str:
    year = f" FY{e.fiscal_year}" if e.fiscal_year else ""
    where = e.locator.split(";")[0]
    return f"{e.company} {e.filing_type}{year}, {where}"


def _brief(e: Evidence) -> dict:
    return {"evidence_id": e.evidence_id, "chunk_id": e.chunk_id, "document_id": e.document_id,
            "locator": e.locator, "table_units": e.table_units, "score": e.score, "text": e.text}


def _values(extraction: Optional[Extraction]) -> list[dict]:
    if extraction is None:
        return []
    return [{"name": v.name, "value": v.value, "unit": v.unit, "period": v.period,
             "evidence_id": v.evidence_id, "quote": v.quote, "verified": v.verified,
             "matched_text": v.matched_text} for v in extraction.values]


def _checks(report: CheckReport) -> dict:
    return {"passed": report.passed, "errors": report.errors, "warnings": report.warnings}
