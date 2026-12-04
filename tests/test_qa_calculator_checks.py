"""Answer module: calculator, number matching and checks (no index, no LLM needed)."""
import math

import pytest

from finground_qa.calculator import CalculatorError, evaluate, substitute, variable_names
from finground_qa.checks import check_extraction
from finground_qa.numbers import format_number, numbers_in_text, parse_number, unit_scale, value_in_text
from finground_qa.schema import Evidence, Extraction


# ---------------------------------------------------------------- calculator
def test_calculator_basic_and_functions():
    v = {"a": 5829.0, "b": 5735.0}
    assert evaluate("(a - b) / b * 100", v) == pytest.approx(1.6390584)
    assert evaluate("avg(a, b)", v) == pytest.approx(5782)
    assert evaluate("round(a / b, 2)", v) == 1.02
    assert evaluate("max(a, b) - min(a, b)", v) == 94
    assert evaluate("(end / start) ** (1 / 3) - 1", {"end": 133.1, "start": 100}) == pytest.approx(0.1)
    assert evaluate("-a", v) == -5829
    assert variable_names("abs(a) + b * 2") == {"a", "b"}


@pytest.mark.parametrize("formula", [
    "__import__('os').system('ls')", "a.__class__", "[x for x in (1, 2)]", "'abc'", "a if b else 1",
    "open('f')", "lambda: 1", "a; b", "sum([1, 2])", "abs(a, key=1)",
])
def test_calculator_rejects_code(formula):
    with pytest.raises(CalculatorError):
        evaluate(formula, {"a": 1.0, "b": 2.0})


def test_calculator_errors():
    with pytest.raises(CalculatorError, match="division by zero"):
        evaluate("a / (b - b)", {"a": 1.0, "b": 2.0})
    with pytest.raises(CalculatorError, match="unknown name"):
        evaluate("a + c", {"a": 1.0})
    with pytest.raises(CalculatorError):
        evaluate("10 ** 1000")
    with pytest.raises(CalculatorError):
        evaluate("(-8) ** 0.5")
    with pytest.raises(CalculatorError):
        evaluate("")


def test_substitute_shows_the_calculation():
    assert substitute("(a - b) / b * 100", {"a": 5829.0, "b": 5735.0}) == "(5829 - 5735) / 5735 * 100"


# ---------------------------------------------------------------- numbers
def test_parse_number_formats():
    assert parse_number("1,577") == 1577
    assert parse_number("(1,577)") == -1577
    assert parse_number("$ 12.5") == 12.5
    assert parse_number("− 3.2") == -3.2
    assert parse_number("1.6 billion") == 1.6e9
    assert parse_number("abc") is None


def test_numbers_in_table_row():
    row = "Purchases of property, plant and equipment (PP&E) | (1,577) | (1,373) | (1,420)"
    values = [m.value for m in numbers_in_text(row)]
    assert -1577 in values and -1373 in values and -1420 in values


def test_value_in_text_signs_and_scales():
    text = "Net cash used in investing activities | (1,577) | 2,335 ; revenue of $1.6 billion; margin 12.5%"
    assert value_in_text(1577, text) is not None          # sign ignored
    assert value_in_text(-1577, text) is not None
    assert value_in_text(1600, text) is not None          # 1.6 billion read in millions
    assert value_in_text(12.5, text) is not None
    assert value_in_text(1578, text) is None              # a different number
    assert value_in_text(float("nan"), text) is None


def test_unit_scale():
    assert unit_scale("(Dollars in millions)") == 1e6
    assert unit_scale("USD thousands") == 1e3
    assert unit_scale("%") is None


def test_format_number():
    assert format_number(1577.0, "USD millions") == "1,577 USD millions"
    assert format_number(1.6390584, "%") == "1.64%"
    assert format_number(0.8312, "x") == "0.8312x"
    assert format_number(1234.5678) == "1,234.57"


# ---------------------------------------------------------------- checks
def _evidence():
    e1 = Evidence("E1", "fb_X::00001", "fb_X", "3M", "10-K", 2018, "PDF page 60", "Cash Flow\n"
                  "(Millions) | 2018 | 2017\nPurchases of PP&E | (1,577) | (1,373)",
                  table_units="(Millions)")
    e2 = Evidence("E2", "fb_X::00002", "fb_X", "3M", "10-K", 2018, "PDF page 61", "Net sales were $32,765 million.")
    return {"E1": e1, "E2": e2}


def _extraction(**over):
    data = {"answerable": True, "answer_type": "number",
            "values": [{"name": "capex_2018", "value": 1577, "unit": "USD millions", "period": "FY2018",
                        "evidence_id": "E1", "quote": "Purchases of PP&E | (1,577)"}],
            "formula": "capex_2018", "result_unit": "USD millions", "cited_evidence": ["E1"]}
    data.update(over)
    return Extraction.from_json(data)


def test_checks_pass_for_a_supported_value():
    report = check_extraction(_extraction(), _evidence())
    assert report.passed, report.errors


def test_checks_fail_for_a_number_not_on_the_page():
    ext = _extraction(values=[{"name": "capex_2018", "value": 1588, "unit": "USD millions",
                               "evidence_id": "E1", "quote": "x"}])
    report = check_extraction(ext, _evidence())
    assert not report.passed
    assert any("does not appear" in e for e in report.errors)


def test_checks_fail_for_unknown_evidence_and_wrong_formula():
    ext = _extraction(cited_evidence=["E9"], formula="capex_2018 / revenue")
    report = check_extraction(ext, _evidence())
    assert not report.passed
    assert any("E9" in e for e in report.errors)
    assert any("undefined" in e for e in report.errors)


def test_checks_fail_for_wrong_scale():
    ext = _extraction(values=[{"name": "capex_2018", "value": 1577, "unit": "USD thousands",
                               "evidence_id": "E1", "quote": "Purchases of PP&E | (1,577)"}])
    report = check_extraction(ext, _evidence())
    assert not report.passed
    assert any("disagrees with the table units" in e for e in report.errors)


def test_text_answer_needs_citations():
    ext = Extraction.from_json({"answerable": True, "answer_type": "text", "text_answer": "Sales grew.",
                                "quotes": [], "cited_evidence": []})
    assert not check_extraction(ext, _evidence()).passed
    ext = Extraction.from_json({"answerable": True, "answer_type": "text", "text_answer": "Sales grew.",
                                "quotes": [{"evidence_id": "E2", "quote": "Net sales were $32,765 million."}],
                                "cited_evidence": ["E2"]})
    assert check_extraction(ext, _evidence()).passed


def test_extraction_validation():
    with pytest.raises(ValueError):
        Extraction.from_json({"answerable": "yes"})
    with pytest.raises(ValueError):
        Extraction.from_json({"answerable": True, "values": [{"name": "bad name", "value": 1}]})
    with pytest.raises(ValueError):
        Extraction.from_json({"answerable": True, "values": [{"name": "a", "value": "n/a"}]})
    ext = Extraction.from_json({"answerable": True, "values": [{"name": "a", "value": "(1,577)"}]})
    assert ext.values[0].value == -1577 and math.isfinite(ext.values[0].value)


def test_finqa_percent_gold_in_fraction_or_points():
    from finground_qa.metrics import finqa_correct
    assert finqa_correct(14.46, "%", 0.1446, True, "14.46%")          # gold stored as a fraction
    assert finqa_correct(15.53, "%", 15.52764, True, "15.53%")        # gold program multiplied by 100
    assert finqa_correct(0.1553, "", 15.52764, True, "15.53%")
    assert not finqa_correct(15.53, "%", 0.1446, True, "14.46%")
