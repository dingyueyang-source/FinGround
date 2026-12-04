"""A restricted calculator: the LLM writes a formula, Python does the arithmetic.

The formula is parsed with Python's `ast` module and evaluated node by node. Only numbers,
variable names supplied by the extractor, + - * / ** and a few functions (abs, round, min, max,
avg) are allowed; anything else (attribute access, imports, comprehensions, strings) is
rejected before evaluation. `eval()` is never called, so a formula cannot run code.
"""
from __future__ import annotations

import ast
import math
import operator
from typing import Callable

MAX_FORMULA_LENGTH = 500
MAX_NODES = 200
MAX_ABS_EXPONENT = 100


class CalculatorError(ValueError):
    """The formula is not allowed or cannot be evaluated (unknown name, division by zero, ...)."""


def _avg(*xs):
    if not xs:
        raise CalculatorError("avg() needs at least one value")
    return sum(xs) / len(xs)


def _round(x, n=0):
    return round(x, int(n))


_BINARY: dict[type, Callable] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow,
}
_UNARY: dict[type, Callable] = {ast.USub: operator.neg, ast.UAdd: operator.pos}
FUNCTIONS: dict[str, Callable] = {"abs": abs, "round": _round, "min": min, "max": max, "avg": _avg}


def variable_names(formula: str) -> set[str]:
    """Names used in a formula (excluding allowed function names)."""
    tree = _parse(formula)
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id not in FUNCTIONS}


def _parse(formula: str) -> ast.Expression:
    if not isinstance(formula, str) or not formula.strip():
        raise CalculatorError("empty formula")
    if len(formula) > MAX_FORMULA_LENGTH:
        raise CalculatorError("formula too long")
    try:
        tree = ast.parse(formula.strip(), mode="eval")
    except SyntaxError as e:
        raise CalculatorError(f"invalid formula syntax: {e.msg}") from None
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise CalculatorError("formula too complex")
    return tree


def evaluate(formula: str, variables: dict[str, float] | None = None) -> float:
    """Evaluate `formula` with the given variables; returns a finite float."""
    variables = variables or {}
    tree = _parse(formula)

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
                and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in variables:
                raise CalculatorError(f"unknown name '{node.id}'")
            v = variables[node.id]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise CalculatorError(f"variable '{node.id}' is not a finite number")
            return float(v)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Div) and right == 0:
                raise CalculatorError("division by zero")
            if isinstance(node.op, ast.Pow):
                if abs(right) > MAX_ABS_EXPONENT:
                    raise CalculatorError("exponent too large")
                if left < 0 and not float(right).is_integer():
                    raise CalculatorError("fractional power of a negative number")
            return _BINARY[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in FUNCTIONS and not node.keywords:
            args = [ev(a) for a in node.args]
            try:
                return float(FUNCTIONS[node.func.id](*args))
            except (TypeError, ValueError) as e:
                raise CalculatorError(f"bad arguments for {node.func.id}(): {e}") from None
        raise CalculatorError(f"not allowed in a formula: {type(node).__name__}")

    try:
        result = ev(tree)
    except (OverflowError, ZeroDivisionError) as e:
        raise CalculatorError(str(e)) from None
    if not math.isfinite(result):
        raise CalculatorError("result is not a finite number")
    return result


def substitute(formula: str, variables: dict[str, float]) -> str:
    """The formula with each variable replaced by its value, for showing the calculation."""
    tree = _parse(formula)

    class _Sub(ast.NodeTransformer):
        def visit_Name(self, node):
            if node.id in variables:
                return ast.copy_location(ast.Constant(_compact(variables[node.id])), node)
            return node

    return ast.unparse(_Sub().visit(tree))


def _compact(v: float):
    return int(v) if float(v).is_integer() and abs(v) < 1e15 else v
