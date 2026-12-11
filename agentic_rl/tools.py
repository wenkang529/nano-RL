"""A tiny calculator tool for the multi-turn agent.

The model writes ``<calc>EXPRESSION</calc>`` inline; ``extract_calc_calls`` pulls
the expressions out and ``CalculatorTool.run`` evaluates them with a whitelisted
AST walk -- arbitrary Python (``__import__`` and friends) is never executed.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}

_CALL_RE = re.compile(r"<calc>\s*(.*?)\s*</calc>", re.DOTALL)
_MAX_EXPR_LEN = 200
_MAX_ABS_EXPONENT = 64


class CalculatorError(ValueError):
    """The expression is not a legal arithmetic expression."""


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalculatorError("only numeric constants are allowed")
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, (ast.Div, ast.Mod)) and right == 0:
            raise CalculatorError("division by zero")
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_ABS_EXPONENT:
            raise CalculatorError("exponent too large")
        result = _BIN_OPS[type(node.op)](left, right)
        if not math.isfinite(result):
            raise CalculatorError("non-finite result")
        return float(result)
    raise CalculatorError(f"unsupported syntax: {type(node).__name__}")


def safe_eval(expression: str) -> float:
    expression = expression.strip()
    if not expression:
        raise CalculatorError("empty expression")
    if len(expression) > _MAX_EXPR_LEN:
        raise CalculatorError("expression too long")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise CalculatorError(f"syntax error: {exc.msg}") from None
    return _eval_node(tree)


def format_number(value: float) -> str:
    if value == int(value) and abs(value) < 1e16:
        return str(int(value))
    return f"{value:.6g}"


@dataclass
class CalculatorTool:
    name: str = "calculator"
    description: str = "Evaluate an arithmetic expression with + - * / ** and parentheses."

    def run(self, expression: str) -> str:
        """Always returns text: the tool must never crash the rollout loop."""
        try:
            return format_number(safe_eval(expression))
        except CalculatorError as exc:
            return f"Error: {exc}"


def extract_calc_calls(text: str) -> list[str]:
    """All ``<calc>...</calc>`` expressions in an assistant message, in order."""
    return [match.strip() for match in _CALL_RE.findall(text) if match.strip()]
