"""A verifiable countdown task: combine numbers with + - * / to reach a target.

Given a handful of integers and a target, a trajectory earns reward 1.0 iff its
final answer is an expression that uses **exactly** the given numbers
(each once) and evaluates **exactly** to the target. Anything else scores 0.

Two ideas make this trustworthy:

* The model's text is parsed with a tiny, whitelisted AST evaluator -- never
  `eval` -- so a malicious response like ``__import__('os')`` simply scores 0.
* All evaluation is done in :class:`fractions.Fraction`, so integer puzzles are
  judged with no floating-point error at all.

Part 2 uses :func:`reward` to turn a sampled ``Trajectory`` into a scalar.
"""

from __future__ import annotations

import ast
import random
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import List, Optional, Sequence, Set

from agentic_rl.config import Config


class ExpressionError(ValueError):
    """The candidate string is not a legal countdown expression."""


_BIN_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
}
_UNARY_OPS = {ast.UAdd: lambda a: a, ast.USub: lambda a: -a}

_ANSWER_LINE = re.compile(r"^\s*Answer\s*[:：]\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
_EXPR_CHARS = re.compile(r"[0-9+\-*/().]+")
_EXPR_TRANSLATION = str.maketrans({"×": "*", "÷": "/", "−": "-", "（": "(", "）": ")"})
_LATEX_CLEAN = [
    ("$", ""),
    ("`", ""),
    ("\\left", ""),
    ("\\right", ""),
    ("\\times", "*"),
    ("\\div", "/"),
    ("\\cdot", "*"),
    ("\\ast", "*"),
    ("\\,", ""),
    ("\\;", ""),
    ("\\!", ""),
]


# ---------------------------------------------------------------------------
# Safe evaluation
# ---------------------------------------------------------------------------
def _eval(node: ast.AST) -> Fraction:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ExpressionError("non-numeric constant")
        return Fraction(node.value) if isinstance(node.value, int) else Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Div) and right == 0:
            raise ExpressionError("division by zero")
        return _BIN_OPS[type(node.op)](left, right)
    raise ExpressionError(f"unsupported syntax: {type(node).__name__}")


def _numbers(node: ast.AST, out: List[Fraction]) -> None:
    if isinstance(node, ast.Expression):
        _numbers(node.body, out)
    elif isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ExpressionError("non-numeric constant")
        out.append(Fraction(node.value) if isinstance(node.value, int) else Fraction(str(node.value)))
    elif isinstance(node, ast.UnaryOp):
        _numbers(node.operand, out)
    elif isinstance(node, ast.BinOp):
        _numbers(node.left, out)
        _numbers(node.right, out)
    else:
        raise ExpressionError("unsupported syntax")


def evaluate_expression(expression: str) -> tuple[Fraction, List[Fraction]]:
    """Return ``(value, numbers_used)`` for one expression, or raise."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ExpressionError(f"syntax error: {exc.msg}") from None
    used: List[Fraction] = []
    _numbers(tree, used)
    return _eval(tree), used


def judge_answer(answer: str, numbers: Sequence[int], target: float) -> bool:
    """Judge one final-answer string: a single expression, optionally ``= <target>``."""
    s = answer.strip().rstrip(".").strip()
    for old, new in _LATEX_CLEAN:
        s = s.replace(old, new)
    s = s.replace(" ", "").translate(_EXPR_TRANSLATION)
    goal = Fraction(str(target))
    if "=" in s:
        left, right = s.rsplit("=", 1)
        right = right.strip()
        if right:
            try:
                rhs_value, _ = evaluate_expression(right)
            except ExpressionError:
                return False
            if rhs_value != goal:
                return False
        s = left.strip()
    if not s or not _EXPR_CHARS.fullmatch(s):
        return False
    try:
        value, used = evaluate_expression(s)
    except ExpressionError:
        return False
    expected = sorted(Fraction(int(n)) for n in numbers)
    return sorted(used) == expected and value == goal


# ---------------------------------------------------------------------------
# Puzzle construction
# ---------------------------------------------------------------------------
@dataclass
class CountdownProblem:
    problem_id: int
    numbers: List[int]
    target: int
    prompt: str
    hint: str  # one known solution, for display / verification only
    allow_reasoning: bool = False


def _prompt(numbers: Sequence[int], target: int, allow_reasoning: bool = False) -> str:
    listing = ", ".join(str(n) for n in numbers)
    if allow_reasoning:
        return (
            f"Using only the numbers {listing} exactly once each and the operations "
            f"+ - * / with parentheses, reach the target {target}. Write at most 5 "
            f"short lines of working. Double-check that the final expression uses "
            f"each number exactly once and evaluates exactly to {target}. End with "
            f"a single line:\nAnswer: <expression>"
        )
    return (
        f"Using only the numbers {listing} exactly once each and the operations "
        f"+ - * / with parentheses, write ONE expression equal to {target}. "
        f"Reply with a single line: Answer: <expression>. No explanation."
    )


def _combine(values: List[Fraction], texts: List[str], rng: random.Random) -> tuple[Fraction, str]:
    """Fold numbers pairwise into a random expression tree."""
    if len(values) == 1:
        return values[0], texts[0]
    order = list(range(len(values)))
    rng.shuffle(order)
    split = rng.randint(1, len(values) - 1)
    left_v, left_s = _combine([values[i] for i in order[:split]], [texts[i] for i in order[:split]], rng)
    right_v, right_s = _combine([values[i] for i in order[split:]], [texts[i] for i in order[split:]], rng)
    op = rng.choice("+-*/")
    if op == "/" and right_v == 0:
        op = "+"
    value = {
        "+": lambda: left_v + right_v,
        "-": lambda: left_v - right_v,
        "*": lambda: left_v * right_v,
        "/": lambda: left_v / right_v,
    }[op]()
    return value, f"({left_s} {op} {right_s})"


def solve(numbers: Sequence[int], target: float) -> Optional[str]:
    """Exact search for one solution; returns an expression string or None."""
    goal = Fraction(str(target))
    items = [(Fraction(int(n)), str(int(n))) for n in numbers]

    def search(state: List[tuple[Fraction, str]]) -> Optional[str]:
        if len(state) == 1:
            value, text = state[0]
            return text if value == goal else None
        size = len(state)
        for i in range(size):
            for j in range(size):
                if i == j:
                    continue
                left, right = state[i], state[j]
                rest = [state[k] for k in range(size) if k != i and k != j]
                options = [
                    ("+", left[0] + right[0]),
                    ("-", left[0] - right[0]),
                    ("*", left[0] * right[0]),
                ]
                if right[0] != 0:
                    options.append(("/", left[0] / right[0]))
                for op, value in options:
                    found = search(rest + [(value, f"({left[1]} {op} {right[1]})")])
                    if found is not None:
                        return found
        return None

    return search(items)


def _random_problem(rng: random.Random, num_numbers: int, max_number: int):
    """A solvable ``(numbers, target, hint)``; the target is one random combination's value."""
    numbers = [rng.randint(1, max_number) for _ in range(num_numbers)]
    value, hint = _combine([Fraction(n) for n in numbers], [str(n) for n in numbers], rng)
    if value.denominator != 1 or value <= 0:
        return None
    return numbers, int(value), hint


def _make_problem(pid: int, numbers: List[int], target: int, hint: str, task) -> CountdownProblem:
    return CountdownProblem(
        pid, numbers, target, _prompt(numbers, target, task.allow_reasoning), hint,
        allow_reasoning=task.allow_reasoning,
    )


def build_problems(cfg: Config, count: int | None = None, seed: int | None = None) -> List[CountdownProblem]:
    """Curated ``{numbers, target}`` problems, or freshly generated solvable ones.

    Each problem is a set of numbers plus a target to reach with + - * /. When
    ``puzzles`` is empty, ``task.count`` solvable problems are generated (each
    target derived from a random combination, so it is solvable by construction).
    Pass ``seed`` to draw a different batch (the trainer advances it every step).
    """
    task = cfg.task

    if task.puzzles:
        problems: List[CountdownProblem] = []
        for pid, entry in enumerate(task.puzzles):
            if not isinstance(entry, dict) or "numbers" not in entry or "target" not in entry:
                raise ValueError('each puzzle must be {"numbers": [...], "target": T}')
            nums = [int(n) for n in entry["numbers"]]
            target = int(entry["target"])
            hint = solve(nums, target) or "<unsolvable>"
            problems.append(_make_problem(pid, nums, target, hint, task))
        return problems

    total = task.count if count is None else count
    rng = random.Random((cfg.seed + 7919) if seed is None else seed)
    seen: Set[tuple] = set()
    problems = []
    while len(problems) < total:
        got = _random_problem(rng, task.num_numbers, task.max_number)
        if got is None:
            continue
        numbers, target, hint = got
        key = (tuple(sorted(numbers)), target)
        if key in seen:
            continue
        seen.add(key)
        problems.append(_make_problem(len(problems), numbers, target, hint, task))
    return problems


SYSTEM_PROMPT = (
    "You are solving the countdown game. Use the given numbers exactly once each, "
    "with + - * / and parentheses, to reach the target. You may verify subexpressions "
    "with <calc>EXPRESSION</calc>. When you have a valid expression, end with a line: "
    "Answer: EXPRESSION."
)


def reward(problem: CountdownProblem, trajectory) -> float:
    """Verifiable reward: 1.0 for a correct ``Answer: <expression>``, else 0.0.

    With ``problem.allow_reasoning`` only the last ``Answer:`` line is judged;
    otherwise the response must be a single ``Answer: <expression>`` line.
    """
    text = trajectory.meta.get("final_text") or trajectory.response_text
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        return 0.0  # still inside the reasoning block (e.g. truncated)
    if problem.allow_reasoning:
        matches = _ANSWER_LINE.findall(text)
        if not matches:
            return 0.0
        answer = matches[-1]
    else:
        lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
        if len(lines) != 1:
            return 0.0
        match = _ANSWER_LINE.match(lines[0])
        if match is None:
            return 0.0
        answer = match.group(1)
    return 1.0 if judge_answer(answer, problem.numbers, problem.target) else 0.0
