"""Countdown arithmetic reward.

Given a list of numbers and a target, the model must produce an expression that
uses each number exactly once and evaluates to the target.

Two things matter more than the arithmetic:

1. NEVER eval() model output. We parse with `ast` and walk an allowlist of node
   types. `safe_eval` returns None on anything it does not recognise.

2. Check that the model used each supplied number exactly once. Without that
   check the policy discovers it can write the target value directly and collect
   full reward, and you will not notice for two hundred steps.

Reward shape:
    0.0   no parseable <answer> block
    0.1   well-formed answer (format credit)
    1.0   format + an expression that is number-faithful and hits the target
"""

from __future__ import annotations

import ast
import operator
import re
from typing import Any, Sequence

from .registry import register

FORMAT_REWARD = 0.1
CORRECT_REWARD = 0.9  # added on top of FORMAT_REWARD
TOLERANCE = 1e-5

_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_INT_RE = re.compile(r"\d+")

_OPS: dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_eval(expr: str) -> float | None:
    """Evaluate an arithmetic expression. Returns None if it is not one.

    Allowlist only: numeric literals, + - * / and unary +/-. No names, calls,
    attributes, comprehensions, power operator (which is a cheap way to make the
    checker hang), or anything else. Division by zero returns None rather than
    raising.
    """

    def _ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError("non-numeric constant")
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](_ev(node.left), _ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](_ev(node.operand))
        raise ValueError(f"disallowed node: {type(node).__name__}")

    if len(expr) > 256:  # a 'valid' expression is never this long
        return None
    try:
        return _ev(ast.parse(expr, mode="eval"))
    except Exception:
        return None


def extract_answer(text: str) -> str | None:
    """Pull the contents of the last <answer> block, or None."""
    matches = _ANSWER_RE.findall(text)
    return matches[-1].strip() if matches else None


def score_one(text: str, nums: Sequence[int], target: float) -> float:
    """Reward for a single completion. Pure, no torch, trivially testable."""
    answer = extract_answer(text)
    if answer is None:
        return 0.0

    reward = FORMAT_REWARD

    # number-faithfulness: each supplied number exactly once, nothing invented
    used = [int(x) for x in _INT_RE.findall(answer)]
    if sorted(used) != sorted(int(n) for n in nums):
        return reward

    value = safe_eval(answer)
    if value is not None and abs(value - target) < TOLERANCE:
        reward += CORRECT_REWARD
    return reward


def _as_text(completion: Any) -> str:
    """TRL gives strings for plain datasets, message dicts for conversational."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
        return str(last)
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    return str(completion)


@register("countdown")
def countdown_reward(completions, nums, target, **kwargs) -> list[float]:
    """TRL reward function. `nums` and `target` arrive via **kwargs from the dataset.

    Args:
        completions: one entry per generated completion (str or message list)
        nums: list of number-lists, aligned with completions
        target: list of targets, aligned with completions

    Returns:
        one float per completion
    """
    return [
        score_one(_as_text(c), ns, t) for c, ns, t in zip(completions, nums, target)
    ]
