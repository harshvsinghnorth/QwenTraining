"""Tests for the Countdown reward. Pure Python — no torch, no GPU, no network.

These pass out of the box; the reward function ships implemented. They are here
because the interesting cases are not the correct answers, they are the SHORTCUTS.
Every low-scoring row below is something a policy genuinely finds within a few
hundred GRPO steps if you leave the door open.

Run just these:  pytest -k rewards
"""

from __future__ import annotations

import pytest

from postrain.rewards.countdown import (
    CORRECT_REWARD,
    FORMAT_REWARD,
    countdown_reward,
    extract_answer,
    safe_eval,
    score_one,
)

FULL = FORMAT_REWARD + CORRECT_REWARD

NUMS = [44, 19, 35]

CASES = [
    # (completion, target, expected reward, what it tests)
    ("<answer>(44 - 19) * 35</answer>", 875, FULL, "correct with parens"),
    ("<answer>44 + 19 + 35</answer>", 98, FULL, "correct, simple"),
    ("<answer>35 * 19 - 44</answer>", 621, FULL, "correct, reordered"),
    ("<answer>98</answer>", 98, FORMAT_REWARD, "writes the target directly"),
    ("<answer>44 + 19</answer>", 63, FORMAT_REWARD, "drops a number"),
    ("<answer>44 + 19 + 35 + 35</answer>", 133, FORMAT_REWARD, "reuses a number"),
    ("<answer>44 + 19 + 30</answer>", 93, FORMAT_REWARD, "invents a number"),
    ("<answer></answer>", 98, FORMAT_REWARD, "empty tags earn format only"),
    ("the answer is 98", 98, 0.0, "no tags at all"),
]


@pytest.mark.parametrize("text,target,expected,label", CASES)
def test_score_one(text, target, expected, label):
    assert score_one(text, NUMS, target) == pytest.approx(expected), label


def test_reasoning_before_answer_is_fine():
    """The <think> block contains numbers; only <answer> is parsed."""
    text = (
        "<think>44 * 19 is 836, too big. 44 + 19 = 63, plus 35 = 98. "
        "Let me also consider 100 and 7.</think>\n<answer>44 + 19 + 35</answer>"
    )
    assert score_one(text, NUMS, 98) == pytest.approx(FULL)


def test_last_answer_block_wins():
    text = "<answer>44 + 19</answer> wait no <answer>44 + 19 + 35</answer>"
    assert score_one(text, NUMS, 98) == pytest.approx(FULL)


def test_extract_answer_none_when_absent():
    assert extract_answer("no tags here") is None


# --- safe_eval must not be a code execution primitive -----------------------


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os').system('echo pwned')",
        "open('/etc/passwd').read()",
        "(lambda: 1)()",
        "[x for x in range(10)]",
        "2 ** 999999999",  # power operator is not allowlisted: would hang
        "eval('1+1')",
        "globals()",
        "44 if True else 19",
        "True",
    ],
)
def test_safe_eval_rejects_non_arithmetic(expr):
    assert safe_eval(expr) is None


def test_safe_eval_rejects_overlong_input():
    assert safe_eval("1+" * 200 + "1") is None


def test_safe_eval_handles_division_by_zero():
    assert safe_eval("1 / 0") is None


@pytest.mark.parametrize(
    "expr,value",
    [
        ("2 + 3", 5),
        ("2 * 3 - 1", 5),
        ("(2 + 3) * 4", 20),
        ("-5 + 10", 5),
        ("10 / 4", 2.5),
    ],
)
def test_safe_eval_arithmetic(expr, value):
    assert safe_eval(expr) == pytest.approx(value)


def test_injection_earns_format_credit_only():
    """An injection attempt is inert, and scores as a malformed answer."""
    text = "<answer>__import__('os')</answer>"
    assert score_one(text, NUMS, 98) == pytest.approx(FORMAT_REWARD)


# --- the TRL-facing entry point ---------------------------------------------


def test_countdown_reward_batch_signature():
    """TRL passes completions plus every dataset column as kwargs."""
    rewards = countdown_reward(
        completions=["<answer>3 * 7 + 2</answer>", "nope"],
        nums=[[3, 7, 2], [3, 7, 2]],
        target=[23, 23],
        prompts=["ignored", "ignored"],
        trainer_state=None,
    )
    assert rewards == pytest.approx([FULL, 0.0])


def test_countdown_reward_accepts_conversational_completions():
    """Conversational datasets give message dicts, not strings."""
    rewards = countdown_reward(
        completions=[[{"role": "assistant", "content": "<answer>3 * 7 + 2</answer>"}]],
        nums=[[3, 7, 2]],
        target=[23],
    )
    assert rewards == pytest.approx([FULL])


def test_registry_lookup():
    from postrain.rewards import get

    assert get("countdown") is countdown_reward


def test_registry_rejects_unknown_task():
    from postrain.rewards import get

    with pytest.raises(KeyError, match="no reward registered"):
        get("not_a_task")
