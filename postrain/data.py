"""Prompt format, dataset loading, and the frozen eval split.

THE PROMPT TEMPLATE IS DEFINED HERE AND NOWHERE ELSE.

A mismatch between the format SFT trains on and the format GRPO generates with is
the single most expensive bug in this project: nothing raises, every metric just
quietly underperforms, and you lose a weekend. Every stage script calls
`assert_template()` at startup. If you deliberately change the template, you must
retrain from stage 1 and bump TEMPLATE_VERSION.
"""

from __future__ import annotations

import hashlib
from typing import Any, Iterable

COUNTDOWN_DATASET = "Jiayi-Pan/Countdown-Tasks-3to4"

TEMPLATE_VERSION = 1

COUNTDOWN_PROMPT = (
    "Using the numbers {nums}, create an arithmetic expression that equals {target}. "
    "You may use + - * / and parentheses, and each number exactly once. "
    "Reason step by step inside <think></think>, then give only the final "
    "expression inside <answer></answer>."
)

#: Hash of the template as the models were trained on it. Pinned, not computed at
#: import time, so an accidental edit is caught instead of silently accepted.
TEMPLATE_SHA256 = "51516d13ddf4d96f471183a8bc560da4617ec0b7609639ab57788a9da9322d51"

# Few-shot seeds for the bootstrap stage (scripts/00_bootstrap.py). Hand-written,
# deliberately short, and in exactly the target format.
FEWSHOT = [
    {
        "nums": [3, 7, 2],
        "target": 23,
        "completion": (
            "<think>7 * 3 = 21, and 21 + 2 = 23. That uses 7, 3 and 2 once "
            "each.</think>\n<answer>7 * 3 + 2</answer>"
        ),
    },
    {
        "nums": [10, 4, 5],
        "target": 30,
        "completion": (
            "<think>10 * 5 = 50, too big. 10 * 4 = 40, minus 5 is 35. "
            "Try (10 - 4) * 5 = 30.</think>\n<answer>(10 - 4) * 5</answer>"
        ),
    },
    {
        "nums": [8, 1, 6, 2],
        "target": 20,
        "completion": (
            "<think>8 + 6 = 14, plus 2 is 16, plus 1 is 17. Not it. "
            "6 * 2 = 12, plus 8 = 20, and 1 is left over, so multiply by 1: "
            "(6 * 2 + 8) * 1 = 20.</think>\n<answer>(6 * 2 + 8) * 1</answer>"
        ),
    },
]


def template_hash() -> str:
    """SHA-256 of the live template string."""
    payload = f"v{TEMPLATE_VERSION}|{COUNTDOWN_PROMPT}".encode()
    return hashlib.sha256(payload).hexdigest()


def assert_template() -> None:
    """Fail loudly if the prompt format drifted since the models were trained.

    Call this at the top of every stage script. Do not bypass it: if you changed
    the template on purpose, bump TEMPLATE_VERSION, update TEMPLATE_SHA256 to the
    value in the error message, and retrain from stage 1.
    """
    actual = template_hash()
    if actual != TEMPLATE_SHA256:
        raise RuntimeError(
            "prompt template has changed since the pinned hash.\n"
            f"  pinned: {TEMPLATE_SHA256}\n"
            f"  actual: {actual}\n"
            "Every stage must share one format. If this change is intended, bump "
            "TEMPLATE_VERSION, set TEMPLATE_SHA256 to the actual value above, and "
            "retrain from stage 1 — a model trained on the old format scores ~0 "
            "under the new one."
        )


def format_prompt(nums: Iterable[int], target: int) -> str:
    """Render one Countdown problem into the canonical prompt."""
    nums = list(nums)
    return COUNTDOWN_PROMPT.format(nums=nums, target=target)


def as_chat(nums: Iterable[int], target: int) -> list[dict[str, str]]:
    """Conversational form, for TRL's chat-template path."""
    return [{"role": "user", "content": format_prompt(nums, target)}]


# ---------------------------------------------------------------------------
# dataset loading
# ---------------------------------------------------------------------------

#: Deterministic eval slice. Frozen forever: never train on these indices.
EVAL_SEED = 20260903
EVAL_SIZE = 200


def _load_countdown(split: str = "train"):
    from datasets import load_dataset  # local import: keeps tests torch/HF-free

    return load_dataset(COUNTDOWN_DATASET, split=split)


def eval_indices(dataset_len: int, size: int = EVAL_SIZE) -> list[int]:
    """The frozen eval indices. Pure function of (dataset_len, size, EVAL_SEED).

    Deterministic across machines and library versions — it uses stdlib `random`
    with an explicit seed rather than a dataset shuffle, whose implementation can
    change between `datasets` releases.
    """
    import random

    rng = random.Random(EVAL_SEED)
    return sorted(rng.sample(range(dataset_len), size))


def eval_split(max_nums: int = 4) -> list[dict[str, Any]]:
    """The frozen 200-problem eval set. Every reported number comes from here.

    Returns plain dicts so the eval harness has no `datasets` dependency at
    call time and the set can be cached as JSON.
    """
    ds = _load_countdown()
    keep = set(eval_indices(len(ds)))
    rows = []
    for i in sorted(keep):
        row = ds[i]
        if len(row["nums"]) <= max_nums:
            rows.append({"nums": list(row["nums"]), "target": int(row["target"])})
    return rows


def train_split(n_rows: int, max_nums: int = 4) -> list[dict[str, Any]]:
    """Training problems, with the frozen eval indices removed."""
    ds = _load_countdown()
    banned = set(eval_indices(len(ds)))
    rows = []
    for i in range(len(ds)):
        if i in banned:
            continue
        row = ds[i]
        if len(row["nums"]) > max_nums:
            continue
        rows.append({"nums": list(row["nums"]), "target": int(row["target"])})
        if len(rows) >= n_rows:
            break
    return rows


def to_prompt_dataset(rows: list[dict[str, Any]]):
    """Rows -> a HF Dataset with the columns TRL's GRPOTrainer expects.

    `prompt` is consumed by the trainer; `nums` and `target` ride along and are
    handed to the reward function through **kwargs.
    """
    from datasets import Dataset

    return Dataset.from_list(
        [
            {
                "prompt": as_chat(r["nums"], r["target"]),
                "nums": r["nums"],
                "target": r["target"],
            }
            for r in rows
        ]
    )
