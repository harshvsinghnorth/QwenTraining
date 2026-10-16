"""The reward registry.

A reward function has TRL 1.12's signature: it accepts `completions` plus every
column of the training dataset as keyword arguments, and returns one float per
completion.

    @register("my_task")
    def my_reward(completions, my_column, **kwargs):
        return [0.0 for _ in completions]

`**kwargs` is mandatory — TRL also passes `prompts`, `completion_ids`,
`trainer_state`, `log_extra`, `log_metric` and more, and a function without
**kwargs will raise at the first training step.
"""

from __future__ import annotations

from typing import Callable

REWARDS: dict[str, Callable] = {}


def register(name: str) -> Callable[[Callable], Callable]:
    """Register a reward function under `name`."""

    def deco(fn: Callable) -> Callable:
        if name in REWARDS:
            raise ValueError(
                f"reward {name!r} is already registered by "
                f"{REWARDS[name].__module__}.{REWARDS[name].__qualname__}"
            )
        REWARDS[name] = fn
        return fn

    return deco


def get(name: str) -> Callable:
    """Look up a reward function, with a useful error if it is missing."""
    try:
        return REWARDS[name]
    except KeyError as exc:
        raise KeyError(
            f"no reward registered for task {name!r}. Registered: "
            f"{sorted(REWARDS)}. Did you forget to import the module in "
            f"postrain/rewards/__init__.py?"
        ) from exc
