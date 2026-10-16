"""Reward functions, looked up by name.

Trainers NEVER import a reward function directly — they do `REWARDS[cfg.task]`.
That is what makes adding a task later a new file plus one config line instead of
a refactor of the training scripts.

To add a task:
    1. new module in this package
    2. decorate the function with @register("your_task")
    3. import it below so the decorator runs
    4. set `task: your_task` in a config
"""

from __future__ import annotations

from .registry import REWARDS, get, register

# Import for side effects: the decorators populate REWARDS.
from . import countdown as _countdown  # noqa: F401

__all__ = ["REWARDS", "register", "get"]
