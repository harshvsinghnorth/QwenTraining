"""YAML config loading with attribute access.

Every hyperparameter that affects a result lives in a committed file under configs/.
No argparse flags for hyperparameters — if it changes a number, it goes in the YAML
so the run is reproducible from the repo alone.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


class Config(dict):
    """dict with attribute access, so cfg.train.learning_rate works."""

    def __getattr__(self, name: str) -> Any:
        try:
            value = self[name]
        except KeyError as exc:
            raise AttributeError(
                f"config has no key {name!r}; present keys: {sorted(self)}"
            ) from exc
        return Config(value) if isinstance(value, dict) else value

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


def load(path: str | Path) -> Config:
    """Load a config by path or by bare name ('tiny' -> configs/tiny.yaml)."""
    p = Path(path)
    if not p.exists():
        candidate = CONFIG_DIR / (p.name if p.suffix else f"{p.name}.yaml")
        if not candidate.exists():
            raise FileNotFoundError(
                f"no config at {p} or {candidate}; available: "
                f"{sorted(f.stem for f in CONFIG_DIR.glob('*.yaml'))}"
            )
        p = candidate
    with p.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    data["_path"] = str(p)
    return Config(data)


def parse_args(description: str) -> Config:
    """Standard entry point for every script in scripts/.

    Usage:  python scripts/01_sft.py --config configs/tiny.yaml
    """
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", required=True, help="path or bare name of a YAML config")
    ap.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="dotted override for a one-off experiment, e.g. train.beta=0.01. "
        "Anything you want to keep belongs in a committed config instead.",
    )
    ns = ap.parse_args()
    cfg = load(ns.config)
    for item in ns.override:
        key, _, raw = item.partition("=")
        _set_dotted(cfg, key, yaml.safe_load(raw))
    return cfg


def _set_dotted(cfg: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = cfg
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def assert_t4_safe(train_cfg: dict) -> None:
    """The T4 is sm_75: fp16 only, no bf16, no FlashAttention-2.

    TRL defaults bf16=True, so a config that merely forgets to say otherwise will
    misbehave without raising. Call this at the top of every stage script.
    """
    if train_cfg.get("bf16"):
        raise ValueError(
            "bf16=True but the target GPU is a T4 (sm_75), which has no bf16 support. "
            "Set fp16=True, bf16=False."
        )
