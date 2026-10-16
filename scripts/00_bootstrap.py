"""Stage 0 — bootstrap the SFT dataset by rejection sampling.

The Countdown dataset has no solutions, so stage 1's training data does not exist
yet. We generate it: few-shot an instruct model, sample many completions, and keep
only the ones our checker verifies as correct.

This is rejection sampling (the idea behind STaR): the model's rare successes
become supervised training data. Expect a low single-digit yield — and REPORT THE
YIELD RATE, it is a result in its own right.

    python scripts/00_bootstrap.py --config configs/sft.yaml

Cost: ~2 GPU-hours on a T4, the expensive half of week 2. Generation-bound.

TODO(you):
  1. build the few-shot prefix from data.FEWSHOT
  2. batch-generate k completions per problem at temperature 1.0
  3. score with REWARDS[cfg.task]; keep reward >= 1.0
  4. write JSONL rows {"prompt": ..., "completion": ...} to cfg.data.bootstrap_file
  5. print and save the yield rate to results/bootstrap/yield.json
"""

from __future__ import annotations

import json
from pathlib import Path

from postrain import config, data
from postrain.rewards import get as get_reward

SAMPLES_PER_PROBLEM = 8
TEMPERATURE = 1.0


def main() -> None:
    cfg = config.parse_args(__doc__.splitlines()[0])
    data.assert_template()

    reward_fn = get_reward(cfg.task)
    problems = data.train_split(
        n_rows=cfg.data.get("train_rows", 20000),
        max_nums=cfg.data.get("max_nums", 4),
    )
    print(f"{len(problems)} problems, {SAMPLES_PER_PROBLEM} samples each")

    # --- TODO: generation loop ------------------------------------------
    # from transformers import AutoModelForCausalLM, AutoTokenizer
    # few_shot = "".join(
    #     data.format_prompt(ex["nums"], ex["target"]) + "\n" + ex["completion"] + "\n\n"
    #     for ex in data.FEWSHOT
    # )
    # ... batch generate, then:
    # rewards = reward_fn(completions=..., nums=..., target=...)
    # keep = [i for i, r in enumerate(rewards) if r >= 1.0]
    raise NotImplementedError("see the TODO list in this module's docstring")

    out = Path(cfg.data.bootstrap_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    # out.write_text("\n".join(json.dumps(r) for r in kept), encoding="utf-8")


if __name__ == "__main__":
    main()
