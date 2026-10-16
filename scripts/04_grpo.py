"""Stage 4 — GRPO. The only stage where the model can exceed its training data.

It generates its own attempts, the checker scores them, and better-than-average
attempts get reinforced. No preference data, no reward model — just a function
that returns 1.0 when the arithmetic is right.

    python scripts/04_grpo.py --config configs/grpo_smoke.yaml   # ALWAYS FIRST
    python scripts/04_grpo.py --config configs/grpo.yaml         # ~16 GPU-hours

The smoke run is not optional. 16 GPU-hours is most of a Kaggle week; do not
spend it on a config you have not watched move. In the smoke run you are looking
for exactly two things:
    1. non-zero reward variance within groups
    2. completions that parse
If mean reward is pinned at 0.1, stage 1 did not take. Stop and fix SFT.

The two plots that are the actual deliverable:
    pass@1 on the frozen eval set vs step, against the week-1 baseline
    mean completion length vs step — climbs on its own; nobody optimizes for it

Then grep the completion logs for backtracking ("that gives 21, not 24 — let me
try...") and quote two or three verbatim in the README. Nobody taught it to check
its own work.

TODO(you):
  1. build the prompt dataset with data.to_prompt_dataset(data.train_split(...))
  2. resolve the SFT adapter as the starting policy
  3. train with GRPOTrainer and the registry reward
  4. log pass@1 every 50 steps, not just training reward
  5. save both curves and the self-correction samples to results/grpo/
"""

from __future__ import annotations

from postrain import config, data
from postrain.rewards import get as get_reward


def main() -> None:
    cfg = config.parse_args(__doc__.splitlines()[0])
    data.assert_template()
    config.assert_t4_safe(cfg.train)

    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    peft_config = LoraConfig(task_type="CAUSAL_LM", **dict(cfg.lora))
    reward_fn = get_reward(cfg.task)   # the registry: never import rewards directly

    args = GRPOConfig(
        output_dir=f"checkpoints/{cfg.name}",
        num_generations=cfg.grpo.num_generations,
        max_completion_length=cfg.grpo.max_completion_length,
        temperature=cfg.grpo.temperature,       # 1.0. never lower it.
        epsilon=cfg.grpo.epsilon,
        beta=cfg.grpo.beta,                     # TRL 1.12 defaults this to 0.0
        scale_rewards=cfg.grpo.scale_rewards,
        loss_type=cfg.grpo.loss_type,
        max_steps=cfg.train.max_steps,
        per_device_train_batch_size=cfg.train.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.train.gradient_accumulation_steps,
        learning_rate=cfg.train.learning_rate,
        gradient_checkpointing=cfg.train.gradient_checkpointing,
        fp16=cfg.train.fp16,
        bf16=cfg.train.bf16,
        save_steps=cfg.train.get("save_steps", 50),
        log_completions=cfg.train.log_completions,
        logging_steps=1,
    )

    rows = data.train_split(
        n_rows=cfg.data.get("train_rows", 20000),
        max_nums=cfg.data.get("max_nums", 4),
    )
    ds = data.to_prompt_dataset(rows)
    # columns: prompt (consumed by the trainer), nums + target (ride along to the
    # reward function through **kwargs)

    # --- TODO: resolve the starting policy ------------------------------
    # model = cfg.model.sft_adapter or cfg.model.base
    raise NotImplementedError("resolve the SFT adapter — see this module's docstring")

    GRPOTrainer(
        model=model,
        args=args,
        reward_funcs=reward_fn,
        train_dataset=ds,
        peft_config=peft_config,
    ).train()


if __name__ == "__main__":
    main()
