"""Stage 2 — reward model. The learned-signal branch.

Countdown has a checker and does not need this. You build it to understand the
half of post-training where no checker can exist, and to get the comparison that
makes the project interesting.

    python scripts/02_rm.py --config configs/rm.yaml

What to measure:
    preference accuracy on held-out pairs. 65-75% is the HONEST range; claiming
    more suggests a leak.
    reward vs response length, scattered with a fitted line. You will probably
    find a positive correlation — the model partly learned "longer is better".
    That is length bias, and having measured it yourself is worth more in a
    writeup than citing it.

TODO(you):
  1. load and subset cfg.data.dataset
  2. train with RewardTrainer (it sets num_labels=1 for you)
  3. compute held-out preference accuracy
  4. make the reward-vs-length scatter, save to results/rm/
"""

from __future__ import annotations

from postrain import config


def main() -> None:
    cfg = config.parse_args(__doc__.splitlines()[0])
    config.assert_t4_safe(cfg.train)

    from peft import LoraConfig
    from trl import RewardConfig, RewardTrainer

    peft_config = LoraConfig(task_type="SEQ_CLS", **dict(cfg.lora))

    args = RewardConfig(
        output_dir=f"checkpoints/{cfg.name}",
        num_train_epochs=cfg.train.num_train_epochs,
        per_device_train_batch_size=cfg.train.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.train.gradient_accumulation_steps,
        learning_rate=cfg.train.learning_rate,
        max_length=cfg.train.max_length,
        gradient_checkpointing=cfg.train.gradient_checkpointing,
        fp16=cfg.train.fp16,
        bf16=cfg.train.bf16,
        logging_steps=10,
    )

    # --- TODO: load the preference dataset ------------------------------
    # from datasets import load_dataset
    # ds = load_dataset(cfg.data.dataset, split=f"train[:{cfg.data.train_rows}]")
    # columns: prompt / chosen / rejected
    raise NotImplementedError("wire up the dataset — see this module's docstring")

    RewardTrainer(
        model=cfg.model.base,
        args=args,
        train_dataset=ds,
        peft_config=peft_config,
    ).train()


if __name__ == "__main__":
    main()
