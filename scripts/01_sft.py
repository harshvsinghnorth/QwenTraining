"""Stage 1 — SFT. Teaches the output FORMAT, not the task.

A base model continues documents; it does not answer. This stage makes its output
parseable, which is what stage 4 needs to get any reward signal at all.

    python scripts/01_sft.py --config configs/tiny.yaml   # CPU smoke test
    python scripts/01_sft.py --config configs/sft.yaml    # the real run

What to measure (all three go in the results table):
    format_adherence  0% -> ~99%. This is the product of this stage.
    pass_at_1         will move a little. Not supposed to move much.
    held-out loss     confirms you are not overfitting a few thousand examples.

TODO(you):
  1. load cfg.data.bootstrap_file into a prompt-completion Dataset
  2. hand it to SFTTrainer with the args below
  3. push the adapter to the Hub
  4. run postrain.eval against it and commit the JSON to results/
"""

from __future__ import annotations

from postrain import config, data


def main() -> None:
    cfg = config.parse_args(__doc__.splitlines()[0])
    data.assert_template()
    config.assert_t4_safe(cfg.train)

    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    peft_config = LoraConfig(task_type="CAUSAL_LM", **dict(cfg.lora))

    args = SFTConfig(
        output_dir=f"checkpoints/{cfg.name}",
        completion_only_loss=cfg.train.completion_only_loss,
        num_train_epochs=cfg.train.num_train_epochs,
        per_device_train_batch_size=cfg.train.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.train.gradient_accumulation_steps,
        learning_rate=cfg.train.learning_rate,
        lr_scheduler_type=cfg.train.get("lr_scheduler_type", "cosine"),
        warmup_ratio=cfg.train.get("warmup_ratio", 0.03),
        max_length=cfg.train.max_length,
        gradient_checkpointing=cfg.train.gradient_checkpointing,
        fp16=cfg.train.fp16,
        bf16=cfg.train.bf16,          # must be False — assert_t4_safe enforces it
        save_steps=cfg.train.get("save_steps", 50),
        logging_steps=10,
        report_to=cfg.train.get("report_to", []),
    )

    # --- TODO: load the bootstrapped dataset ----------------------------
    # from datasets import load_dataset
    # ds = load_dataset("json", data_files=cfg.data.bootstrap_file, split="train")
    # expected columns: {"prompt": str, "completion": str}
    raise NotImplementedError("wire up the dataset — see this module's docstring")

    SFTTrainer(
        model=cfg.model.base,
        args=args,
        train_dataset=ds,
        peft_config=peft_config,
    ).train()


if __name__ == "__main__":
    main()
