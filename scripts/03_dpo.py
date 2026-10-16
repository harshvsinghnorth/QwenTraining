"""Stage 3 — DPO. Preference optimization with no reward model and no RL loop.

The policy is its own implicit reward model, so the reward model cancels out of
the math and the whole thing reduces to a loss on preference pairs.

    python scripts/03_dpo.py --config configs/dpo.yaml
    python scripts/03_dpo.py --config configs/dpo.yaml --override train.beta=0.01

RUN THE SWEEP: beta = 0.5, 0.1, 0.01. The last one is expected to collapse into
repetitive text that games the objective while the loss looks excellent. Capture
those samples — a plot of win rate and KL against beta with a degenerate sample
quoted underneath is one of the most convincing things you can put in a README.
It shows you understand that a falling loss is not a better model.

The reference model is free: passing peft_config makes TRL use the LoRA-disabled
base as the reference, so there is no second model in VRAM.

JUDGE HONESTLY: scoring DPO-vs-SFT with your stage-2 reward model is circular,
because that RM has measured length bias and DPO may have made the model longer.
Report mean response length next to every win rate and name the limitation.

TODO(you):
  1. load the preference dataset
  2. train with DPOTrainer at each beta in cfg.sweep.beta
  3. log KL from the reference every step
  4. compute win rate vs the SFT checkpoint, with mean length beside it
  5. save the beta sweep plot and the degenerate samples to results/dpo/
"""

from __future__ import annotations

from postrain import config


def main() -> None:
    cfg = config.parse_args(__doc__.splitlines()[0])
    config.assert_t4_safe(cfg.train)

    from peft import LoraConfig
    from trl import DPOConfig, DPOTrainer

    peft_config = LoraConfig(task_type="CAUSAL_LM", **dict(cfg.lora))

    args = DPOConfig(
        output_dir=f"checkpoints/{cfg.name}-beta{cfg.train.beta}",
        beta=cfg.train.beta,
        loss_type=cfg.train.loss_type,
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

    # --- TODO: load dataset, resolve the SFT adapter --------------------
    # model = cfg.model.sft_adapter or cfg.model.base
    # ds = load_dataset(cfg.data.dataset, split=f"train[:{cfg.data.train_rows}]")
    raise NotImplementedError("wire up the dataset — see this module's docstring")

    DPOTrainer(
        model=model,
        args=args,
        train_dataset=ds,
        peft_config=peft_config,   # TRL handles the reference model from this
    ).train()


if __name__ == "__main__":
    main()
