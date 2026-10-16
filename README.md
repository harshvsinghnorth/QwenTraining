# postrain

**Post-training a 0.5B language model on a single free-tier T4: SFT → reward model → DPO → GRPO.**

Two post-training paths from one checkpoint — what a learned reward signal fixes,
what a verifiable one fixes, and where each fails.

> Status: in progress. Results tables below are placeholders until the runs land.

---

## The question

Post-training turns a base model that continues text into one that does something
useful. There are two ways to supply the training signal, and they are good at
different things:

- **Learned signal** — a reward model trained on human preference pairs, then DPO.
  Works for anything subjective ("explain this simply", "write a polite refusal").
  Cannot exceed the preference data it was given.
- **Verifiable signal** — a checker that returns 1.0 when the answer is actually
  correct, then GRPO. Works for math and code. Lets the model discover solution
  strategies that appear nowhere in its training data.

This repo implements both from the same SFT checkpoint and measures the difference.
The task for the verifiable branch is Countdown arithmetic: given `[44, 19, 35]`
and a target of 98, produce `44 + 19 + 35`.

Everything runs on one T4 (16 GB) within Kaggle's free 30 GPU-hours/week.
Total compute: ~28 GPU-hours.

## Results

### Countdown (verifiable branch)

| Checkpoint | Format adherence | pass@1 | Mean length |
|---|---|---|---|
| Qwen2.5-0.5B (base) | — | — | — |
| Qwen2.5-0.5B-Instruct (reference) | — | — | — |
| + SFT | — | — | — |
| + GRPO | — | — | — |

All numbers are greedy-decoded pass@1 on a frozen 200-problem eval set
(`EVAL_SEED = 20260903`), never trained on.

### Preference alignment (learned branch)

| Checkpoint | Win rate vs SFT | KL from ref | Mean length |
|---|---|---|---|
| + SFT | 50% (reference) | 0.00 | — |
| + DPO (β=0.5) | — | — | — |
| + DPO (β=0.1) | — | — | — |
| + DPO (β=0.01) | — | — | — |

Reward model held-out preference accuracy: **—**

### Plots

- `results/grpo/pass_at_1.png` — the headline: pass@1 vs training step
- `results/grpo/length.png` — mean completion length vs step
- `results/dpo/beta_sweep.png` — win rate and KL against β
- `results/rm/length_bias.png` — reward vs response length

### Self-correction samples

Quotes from GRPO completion logs, verbatim. _(to be filled in)_

## What's in here

```
postrain/
  data.py            prompt format (pinned by hash), frozen eval split
  rewards/           registry + the Countdown checker (safe AST, anti-hack)
  losses.py          hand-written SFT masking, Bradley-Terry, DPO, GRPO advantages
  eval.py            pass@1 harness
scripts/             00_bootstrap, 01_sft, 02_rm, 03_dpo, 04_grpo
configs/             one YAML per stage, plus tiny.yaml (CPU) and grpo_smoke.yaml
tests/               9 reward cases + full specs for every loss
```

The losses in `postrain/losses.py` are implemented by hand and asserted equal to
TRL's on the same batch (`tests/test_losses.py::TestAgainstTRL`). The real training
runs use TRL's trainers.

## Running it

```bash
pip install -r requirements.txt
pytest                                               # 2 seconds, must be green

python -m postrain.eval --model Qwen/Qwen2.5-0.5B    # the baseline. do this first.
python scripts/01_sft.py --config configs/tiny.yaml   # CPU smoke test
python scripts/01_sft.py --config configs/sft.yaml    # real run, on Kaggle
```

Stage order matters: GRPO learns only from its own samples, so if SFT hasn't made
the output parseable, every reward is 0, every advantage is 0, and nothing trains.

## Notes on the T4

The T4 is Turing (`sm_75`): **no bf16, no FlashAttention-2**. Every config sets
`fp16=True, bf16=False`, and `postrain.config.assert_t4_safe` enforces it, because
TRL defaults to bf16 and the failure is silent rather than loud.

## Limitations

To be written honestly, and specifically. At minimum:

- The eval set is 200 problems, so differences of a few points are not meaningful.
- DPO win rate is judged by a reward model with measured length bias — circular.
  Mean length is reported alongside for this reason.
- One seed per configuration, because of the compute budget. Run-to-run variance
  is unmeasured.
- Countdown is narrow. Improvement here is not evidence of general reasoning
  gains, and no regression testing on other capabilities was done.

## Reading

- DPO — *Direct Preference Optimization: Your Language Model is Secretly a Reward Model* (Rafailov et al.)
- GRPO — introduced in the DeepSeekMath paper; the reasoning result is DeepSeek-R1
- Rejection-sampling SFT data — *STaR: Self-Taught Reasoner* (Zelikman et al.)
- [Countdown-Tasks-3to4](https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4)
