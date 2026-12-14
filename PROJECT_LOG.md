# Project log — postrain

A running record of **what this project is, how it is built, and every step taken**.
Read it top to bottom to understand the project; read the **Log** section at the
bottom to see what happened and in what order.

How this file is kept:

- Every working session adds a dated entry to the **Log** (newest at the bottom).
- When a file changes role, or a stage changes status, the **Architecture** and
  **Status board** sections are updated in the same commit.
- Numbers only go in here once they are in `results/`. This is a record, not a plan.

---

## 1. The project in one paragraph

We take a small base language model, **`Qwen/Qwen2.5-0.5B`**, and post-train it to
solve **Countdown** arithmetic puzzles by reasoning out loud. For example, given
`[44, 19, 35]` and target `98`, it should answer `<think>…</think><answer>44 + 19 + 35</answer>`.
We do it with the full post-training stack (SFT → reward model → DPO, and SFT → GRPO)
on **one free Kaggle T4 GPU** with a total budget of about **28 GPU-hours**. The
headline result is the **comparison** between two ways of producing a training signal:
one *learned* from human preference pairs (reward model + DPO), and one *computed*
by a checker that verifies the arithmetic (GRPO).

---

## 2. The pipeline

```
                 Qwen2.5-0.5B (base model)
                          │
       [0] bootstrap ─────┤  make SFT data: sample from Qwen-Instruct,
       (00_bootstrap.py)  │  keep only answers the checker verifies
                          ▼
                 [1] SFT  (01_sft.py)
                 teaches the OUTPUT FORMAT
                          │
          ┌───────────────┴────────────────┐
          │                                │
   LEARNED-SIGNAL BRANCH           VERIFIABLE-SIGNAL BRANCH
          │                                │
   [2] Reward model (02_rm.py)      [4] GRPO (04_grpo.py)
   learns "A beats B" from          model tries 8 answers per puzzle,
   human preference pairs           checker scores them, better-than-
          │                         average attempts are reinforced
   [3] DPO (03_dpo.py)                     │
   aligns to preferences,           reasoning model; pass@1 rises
   β sweep 0.5 / 0.1 / 0.01
          │                                │
          └──────── compared, never merged ┘
```

Every stage is measured by the same instrument, `postrain/eval.py`, on the same frozen
200-problem eval set.

---

## 3. Architecture: what each file does

The repo has five layers. Each one has a single job, and information flows in one
direction: **configs → scripts → library → (TRL / Hugging Face) → results**.

### 3.1 Library — `postrain/` (reusable code, imported by everything else)

| File | Job | Status |
|---|---|---|
| `postrain/__init__.py` | Package marker, version `0.1.0`. | done |
| `postrain/data.py` | **The single source of truth for the prompt format.** Defines `COUNTDOWN_PROMPT`, pins its SHA-256 (`TEMPLATE_SHA256`), and provides `assert_template()`, which every stage calls at startup. Also: the 3 hand-written few-shot examples (`FEWSHOT`), dataset loading (`Jiayi-Pan/Countdown-Tasks-3to4`), the **frozen eval split** (`eval_split()`: 200 problems chosen with `EVAL_SEED = 20260903`), `train_split()` (which removes the eval problems), and `to_prompt_dataset()` (builds the dataset GRPO expects). | done |
| `postrain/config.py` | Loads YAML configs with attribute access (`cfg.train.learning_rate`). `parse_args()` is the standard `--config` / `--override` entry point for every script. `assert_t4_safe()` refuses any config with `bf16=True`. | done |
| `postrain/rewards/registry.py` | The reward **registry**: the `@register("name")` decorator, the `REWARDS` dict, and `get(name)`. Trainers look rewards up by name and never import them directly. | done |
| `postrain/rewards/countdown.py` | The **Countdown checker**. `extract_answer()` finds the last `<answer>` block. `safe_eval()` evaluates arithmetic with `ast` and an allowlist (it never calls `eval()`). `score_one()` returns **0.0** (no answer tags), **0.1** (well-formed but wrong, or uses the wrong numbers) or **1.0** (correct and uses each number exactly once). `countdown_reward()` is the batch function in TRL's signature. | done |
| `postrain/rewards/__init__.py` | Imports `countdown` so its decorator registers it. Adding a new task means one new file here plus one config line. | done |
| `postrain/losses.py` | **Hand-written versions of the core math of each stage**, for understanding: `build_labels` (SFT masking), `sequence_logprobs` (summed log-probs), `bradley_terry_loss` (reward model), `dpo_loss` (DPO), `group_advantages` + `has_signal` (GRPO), and optional `grpo_loss`. The real runs use TRL's trainers; these exist so we know what TRL computes, and tests prove they match TRL. | **stubs: the current task** |
| `postrain/eval.py` | **The measuring instrument.** Greedy-decodes the frozen eval set and reports `format_adherence`, `pass_at_1`, `mean_reward` and `mean_length`, plus 5 sample completions. Writes JSON to `results/eval/`. Run with `python -m postrain.eval --model …`. | done |

### 3.2 Stage scripts — `scripts/` (one per stage, thin wrappers around TRL)

Each script: parse the config → `assert_template()` → `assert_t4_safe()` → build the
TRL config from YAML → train → save results. The trainer arguments are already
written; the dataset-loading parts are `TODO` and raise `NotImplementedError`.

| Script | Stage | Input | Output | Status |
|---|---|---|---|---|
| `scripts/00_bootstrap.py` | 0 · make SFT data | Countdown train split, `Qwen2.5-0.5B-Instruct` | `data/sft_verified.jsonl`, `results/bootstrap/yield.json` | TODO body |
| `scripts/01_sft.py` | 1 · SFT | the bootstrapped JSONL | LoRA adapter on the Hub, eval JSON | TODO body |
| `scripts/02_rm.py` | 2 · reward model | `trl-lib/ultrafeedback_binarized` | RM adapter, preference accuracy, length-bias plot | TODO body |
| `scripts/03_dpo.py` | 3 · DPO | same preference data + SFT adapter | DPO adapters for β ∈ {0.5, 0.1, 0.01}, β-sweep plot | TODO body |
| `scripts/04_grpo.py` | 4 · GRPO | Countdown prompts + SFT adapter + `countdown` reward | GRPO adapter, pass@1 and length curves, self-correction samples | TODO body |

### 3.3 Configs — `configs/` (every hyperparameter, committed)

No hyperparameter is a command-line flag. If it changes a number, it lives in YAML,
so any run can be reproduced from the repo alone.

| Config | Used by | Notes |
|---|---|---|
| `tiny.yaml` | any script | CPU smoke test: 2-layer random model, 5 steps, 16 rows. **Rule: every script must run on this before it touches a GPU.** |
| `sft.yaml` | `00_bootstrap.py`, `01_sft.py` | LoRA r=16, lr 2e-4, `completion_only_loss: true`, fp16. |
| `rm.yaml` | `02_rm.py` | Starts from `Qwen2.5-0.5B-Instruct`, lr 1e-4. |
| `dpo.yaml` | `03_dpo.py` | β = 0.1 by default; the sweep runs 0.5 / 0.1 / 0.01. |
| `grpo_smoke.yaml` | `04_grpo.py` | About 1 GPU-hour, 50 steps, 3-number puzzles. **Always run before `grpo.yaml`.** |
| `grpo.yaml` | `04_grpo.py` | The main run, about 16 GPU-hours: G=8, temperature 1.0, KL β=0.04, lr 2e-6, 500 steps. |

### 3.4 Tests — `tests/` (run on a laptop CPU, gate every GPU run)

| File | What it checks |
|---|---|
| `tests/test_rewards.py` | The Countdown checker: correct answers get 1.0; **shortcuts** (writing the target directly, dropping, reusing or inventing a number) get 0.1 only; `safe_eval` rejects code injection, `**`, overlong input and divide-by-zero; TRL's batch and chat formats work; the registry lookup works. **33 cases, all pass.** |
| `tests/test_losses.py` | The spec for every function in `losses.py`, with reference values computed by hand. `TestAgainstTRL` asserts our DPO and GRPO math equals TRL's. **Never edit an expected value to make a test pass.** |
| `conftest.py` | Puts the repo on `sys.path` so tests import `postrain` without installing it. |

### 3.5 Runtime and project files

| File | Job |
|---|---|
| `notebooks/kaggle_runner.ipynb` | A **throwaway shell** for Kaggle: check the GPU → clone the repo → install → `pytest` → log in to the Hub → run stages week by week → tar `results/` for download. No code is ever written in the notebook. |
| `requirements.txt` | Pinned stack: `trl==1.12.0`, `peft 0.18.x`, `transformers 4.57+`, `datasets`, `accelerate`, `torch`, `pyyaml`, `matplotlib`, `pytest`, `huggingface_hub`. |
| `pyproject.toml` | Package metadata and pytest settings (markers `gpu`, `trl`). |
| `results/` | **The deliverable.** Metrics JSON, plots and sample completions, one folder per stage, all committed. Empty so far. |
| `README.md` | The public write-up. The results tables are placeholders until runs land. |
| `CLAUDE.md` | Rules and conventions for working in this repo. |
| `PROJECT_LOG.md` | This file. |

---

## 4. Separation of responsibilities: why the code is split this way

| Principle | Where it lives | The bug it prevents |
|---|---|---|
| **One prompt format, defined once and pinned by hash** | `data.py` + `assert_template()` in every script | SFT trains on one format and GRPO generates with another. Nothing crashes; everything quietly scores near 0. |
| **Rewards are looked up by name, not imported** | `rewards/registry.py` | Adding a new task (GSM8K, code) would otherwise mean editing every trainer. |
| **Hyperparameters live in committed YAML** | `configs/` + `config.py` | A good result nobody can reproduce because it came from a forgotten command-line flag. |
| **T4 safety is enforced in code** | `assert_t4_safe()` | TRL defaults to bf16, which the T4 cannot do. Without the check, training silently misbehaves. |
| **Hand-written losses are kept separate from training** | `losses.py` (understanding) vs TRL trainers (real runs) | Learning code and production code getting mixed up; `TestAgainstTRL` proves they agree. |
| **One measuring instrument, one frozen eval set** | `eval.py` + `eval_split()` | Numbers from different stages that cannot be compared, or that leak training data. |
| **Never `eval()` model output** | `safe_eval()` in `countdown.py` | A model-generated string running code on your machine. |
| **Laptop for correctness, Kaggle for compute** | `tests/` + `tiny.yaml` locally; notebook on GPU | Burning scarce GPU-hours on shape errors and typos. |
| **Checkpoints go to the Hub, not to disk** | `push_to_hub` / `save_steps: 50` in configs | Kaggle killing a 12-hour session and taking the run with it. |

---

## 5. Status board

| Stage | What | GPU-h | Status | Key number |
|---|---|---|---|---|
| — | Hand-written losses (`losses.py`) | 0 | **in progress**: 2 of 6 done (`build_labels`, `has_signal`) | tests: 42 / 72 passing |
| 0 | Baseline eval (base + Instruct) | 0.5 | not started | pass@1: — |
| 0b | Bootstrap SFT data | 2 | not started | yield: — |
| 1 | SFT | 1.5 | not started | format adherence: — |
| 2 | Reward model | 1.5 | not started | preference accuracy: — |
| 3 | DPO β sweep | 4.5 | not started | win rate: — |
| 4 | GRPO smoke, then full run | 1 + 16 | not started | pass@1: — |

GPU-hours used so far: **0**.

---

## 6. Known gaps and discrepancies

Things noticed in the scaffold that will need fixing when we reach them:

- **`tiny.yaml` cannot run any stage script yet.** It has no `lora:` section (every
  script reads `cfg.lora`), and no script reads `model.tiny_init` to build the
  2-layer random model. Fix this before the first CPU smoke test.
- **`grpo.yaml` / `grpo_smoke.yaml` set `filter_zero_variance: true`, but `04_grpo.py`
  never passes it to the trainer.** Wire it up, or log the drop rate with `has_signal`.
- **The docs undercount the stubs.** `CLAUDE.md` lists 5 functions to implement;
  there are 6 (`sequence_logprobs` is missing from its table). `grpo_loss` is a 7th,
  optional, untested one.
- **The docs say "9 reward cases" and "pytest takes 2 seconds".** It is actually 33
  cases (parametrised), and the full suite takes about 45 s locally because importing
  torch on this machine is slow. The reward tests alone take 0.1 s.

---

## 7. Log

Newest entries at the bottom. Each entry: **what we did**, **why**, and **the outcome**.

### 2026-10-16 — Scaffold committed (`8347f0e`)

**What:** The initial repo: prompt template and frozen eval split (`data.py`),
config loader, reward registry and Countdown checker, eval harness, loss stubs with
full test specs, stage scripts with configured trainers and `TODO` bodies, all YAML
configs, and the Kaggle notebook.

**Why:** Build the measuring instruments and safety rails before any training: the
checker, the eval set and the tests. Every later number depends on them.

### 2026-10-16 — First `pytest` run: understanding the tests

**What:** Ran the suite: **39 failed, 33 passed** (about 45 s).

**Outcome:**
- All 33 passes are `test_rewards.py`. The Countdown checker works, including its
  defences against reward hacking and code injection.
- All 39 failures are in `test_losses.py`, and every one is a deliberate
  `NotImplementedError` from the stubs. Nothing is broken.
- `TestAgainstTRL` *ran* (and failed) rather than skipping, because **TRL 1.12.0 is
  already installed locally** (torch 2.14.0+cpu).

**Mapping of failing tests to work:**

| Test class | Function | Stage it belongs to |
|---|---|---|
| `TestBuildLabels` (5) | `build_labels` | SFT: only the answer counts toward the loss |
| `TestSequenceLogprobs` (6) | `sequence_logprobs` | DPO building block: the shift and `gather` |
| `TestBradleyTerry` (7) | `bradley_terry_loss` | Reward model |
| `TestDPO` (7) | `dpo_loss` | DPO |
| `TestGroupAdvantages` (12) | `group_advantages`, `has_signal` | GRPO |
| `TestAgainstTRL` (2) | DPO + GRPO | Proves our math equals TRL's |

### 2026-10-18 — Why we write the losses by hand first

**Decision:** Implement `losses.py` before any GPU work.

**Why:**
1. The real runs use TRL. Writing the math ourselves, and proving it matches TRL,
   is how we understand what the trainers are doing.
2. GPU time is scarce (about 28 h total). A bug caught by a CPU test costs seconds;
   the same bug on Kaggle costs hours.
3. These bugs fail *silently*: an unmasked prompt, a dropped reference model, or the
   wrong std all still produce a plausible-looking loss. The tests are designed to
   catch exactly those.

### 2026-10-18 → 10-20 — Learning roadmap

**What:** Listed what to learn, in the order it is needed.

- **PyTorch, needed now for the stubs:** tensor creation, shape and dtype; slicing
  and the shift (`logits[:, :-1]` vs `labels[:, 1:]`); `sum` / `mean` / `std`
  (population vs sample); broadcasting; boolean masks; `torch.gather` with
  `unsqueeze` / `squeeze`; `F.log_softmax`, `F.logsigmoid` (and why it is stable);
  autograd (`requires_grad`, `.backward()`, `.grad`, `no_grad`).
- **PyTorch, needed at training time:** `nn.Module`, `cross_entropy` with
  `ignore_index`, the training loop, gradient accumulation, devices / OOM, fp16 vs
  bf16, gradient checkpointing, Hugging Face (tokenizers, chat templates,
  `generate`, `datasets`), LoRA / PEFT, TRL trainers.
- **Beyond PyTorch:** how LLMs work (tokens, next-token prediction, sampling, base
  vs instruct); the post-training methods (SFT, RLHF, DPO, PPO, GRPO, verifiable
  rewards, reward hacking, KL); training on small hardware; experimental method
  (baselines, frozen eval, one change at a time, read the samples, report honestly);
  tooling (pytest, git, YAML, Kaggle, the Hugging Face Hub).
- **Reading list:** InstructGPT → DPO → DeepSeekMath (GRPO) → DeepSeek-R1 →
  TinyZero. Start with Karpathy's "Let's build GPT" and the TRL docs.

**Order for the stubs (easiest first):** `build_labels` → `has_signal` →
`group_advantages` → `bradley_terry_loss` → `dpo_loss` → `sequence_logprobs`.

### 2026-11-14 — Created this log

**What:** Read every file in the repo and wrote `PROJECT_LOG.md`: architecture,
separation of responsibilities, status board, known gaps, and this log.

**State of the repo:** unchanged since the scaffold. Still 39 failing / 33 passing.

**Next:** implement the six stubs in `postrain/losses.py` until all 72 tests pass,
then commit. After that comes stage 0, the baseline eval.

### 2026-12-13 — Stub 1 of 6: `build_labels` (SFT label masking)

**What:** Implemented `build_labels` in `postrain/losses.py`, written by Claude
after the user got stuck, then explained line by line:

```python
input_ids = prompt_ids + completion_ids                      # what the model reads
labels = [IGNORE_INDEX] * len(prompt_ids) + completion_ids   # what it is graded on
return input_ids, labels
```

**Why it matters:** `IGNORE_INDEX` is `-100`, which PyTorch's `cross_entropy` skips.
Putting `-100` on every prompt position means SFT learns only from the *answer*,
not from the puzzle text. Without this, the model learns to write Countdown
problems instead of solving them. TRL does the same thing when
`completion_only_loss: true` is set in `configs/sft.yaml`.

**Python used:** list joining (`a + b`), list repetition (`[x] * n`), `len()`.
An empty prompt works automatically, because `[-100] * 0` is `[]`.

**Outcome:** `TestBuildLabels`: 5 / 5 pass. Full suite: **38 passed, 34 failed**
(previously 33 / 39).

**Next:** `has_signal`, then `group_advantages` (GRPO).

### 2026-12-13 — Repo published to GitHub

**What:** Created `https://github.com/harshvsinghnorth/QwenTraining` (empty, made on
github.com), added it as the `origin` remote, and pushed `main` (3 commits). Set
`REPO` in `notebooks/kaggle_runner.ipynb` to this URL, replacing the `YOURNAME`
placeholder.

**Why:** Kaggle runs work by cloning the repo, so the code has to live on GitHub
before any GPU run. It is also the backup of the project.

**Workflow from now on:** work locally → `pytest` → commit → `git push` → Kaggle
clones the latest `main`.

### 2026-12-13 — Stub 2 of 6: `has_signal` (GRPO group filter)

**What:** Implemented `has_signal` in `postrain/losses.py`, walked through step by step:

```python
return rewards.std(unbiased=False).item() > tol
```

**The idea:** GRPO samples a *group* of answers to one puzzle and learns from how
they differ. If every answer got the same reward (all right = too easy, all wrong
= too hard), there is nothing to compare, every advantage is 0, and the group
teaches nothing. Standard deviation measures "how spread out are the rewards?",
so a std of 0 means "no signal, drop this group".

| rewards | std | has_signal |
|---|---|---|
| `[1, 0, 0, 1]` | 0.5 | True: keep |
| `[1, 1, 1, 1, 1, 1, 1, 1]` | 0.0 | False: drop |
| `[0, 0, 0, 0, 0, 0, 0, 0]` | 0.0 | False: drop |

**PyTorch used (first time):**
- `.std(unbiased=False)`: the *population* standard deviation (divide by N, not
  N−1). This matches what GRPO and TRL use.
- `.item()`: turns a one-number tensor into a plain Python float, so the `>`
  comparison gives a Python `bool`. The test requires a real `bool` because it
  gates a Python `if`.
- `tol` (1e-6) instead of `== 0`: floats are rarely *exactly* zero, so we compare
  against a tiny threshold.

**Outcome:** the 4 `has_signal` tests pass. Full suite: **42 passed, 30 failed**.

**Next:** `group_advantages`, which uses the same std, plus the mean.
