"""The four losses, implemented by hand.

THESE ARE STUBS. Implementing them is the learning content of this project.

Every function below has a test in tests/test_losses.py with reference values
computed independently. Implement from the docstrings until `pytest` is green.

    DO NOT change the expected values in the tests to make them pass.
    If your implementation disagrees with a reference value, your implementation
    is wrong.

Once green, `tests/test_losses.py::TestAgainstTRL` asserts your versions agree
with TRL's on the same batch. That assertion is the most valuable thing in this
repo: it is the difference between "I used a library" and "I know what the
library does".

After that, the stage scripts use TRL's trainers for the real runs. You will not
call these functions during training — you will have understood what the trainers
are doing, which is the point.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

IGNORE_INDEX = -100


# ---------------------------------------------------------------------------
# Stage 1 — SFT
# ---------------------------------------------------------------------------


def build_labels(
    prompt_ids: list[int], completion_ids: list[int]
) -> tuple[list[int], list[int]]:
    """Build (input_ids, labels) for completion-only supervised fine-tuning.

    The model sees prompt + completion, but the loss must be computed ONLY over
    the completion. Positions to ignore are marked with IGNORE_INDEX (-100),
    which torch's cross_entropy skips.

    Without this masking the model spends capacity learning to generate Countdown
    *problems* instead of solutions, and if your examples share a system prompt it
    memorises that instead of the task.

    Args:
        prompt_ids: token ids of the prompt
        completion_ids: token ids of the completion

    Returns:
        (input_ids, labels), both the same length:
            input_ids = prompt_ids + completion_ids
            labels    = [-100] * len(prompt_ids) + completion_ids

    Example:
        >>> build_labels([5, 6, 7], [8, 9])
        ([5, 6, 7, 8, 9], [-100, -100, -100, 8, 9])

    Invariant worth asserting in your training script:
        sum(l != IGNORE_INDEX for l in labels) == len(completion_ids)
    """
    input_ids = prompt_ids + completion_ids
    labels = [IGNORE_INDEX] * len(prompt_ids) + completion_ids
    return input_ids, labels


def sequence_logprobs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Summed log-probability of each sequence's non-masked tokens.

    This is the quantity DPO compares between policy and reference. Getting the
    off-by-one right is most of the work: position t's logits predict token t+1,
    so logits and labels must be shifted relative to each other.

    Args:
        logits: (batch, seq, vocab) raw model outputs
        labels: (batch, seq) token ids, with IGNORE_INDEX where loss is masked

    Returns:
        (batch,) summed log-probs. Masked positions contribute nothing.

    Method:
        1. shift: use logits[:, :-1] against labels[:, 1:]
        2. log_softmax over the vocab dimension
        3. gather the log-prob of each actual label token
        4. zero out positions where the label is IGNORE_INDEX
        5. sum over the sequence dimension

    Watch out:
        gather() cannot handle -100 as an index. Replace masked labels with 0
        before gathering, then zero their contribution with the mask afterwards.
    """
    raise NotImplementedError(
        "implement me — see tests/test_losses.py::TestSequenceLogprobs"
    )


# ---------------------------------------------------------------------------
# Stage 2 — reward model
# ---------------------------------------------------------------------------


def bradley_terry_loss(
    r_chosen: torch.Tensor, r_rejected: torch.Tensor
) -> torch.Tensor:
    """Pairwise preference loss for a reward model.

    Humans are unreliable absolute scorers but decent comparators, so the data is
    pairs, not scores. The Bradley-Terry model (the same idea behind chess Elo)
    assumes each response has a hidden strength and that

        P(chosen preferred over rejected) = sigmoid(r_chosen - r_rejected)

    Maximum likelihood on that assumption gives

        L = -log sigmoid(r_chosen - r_rejected)

    averaged over the batch.

    Args:
        r_chosen: (batch,) scalar scores for the preferred responses
        r_rejected: (batch,) scalar scores for the rejected responses

    Returns:
        scalar loss

    Note:
        Only differences matter. Adding a constant to every score leaves this loss
        unchanged, which is why reward values from two separately trained reward
        models can never be compared.

    Hint:
        F.logsigmoid is numerically stable; log(sigmoid(x)) is not.
    """
    raise NotImplementedError(
        "implement me — see tests/test_losses.py::TestBradleyTerry"
    )


# ---------------------------------------------------------------------------
# Stage 3 — DPO
# ---------------------------------------------------------------------------


def dpo_loss(
    pol_chosen_lp: torch.Tensor,
    pol_rejected_lp: torch.Tensor,
    ref_chosen_lp: torch.Tensor,
    ref_rejected_lp: torch.Tensor,
    beta: float = 0.1,
) -> torch.Tensor:
    """Direct Preference Optimization loss.

    The RLHF objective (maximise reward, stay near a reference) has a closed-form
    optimum, which can be rearranged to say that a policy implicitly defines a
    reward:

        r(x, y) = beta * log( pi(y|x) / pi_ref(y|x) ) + const

    Substituting that into the Bradley-Terry loss makes the reward model cancel
    out entirely, leaving a loss computed directly on preference pairs:

        L = -log sigmoid( beta * [ (pol_chosen_lp  - ref_chosen_lp)
                                 - (pol_rejected_lp - ref_rejected_lp) ] )

    Each bracketed term is "how much more likely does my model make this response
    than the frozen reference did". You want that high for chosen, low for
    rejected, so the margin between them is pushed positive.

    Args:
        pol_chosen_lp:   (batch,) summed log-probs, policy, chosen response
        pol_rejected_lp: (batch,) summed log-probs, policy, rejected response
        ref_chosen_lp:   (batch,) summed log-probs, reference, chosen
        ref_rejected_lp: (batch,) summed log-probs, reference, rejected
        beta: KL leash. Smaller = freer drift from the reference. 0.1 is standard;
              0.01 is expected to collapse into degenerate text, which this project
              demonstrates on purpose.

    Returns:
        scalar loss, averaged over the batch

    Sanity check:
        If policy == reference, every bracket is 0, the margin is 0, and the loss
        is -log(0.5) = 0.6931.

    Memory note:
        With LoRA you never load a second model to get the reference — you switch
        the adapters off:

            with torch.no_grad(), model.disable_adapter():
                ref_chosen_lp = sequence_logprobs(...)

        That trick is what keeps this stage inside 16 GB.
    """
    raise NotImplementedError("implement me — see tests/test_losses.py::TestDPO")


# ---------------------------------------------------------------------------
# Stage 4 — GRPO
# ---------------------------------------------------------------------------


def group_advantages(
    rewards: torch.Tensor, scale: bool = True, eps: float = 1e-4
) -> torch.Tensor:
    """Group-relative advantages — the entire idea of GRPO.

    A reward of 0.6 is meaningless in isolation: excellent if this prompt usually
    yields 0.2, terrible if it usually yields 0.9. You must reinforce
    "better than expected", not "positive".

    PPO estimates the expectation with a learned value network — a whole second
    model to hold and train. GRPO measures it instead: sample G completions for
    the SAME prompt and use the group's own mean as the baseline.

        advantage_i = (r_i - mean(r)) / std(r)

    No value network. One fewer model in VRAM is exactly why this fits on a T4
    and PPO does not.

    Args:
        rewards: (G,) rewards for G completions of a single prompt
        scale: divide by the group std (GRPOConfig.scale_rewards)
        eps: added to the std for numerical safety

    Returns:
        (G,) advantages. Every token in completion i inherits advantage[i].

    Worked example (two of eight correct):
        rewards = [1, 0, 0, 1, 0, 0, 0, 0]  ->  mean 0.25, std 0.433
        the two solvers get +1.73, the six failures get -0.58

        Note the asymmetry: winners are pushed up hard, losers nudged down gently.
        That is correct — failure is the default here and should not be punished
        as heavily as success is rewarded.

    Important:
        Use the POPULATION std (torch's unbiased=False), not the sample std.
        The sample std gives different numbers and will fail the tests.
    """
    raise NotImplementedError(
        "implement me — see tests/test_losses.py::TestGroupAdvantages"
    )


def has_signal(rewards: torch.Tensor, tol: float = 1e-6) -> bool:
    """Whether a group carries any learning signal.

    If all G completions get the same reward, the std is 0 and every advantage is
    0: the group teaches nothing. All-correct (too easy) and all-wrong (too hard)
    both produce silence.

    Filter these out — they consume generation time and contribute no gradient.
    Log what fraction you are dropping: above ~80% means the problems are
    mismatched to the model's ability, and you should restrict to 3-number
    Countdown problems.

    Args:
        rewards: (G,) rewards for one prompt's group
        tol: std below this counts as zero

    Returns:
        True if the group should be kept.
    """
    raise NotImplementedError(
        "implement me — see tests/test_losses.py::TestGroupAdvantages"
    )


def grpo_loss(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    epsilon: float = 0.2,
) -> torch.Tensor:
    """Clipped policy-gradient loss, PPO-style. OPTIONAL — attempt after the rest.

    Generation is slow, so several gradient steps are taken per batch of samples.
    After the first step the policy no longer matches the one that generated them,
    so an importance ratio corrects for it and clipping stops any single update
    from lurching too far:

        ratio = exp(logprobs - old_logprobs)
        L = -mean( min( ratio * adv, clip(ratio, 1-eps, 1+eps) * adv ) )

    Args:
        logprobs: (batch, seq) per-token log-probs under the current policy
        old_logprobs: (batch, seq) same, under the generating policy
        advantages: (batch,) or (batch, seq) group advantages
        epsilon: trust region half-width

    Returns:
        scalar loss

    The KL penalty to the reference is added separately by the trainer. TRL 1.12
        defaults GRPOConfig.beta to 0.0, i.e. no KL term at all — set it explicitly
        and say which you used in the writeup.
    """
    raise NotImplementedError("optional — no test; implement if you want the full loop")
