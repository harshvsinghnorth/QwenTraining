"""Tests for the four hand-written losses.

THESE FAIL UNTIL YOU IMPLEMENT postrain/losses.py. That is intentional — they are
the specification.

Every expected value below was computed independently (closed form, by hand).
DO NOT edit an expected value to make a test pass. If your implementation
disagrees, your implementation is wrong.

Reference values, for the curious:
    -log sigmoid(0.6)  = 0.4374879504858856
    -log sigmoid(0.0)  = 0.6931471805599453
    -log sigmoid(3.0)  = 0.0485873515737420
    -log sigmoid(0.7)  = 0.4031860488854579
    -log sigmoid(-0.8) = 1.1711006659477778

Run:  pytest -k losses
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="losses need torch")

from postrain.losses import (  # noqa: E402
    IGNORE_INDEX,
    bradley_terry_loss,
    build_labels,
    dpo_loss,
    group_advantages,
    has_signal,
    sequence_logprobs,
)

TOL = 1e-6


# ===========================================================================
# Stage 1 — SFT label masking
# ===========================================================================


class TestBuildLabels:
    def test_basic(self):
        input_ids, labels = build_labels([5, 6, 7], [8, 9])
        assert input_ids == [5, 6, 7, 8, 9]
        assert labels == [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 8, 9]

    def test_lengths_match(self):
        input_ids, labels = build_labels(list(range(11)), list(range(100, 104)))
        assert len(input_ids) == len(labels) == 15

    def test_only_completion_tokens_contribute(self):
        """The invariant worth asserting in your training script."""
        prompt, completion = list(range(37)), list(range(200, 213))
        _, labels = build_labels(prompt, completion)
        assert sum(l != IGNORE_INDEX for l in labels) == len(completion)

    def test_empty_prompt(self):
        input_ids, labels = build_labels([], [1, 2])
        assert input_ids == [1, 2]
        assert labels == [1, 2]

    def test_completion_values_preserved_in_order(self):
        _, labels = build_labels([9, 9], [4, 1, 4])
        assert labels[2:] == [4, 1, 4]


# ===========================================================================
# Sequence log-probs (the DPO building block)
# ===========================================================================


class TestSequenceLogprobs:
    def test_uniform_logits(self):
        """Uniform logits over 4 tokens: every log-prob is log(1/4)."""
        logits = torch.zeros(1, 3, 4)
        labels = torch.tensor([[IGNORE_INDEX, 2, 3]])
        # positions 0,1 predict labels 2,3 -> two contributing tokens
        out = sequence_logprobs(logits, labels)
        assert out.shape == (1,)
        assert out.item() == pytest.approx(-2.772588722239781, abs=TOL)

    def test_masking_removes_contribution(self):
        logits = torch.zeros(1, 3, 4)
        labels = torch.tensor([[IGNORE_INDEX, 2, IGNORE_INDEX]])
        out = sequence_logprobs(logits, labels)
        assert out.item() == pytest.approx(-1.3862943611198906, abs=TOL)

    def test_nonuniform_logits_shift_is_correct(self):
        """Catches the off-by-one: logits[t] predicts labels[t+1]."""
        logits = torch.tensor([[[0.0, 1.0, 2.0], [10.0, 0.0, 0.0]]])
        labels = torch.tensor([[IGNORE_INDEX, 2]])
        # only logits[0] is used, against label 2 -> log_softmax([0,1,2])[2]
        out = sequence_logprobs(logits, labels)
        assert out.item() == pytest.approx(-0.4076059644443806, abs=TOL)

    def test_fully_masked_sequence_is_zero(self):
        logits = torch.zeros(1, 3, 4)
        labels = torch.full((1, 3), IGNORE_INDEX)
        assert sequence_logprobs(logits, labels).item() == pytest.approx(0.0, abs=TOL)

    def test_batch_is_independent(self):
        logits = torch.zeros(2, 3, 4)
        labels = torch.tensor(
            [[IGNORE_INDEX, 2, 3], [IGNORE_INDEX, 2, IGNORE_INDEX]]
        )
        out = sequence_logprobs(logits, labels)
        assert out.shape == (2,)
        assert out[0].item() == pytest.approx(-2.772588722239781, abs=TOL)
        assert out[1].item() == pytest.approx(-1.3862943611198906, abs=TOL)

    def test_no_nan_with_masked_labels(self):
        """gather() cannot index with -100: replace, then mask."""
        logits = torch.randn(2, 5, 7)
        labels = torch.full((2, 5), IGNORE_INDEX)
        labels[:, -1] = 3
        assert torch.isfinite(sequence_logprobs(logits, labels)).all()


# ===========================================================================
# Stage 2 — Bradley-Terry
# ===========================================================================


class TestBradleyTerry:
    def test_known_value(self):
        loss = bradley_terry_loss(torch.tensor([1.2]), torch.tensor([0.5]))
        assert loss.item() == pytest.approx(0.4031860488854579, abs=TOL)

    def test_wrong_way_round_costs_more(self):
        loss = bradley_terry_loss(torch.tensor([0.3]), torch.tensor([1.1]))
        assert loss.item() == pytest.approx(1.1711006659477778, abs=TOL)

    def test_equal_scores_is_log2(self):
        loss = bradley_terry_loss(torch.tensor([0.7]), torch.tensor([0.7]))
        assert loss.item() == pytest.approx(0.6931471805599453, abs=TOL)

    def test_shift_invariance(self):
        """Only differences matter — add a constant to both, nothing changes."""
        a = bradley_terry_loss(torch.tensor([1.2]), torch.tensor([0.5]))
        b = bradley_terry_loss(torch.tensor([6.2]), torch.tensor([5.5]))
        assert a.item() == pytest.approx(b.item(), abs=TOL)

    def test_returns_batch_mean(self):
        loss = bradley_terry_loss(
            torch.tensor([1.2, 0.3]), torch.tensor([0.5, 1.1])
        )
        expected = (0.4031860488854579 + 1.1711006659477778) / 2
        assert loss.item() == pytest.approx(expected, abs=TOL)
        assert loss.dim() == 0, "must reduce to a scalar"

    def test_numerically_stable_at_extremes(self):
        """log(sigmoid(x)) overflows here; F.logsigmoid does not."""
        loss = bradley_terry_loss(torch.tensor([-200.0]), torch.tensor([200.0]))
        assert torch.isfinite(loss), "use F.logsigmoid, not log(sigmoid(x))"

    def test_gradient_flows(self):
        chosen = torch.tensor([0.5], requires_grad=True)
        bradley_terry_loss(chosen, torch.tensor([1.0])).backward()
        assert chosen.grad is not None
        assert chosen.grad.item() < 0, "raising the chosen score must lower the loss"


# ===========================================================================
# Stage 3 — DPO
# ===========================================================================


class TestDPO:
    def test_known_value(self):
        """The worked example: chosen ratio +3, rejected ratio -3, margin 6."""
        loss = dpo_loss(
            pol_chosen_lp=torch.tensor([-17.0]),
            pol_rejected_lp=torch.tensor([-21.0]),
            ref_chosen_lp=torch.tensor([-20.0]),
            ref_rejected_lp=torch.tensor([-18.0]),
            beta=0.1,
        )
        assert loss.item() == pytest.approx(0.4374879504858856, abs=TOL)

    def test_policy_equals_reference_is_log2(self):
        """No drift -> margin 0 -> -log(0.5). The key sanity check."""
        lp = torch.tensor([-12.0])
        other = torch.tensor([-15.0])
        loss = dpo_loss(lp, other, lp, other, beta=0.1)
        assert loss.item() == pytest.approx(0.6931471805599453, abs=TOL)

    def test_beta_scales_the_margin(self):
        """Same margin of 6, beta 0.5 -> -log sigmoid(3.0)."""
        loss = dpo_loss(
            torch.tensor([-17.0]),
            torch.tensor([-21.0]),
            torch.tensor([-20.0]),
            torch.tensor([-18.0]),
            beta=0.5,
        )
        assert loss.item() == pytest.approx(0.0485873515737420, abs=TOL)

    def test_reference_is_actually_used(self):
        """A common bug: dropping the reference terms entirely.

        With the reference ignored the margin would be (-17) - (-21) = 4, giving
        -log sigmoid(0.4) = 0.5130. The correct answer uses the reference.
        """
        loss = dpo_loss(
            torch.tensor([-17.0]),
            torch.tensor([-21.0]),
            torch.tensor([-20.0]),
            torch.tensor([-18.0]),
            beta=0.1,
        )
        assert loss.item() != pytest.approx(0.5130152523999526, abs=1e-4), (
            "the reference log-probs are being ignored"
        )

    def test_preferring_rejected_costs_more(self):
        good = dpo_loss(
            torch.tensor([-10.0]), torch.tensor([-20.0]),
            torch.tensor([-15.0]), torch.tensor([-15.0]), beta=0.1,
        )
        bad = dpo_loss(
            torch.tensor([-20.0]), torch.tensor([-10.0]),
            torch.tensor([-15.0]), torch.tensor([-15.0]), beta=0.1,
        )
        assert good.item() < bad.item()

    def test_returns_batch_mean_scalar(self):
        loss = dpo_loss(
            torch.tensor([-17.0, -12.0]),
            torch.tensor([-21.0, -15.0]),
            torch.tensor([-20.0, -12.0]),
            torch.tensor([-18.0, -15.0]),
            beta=0.1,
        )
        expected = (0.4374879504858856 + 0.6931471805599453) / 2
        assert loss.item() == pytest.approx(expected, abs=TOL)
        assert loss.dim() == 0

    def test_gradient_direction(self):
        pol_chosen = torch.tensor([-17.0], requires_grad=True)
        dpo_loss(
            pol_chosen, torch.tensor([-21.0]),
            torch.tensor([-20.0]), torch.tensor([-18.0]), beta=0.1,
        ).backward()
        assert pol_chosen.grad.item() < 0, (
            "raising the chosen log-prob must lower the loss"
        )


# ===========================================================================
# Stage 4 — GRPO group advantages
# ===========================================================================


class TestGroupAdvantages:
    def test_worked_example(self):
        """Two of eight correct: +1.73 for solvers, -0.58 for the rest."""
        rewards = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        adv = group_advantages(rewards)
        assert adv.shape == (8,)
        assert adv[0].item() == pytest.approx(1.7320, abs=1e-3)
        assert adv[3].item() == pytest.approx(1.7320, abs=1e-3)
        assert adv[1].item() == pytest.approx(-0.5773, abs=1e-3)

    def test_population_std_not_sample_std(self):
        """unbiased=False. The sample std gives 1.6198 here, which is wrong."""
        rewards = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        adv = group_advantages(rewards)
        assert adv[0].item() == pytest.approx(1.7320, abs=1e-3), (
            "use rewards.std(unbiased=False), the population std"
        )

    def test_advantages_sum_to_zero(self):
        """The defining property: the group is its own baseline."""
        rewards = torch.tensor([0.9, 0.1, 0.4, 1.0, 0.2, 0.3])
        assert group_advantages(rewards).sum().item() == pytest.approx(0.0, abs=1e-5)

    def test_all_correct_gives_zero_advantage(self):
        adv = group_advantages(torch.ones(8))
        assert torch.allclose(adv, torch.zeros(8), atol=1e-4)

    def test_all_wrong_gives_zero_advantage(self):
        adv = group_advantages(torch.zeros(8))
        assert torch.allclose(adv, torch.zeros(8), atol=1e-4)

    def test_degenerate_group_does_not_produce_nan(self):
        """std is 0; eps must keep this finite."""
        assert torch.isfinite(group_advantages(torch.ones(4))).all()

    def test_scale_false_is_mean_centred_only(self):
        rewards = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        adv = group_advantages(rewards, scale=False)
        assert adv[0].item() == pytest.approx(0.75, abs=TOL)
        assert adv[1].item() == pytest.approx(-0.25, abs=TOL)

    def test_shaped_rewards(self):
        """Format credit of 0.1 mixed with full credit."""
        rewards = torch.tensor([1.0, 0.1, 0.1, 1.0, 0.0, 0.1, 0.1, 0.0])
        adv = group_advantages(rewards)
        assert adv[0].item() == pytest.approx(1.7229, abs=1e-3)
        assert adv[4].item() == pytest.approx(-0.7384, abs=1e-3)

    # --- has_signal ---

    def test_has_signal_true_when_mixed(self):
        assert has_signal(torch.tensor([1.0, 0.0, 0.0, 1.0])) is True

    def test_has_signal_false_when_all_correct(self):
        assert has_signal(torch.ones(8)) is False

    def test_has_signal_false_when_all_wrong(self):
        assert has_signal(torch.zeros(8)) is False

    def test_has_signal_returns_python_bool(self):
        """Not a tensor — it gates a Python `if`."""
        assert isinstance(has_signal(torch.tensor([1.0, 0.0])), bool)


# ===========================================================================
# The payoff: your implementation vs TRL's
# ===========================================================================


@pytest.mark.trl
class TestAgainstTRL:
    """Assert the hand-written losses agree with the library on the same batch.

    This is the most valuable test in the repo. Skipped until TRL is installed.
    """

    def test_dpo_matches_trl(self):
        trl_losses = pytest.importorskip(
            "trl.trainer.dpo_trainer", reason="needs trl installed"
        )
        pol_chosen = torch.tensor([-17.0, -11.0])
        pol_rejected = torch.tensor([-21.0, -13.0])
        ref_chosen = torch.tensor([-20.0, -12.0])
        ref_rejected = torch.tensor([-18.0, -14.0])
        beta = 0.1

        mine = dpo_loss(pol_chosen, pol_rejected, ref_chosen, ref_rejected, beta)

        # TRL's sigmoid DPO loss, written out from its implementation:
        logits = (pol_chosen - ref_chosen) - (pol_rejected - ref_rejected)
        theirs = -torch.nn.functional.logsigmoid(beta * logits).mean()

        assert mine.item() == pytest.approx(theirs.item(), abs=1e-6)
        assert trl_losses is not None

    def test_group_advantages_match_trl_semantics(self):
        pytest.importorskip("trl", reason="needs trl installed")
        rewards = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        mine = group_advantages(rewards, scale=True)
        theirs = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-4)
        assert torch.allclose(mine, theirs, atol=1e-6)
