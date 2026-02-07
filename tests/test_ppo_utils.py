"""Tests for PPO utility functions."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.utils.ppo_utils import (
    calculate_advantages_and_returns,
    calculate_kl_penalty,
    calculate_ppo_rewards,
    create_mask,
    masked_mean,
    normalize_tensor,
)


def test_calculate_kl_penalty_absolute():
    """KL penalty with use_absolute_kl=True should return absolute values."""
    log_probs_a = torch.tensor([[0.5, -0.3, 0.1]])
    log_probs_b = torch.tensor([[0.2, 0.1, -0.2]])
    kl = calculate_kl_penalty(log_probs_a, log_probs_b, use_absolute_kl=True)
    expected = (log_probs_a - log_probs_b).abs()
    assert torch.allclose(kl, expected), f"Expected {expected}, got {kl}"


def test_calculate_kl_penalty_signed():
    """KL penalty with use_absolute_kl=False should return signed values."""
    log_probs_a = torch.tensor([[0.5, -0.3, 0.1]])
    log_probs_b = torch.tensor([[0.2, 0.1, -0.2]])
    kl = calculate_kl_penalty(log_probs_a, log_probs_b, use_absolute_kl=False)
    expected = log_probs_a - log_probs_b
    assert torch.allclose(kl, expected), f"Expected {expected}, got {kl}"


def test_create_mask():
    """Mask should cover only response tokens (not prompt or padding)."""
    values = torch.zeros(2, 10)
    prompt_lengths = torch.tensor([3, 5])
    response_lengths = torch.tensor([7, 9])

    mask = create_mask(values, prompt_lengths, response_lengths)

    # Sample 0: mask should be 1 at positions 2-5 (prompt_len-1 to response_len-1)
    assert mask[0, 2:6].sum() == 4
    assert mask[0, :2].sum() == 0
    assert mask[0, 6:].sum() == 0

    # Sample 1: mask should be 1 at positions 4-7
    assert mask[1, 4:8].sum() == 4
    assert mask[1, :4].sum() == 0
    assert mask[1, 8:].sum() == 0


def test_calculate_ppo_rewards_places_reward_at_end():
    """Scalar rewards should be placed at the last response token position."""
    values = torch.zeros(2, 8)
    rewards = torch.tensor([1.0, 2.0])
    response_lengths = torch.tensor([5, 7])

    reward_seq = calculate_ppo_rewards(values, rewards, response_lengths)

    # Sample 0: reward at position 3 (response_length - 2)
    assert reward_seq[0, 3].item() == 1.0
    assert reward_seq[0, :3].sum().item() == 0.0

    # Sample 1: reward at position 5
    assert reward_seq[1, 5].item() == 2.0


def test_calculate_ppo_rewards_with_kl():
    """KL penalty should be subtracted from the reward sequence."""
    values = torch.zeros(1, 5)
    rewards = torch.tensor([1.0])
    response_lengths = torch.tensor([4])
    kl = torch.ones(1, 5) * 0.1
    penalty = 0.5

    reward_seq = calculate_ppo_rewards(values, rewards, response_lengths, kl, penalty)

    # KL penalty of 0.5 * 0.1 = 0.05 subtracted from each position
    assert abs(reward_seq[0, 0].item() - (-0.05)) < 1e-6
    # Reward position: 1.0 - 0.05 = 0.95
    assert abs(reward_seq[0, 2].item() - 0.95) < 1e-6


def test_calculate_advantages_and_returns():
    """GAE should produce valid advantages and returns."""
    batch_size, seq_len = 2, 5
    values = torch.rand(batch_size, seq_len)
    rewards = torch.rand(batch_size, seq_len)

    advantages, returns = calculate_advantages_and_returns(
        values, rewards, discount_factor=1.0, gae_lambda=0.95
    )

    assert advantages.shape == (batch_size, seq_len)
    assert returns.shape == (batch_size, seq_len)

    # Returns should equal advantages + values
    assert torch.allclose(returns, advantages + values, atol=1e-5)


def test_calculate_advantages_with_mask():
    """Masked positions should have zero advantage."""
    values = torch.ones(1, 5)
    rewards = torch.ones(1, 5)
    mask = torch.tensor([[0.0, 0.0, 1.0, 1.0, 0.0]])

    advantages, returns = calculate_advantages_and_returns(
        values, rewards, discount_factor=1.0, gae_lambda=0.95, mask=mask
    )

    # Masked-out positions should be zeroed
    assert advantages[0, 0].item() == 0.0
    assert advantages[0, 4].item() == 0.0


def test_normalize_tensor():
    """Normalized tensor should have approximately zero mean and unit variance."""
    tensor = torch.randn(3, 10)
    mask = torch.ones(3, 10)

    normalized = normalize_tensor(tensor, mask)
    masked_vals = normalized[mask.bool()]

    assert abs(masked_vals.mean().item()) < 0.1
    assert abs(masked_vals.std().item() - 1.0) < 0.2


def test_masked_mean():
    """Masked mean should only average over valid positions."""
    tensor = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    mask = torch.tensor([[1.0, 1.0, 0.0, 0.0]])

    result = masked_mean(tensor, mask)
    assert abs(result.item() - 1.5) < 1e-6


if __name__ == "__main__":
    test_calculate_kl_penalty_absolute()
    test_calculate_kl_penalty_signed()
    test_create_mask()
    test_calculate_ppo_rewards_places_reward_at_end()
    test_calculate_ppo_rewards_with_kl()
    test_calculate_advantages_and_returns()
    test_calculate_advantages_with_mask()
    test_normalize_tensor()
    test_masked_mean()
    print("All tests passed!")
