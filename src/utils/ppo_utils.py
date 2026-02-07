"""
PPO utility functions for advantage estimation, KL penalties, and reward processing.

Implements the core mathematical components of PPO-based RLHF:
- Generalized Advantage Estimation (GAE)
- KL divergence penalty between current and reference policies
- Reward sequence construction with KL penalty
- Response masking for variable-length sequences

Reference: NeMo Aligner's ppo_utils.py (nemo_aligner/utils/ppo_utils.py)
"""

import logging
from typing import Optional, Tuple

import torch

logger = logging.getLogger(__name__)


def calculate_advantages_and_returns(
    values: torch.Tensor,
    rewards: torch.Tensor,
    discount_factor: float = 1.0,
    gae_lambda: float = 0.95,
    mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute advantages and returns using Generalized Advantage Estimation (GAE).

    GAE computes a weighted average of n-step advantage estimates, controlled
    by the lambda parameter. When lambda=0, this reduces to TD(0) advantage;
    when lambda=1, it becomes Monte Carlo advantage estimation.

    The recursion is:
        delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)
        A_t = delta_t + gamma * lambda * A_{t+1}

    Args:
        values: Critic value estimates, shape (B, T).
        rewards: Reward signal (may include KL penalty), shape (B, T).
        discount_factor: Discount factor gamma, typically 1.0 for language tasks.
        gae_lambda: GAE lambda for smoothing, typically 0.95.
        mask: Binary mask for valid positions, shape (B, T). If None, all
            positions are considered valid.

    Returns:
        Tuple of:
            - advantages: GAE-computed advantages, shape (B, T)
            - returns: Target values (advantages + values), shape (B, T)
    """
    batch_size, seq_len = values.shape
    advantages = torch.zeros_like(rewards)
    last_gae_lam = torch.zeros(batch_size, device=values.device)

    for t in reversed(range(seq_len)):
        if t == seq_len - 1:
            next_values = torch.zeros(batch_size, device=values.device)
        else:
            next_values = values[:, t + 1]

        # Temporal difference error
        delta = rewards[:, t] + discount_factor * next_values - values[:, t]

        # GAE recursive formula
        last_gae_lam = delta + discount_factor * gae_lambda * last_gae_lam

        # Zero out advantages at masked (padding) positions
        if mask is not None:
            last_gae_lam = last_gae_lam * mask[:, t]

        advantages[:, t] = last_gae_lam

    returns = advantages + values
    return advantages, returns


def calculate_kl_penalty(
    log_probs_current: torch.Tensor,
    log_probs_reference: torch.Tensor,
    use_absolute_kl: bool = True,
) -> torch.Tensor:
    """Compute per-token KL divergence between current and reference policies.

    In PPO RLHF, KL divergence is used to penalize the actor for
    deviating too far from the initial (SFT) policy. This prevents
    mode collapse and reward hacking.

    The approximation used is:
        KL(current || reference) ≈ log_probs_current - log_probs_reference

    Args:
        log_probs_current: Log probabilities from current policy, shape (B, T).
        log_probs_reference: Log probabilities from reference policy, shape (B, T).
        use_absolute_kl: If True, take the absolute value of KL divergence.
            This penalizes both directions of divergence equally.

    Returns:
        Per-token KL penalty, shape (B, T).
    """
    kl = log_probs_current - log_probs_reference
    if use_absolute_kl:
        kl = kl.abs()
    return kl


def calculate_ppo_rewards(
    values: torch.Tensor,
    rewards: torch.Tensor,
    response_lengths: torch.Tensor,
    init_policy_kl: Optional[torch.Tensor] = None,
    kl_penalty_factor: float = 0.0,
) -> torch.Tensor:
    """Construct the reward sequence for GAE computation.

    Places the scalar reward (from the reward model) at the final token
    position of each response, then subtracts per-token KL penalty.

    The resulting reward sequence is:
        r_t = -kl_penalty_factor * KL_t  (for non-terminal tokens)
        r_T = R_scalar - kl_penalty_factor * KL_T  (at terminal token)

    Args:
        values: Critic value estimates, shape (B, T). Used only for shape.
        rewards: Scalar rewards from reward model, shape (B,).
        response_lengths: Length of each response, shape (B,).
        init_policy_kl: Per-token KL penalty, shape (B, T). If None, no KL
            penalty is applied.
        kl_penalty_factor: Weight for the KL penalty term.

    Returns:
        Reward sequence for GAE, shape (B, T).
    """
    batch_size, seq_len = values.shape
    reward_sequence = torch.zeros_like(values)

    # Place scalar reward at the last token of each response
    for i in range(batch_size):
        end_idx = min(response_lengths[i].item() - 2, seq_len - 1)
        end_idx = max(end_idx, 0)
        reward_sequence[i, end_idx] = rewards[i]

    # Subtract KL penalty from every token
    if init_policy_kl is not None and kl_penalty_factor > 0:
        reward_sequence = reward_sequence - kl_penalty_factor * init_policy_kl

    return reward_sequence


def create_mask(
    values: torch.Tensor,
    prompt_lengths: torch.Tensor,
    response_lengths: torch.Tensor,
) -> torch.Tensor:
    """Create a binary mask selecting only response tokens (excluding prompt and padding).

    In PPO, loss and advantage computation should only consider tokens
    generated by the actor (the response), not the original prompt
    tokens or any padding.

    Args:
        values: Tensor used for shape reference, shape (B, T).
        prompt_lengths: Length of each prompt, shape (B,).
        response_lengths: Total length (prompt + response), shape (B,).

    Returns:
        Binary mask, shape (B, T), where 1 indicates a response token.
    """
    batch_size, seq_len = values.shape
    mask = torch.zeros_like(values)

    for i in range(batch_size):
        start = max(prompt_lengths[i].item() - 1, 0)
        end = min(response_lengths[i].item() - 1, seq_len)
        if start < end:
            mask[i, start:end] = 1.0

    return mask


def normalize_tensor(
    tensor: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Normalize a tensor to zero mean and unit variance over masked positions.

    Used to normalize advantages before the PPO policy update. Normalization
    reduces variance in the gradient estimates and stabilizes training.

    Args:
        tensor: Input tensor to normalize, shape (B, T).
        mask: Binary mask for valid positions, shape (B, T). If None,
            normalizes over all positions.
        eps: Small constant for numerical stability.

    Returns:
        Normalized tensor, shape (B, T).
    """
    if mask is not None:
        masked_tensor = tensor * mask
        count = mask.sum().clamp(min=1)
        mean = masked_tensor.sum() / count
        var = ((masked_tensor - mean * mask) ** 2 * mask).sum() / count
    else:
        mean = tensor.mean()
        var = tensor.var()

    return (tensor - mean) / (var.sqrt() + eps)


def masked_mean(
    tensor: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Compute the mean of a tensor over masked (valid) positions.

    Args:
        tensor: Input tensor, shape (B, T).
        mask: Binary mask, shape (B, T).

    Returns:
        Scalar mean over valid positions.
    """
    return (tensor * mask).sum() / mask.sum().clamp(min=1)
