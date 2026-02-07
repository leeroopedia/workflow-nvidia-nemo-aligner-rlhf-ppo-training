"""
Collate functions for RLHF PPO training dataloaders.

Handles batching and padding of prompt samples for both the rollout
(generation) phase and the training phase.

Reference: NeMo Aligner's collate_with_pad_to_max_batch and
build_dataloader functions (nemo_aligner/data/nlp/builders.py).
"""

import logging
from typing import Dict, List

import torch

logger = logging.getLogger(__name__)


def rlhf_collate_fn(
    batch: List[Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    """Collate a batch of prompt samples for RLHF PPO rollouts.

    Pads all prompts in the batch to the maximum prompt length within
    the batch (or to a configured fixed length). Constructs causal
    attention masks and position IDs for autoregressive generation.

    Args:
        batch: List of sample dicts, each containing:
            - prompt_tokens: (S,) padded token IDs
            - prompt_length: scalar actual prompt length

    Returns:
        Dictionary with:
            - prompt_tokens: (B, S_max) padded token IDs
            - prompt_lengths: (B,) actual prompt lengths
            - attention_mask: (B, S_max) binary mask (1 = attend, 0 = pad)
            - position_ids: (B, S_max) position indices
    """
    prompt_tokens = torch.stack([s["prompt_tokens"] for s in batch])
    prompt_lengths = torch.stack([s["prompt_length"] for s in batch])

    batch_size, seq_length = prompt_tokens.shape

    # Trim to the longest prompt in this batch to save memory
    max_prompt_length = prompt_lengths.max().item()
    prompt_tokens = prompt_tokens[:, :max_prompt_length]

    # Build attention mask: 1 for real tokens, 0 for padding
    attention_mask = torch.zeros(
        batch_size, max_prompt_length, dtype=torch.bool
    )
    for i in range(batch_size):
        attention_mask[i, : prompt_lengths[i]] = True

    # Position IDs: 0-indexed positions
    position_ids = torch.arange(max_prompt_length, dtype=torch.long)
    position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)

    return {
        "prompt_tokens": prompt_tokens,
        "prompt_lengths": prompt_lengths,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
    }
