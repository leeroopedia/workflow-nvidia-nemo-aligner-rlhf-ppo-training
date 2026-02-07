"""
PPO Critic Model for RLHF training.

The critic (value network) estimates the expected future reward at each
token position. These value estimates are used in Generalized Advantage
Estimation (GAE) to compute advantages for the PPO actor update. The
critic is co-located with the reward model on the critic server and is
updated after each rollout batch.

Reference: NeMo Aligner's MegatronGPTCriticModel
(nemo_aligner/models/nlp/gpt/megatron_gpt_critic.py)
"""

import logging
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class PPOCriticModel(nn.Module):
    """Critic model that estimates per-token value functions for PPO.

    The critic takes a pretrained language model backbone and adds a
    scalar value head that projects hidden states to a single value
    per token position.

    Args:
        backbone: Pretrained language model backbone. Must support
            forward(input_ids, attention_mask) returning hidden states.
        hidden_size: Hidden dimension of the backbone model.
        output_sequence: If True, output per-token values (standard for PPO).
            If False, output a single value per sequence (used for reward models).
        loss_clip_val: Value loss clipping range to prevent sudden value shifts.
    """

    def __init__(
        self,
        backbone: nn.Module,
        hidden_size: int,
        output_sequence: bool = True,
        loss_clip_val: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.output_sequence = output_sequence
        self.loss_clip_val = loss_clip_val

        # Value head: projects hidden states to scalar values
        self.value_head = nn.Linear(hidden_size, 1, bias=False)
        nn.init.zeros_(self.value_head.weight)

        logger.info(
            "Initialized PPO critic (hidden_size=%d, output_sequence=%s, "
            "loss_clip_val=%.3f)",
            hidden_size,
            output_sequence,
            loss_clip_val,
        )

    @torch.no_grad()
    def get_values(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute value estimates for each token position.

        Args:
            input_ids: Token IDs, shape (B, S).
            attention_mask: Attention mask, shape (B, S).

        Returns:
            Per-token value estimates, shape (B, S) if output_sequence=True,
            or (B,) if output_sequence=False.
        """
        self.eval()
        hidden_states = self._get_hidden_states(input_ids, attention_mask)
        values = self.value_head(hidden_states).squeeze(-1)

        if not self.output_sequence:
            # Take value at the last non-padding position
            if attention_mask is not None:
                last_pos = attention_mask.sum(dim=-1) - 1
                values = values[torch.arange(values.shape[0]), last_pos]
            else:
                values = values[:, -1]

        return values

    def compute_critic_loss(
        self,
        input_ids: torch.Tensor,
        returns: torch.Tensor,
        prev_values: torch.Tensor,
        mask: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute the clipped value function loss for the critic.

        Uses the same clipping approach as the PPO actor loss to prevent
        the value function from changing too rapidly:

            L_value = max(
                (V_new - R)^2,
                (clip(V_new, V_old - eps, V_old + eps) - R)^2
            )

        Args:
            input_ids: Token IDs, shape (B, S).
            returns: Target returns from GAE, shape (B, S-1).
            prev_values: Value estimates from the rollout, shape (B, S-1).
            mask: Binary mask for response tokens, shape (B, S-1).
            attention_mask: Attention mask, shape (B, S).

        Returns:
            Tuple of (scalar loss, metrics dict with 'critic_loss',
            'value_mean', 'return_mean').
        """
        hidden_states = self._get_hidden_states(input_ids, attention_mask)

        # Get per-token values, aligned with returns (shifted by 1)
        values = self.value_head(hidden_states[:, :-1, :]).squeeze(-1)

        # Unclipped value loss
        value_loss_unclipped = 0.5 * (values - returns) ** 2

        # Clipped value loss
        values_clipped = prev_values + (values - prev_values).clamp(
            -self.loss_clip_val, self.loss_clip_val
        )
        value_loss_clipped = 0.5 * (values_clipped - returns) ** 2

        # Take the maximum (pessimistic bound)
        critic_loss = torch.max(value_loss_unclipped, value_loss_clipped)

        # Masked mean
        critic_loss = (critic_loss * mask).sum() / mask.sum().clamp(min=1)

        metrics = {
            "critic_loss": critic_loss.item(),
            "value_mean": (values * mask).sum().item() / mask.sum().clamp(min=1).item(),
            "return_mean": (returns * mask).sum().item() / mask.sum().clamp(min=1).item(),
        }

        return critic_loss, metrics

    def _get_hidden_states(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Extract hidden states from the backbone model.

        Args:
            input_ids: Token IDs, shape (B, S).
            attention_mask: Attention mask, shape (B, S).

        Returns:
            Hidden states, shape (B, S, H).
        """
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )

        if hasattr(outputs, "hidden_states") and outputs.hidden_states is not None:
            return outputs.hidden_states[-1]
        elif hasattr(outputs, "last_hidden_state"):
            return outputs.last_hidden_state
        else:
            raise ValueError(
                "Backbone model must return hidden_states or last_hidden_state. "
                "Ensure output_hidden_states=True is supported."
            )
