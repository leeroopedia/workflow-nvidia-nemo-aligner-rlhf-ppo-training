"""
PPO Actor Model for RLHF training.

The actor is the language model being aligned via PPO. It generates responses
to prompts during the rollout phase, computes log probabilities for the PPO
objective, and maintains a reference copy of the initial policy for KL
divergence computation.

Reference: NeMo Aligner's MegatronGPTActorModel
(nemo_aligner/models/nlp/gpt/megatron_gpt_ppo_actor.py)
"""

import copy
import logging
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class PPOActorModel(nn.Module):
    """PPO actor model wrapping a pretrained causal language model.

    This class adds PPO-specific functionality on top of a standard
    causal LM: response generation, log probability computation,
    reference policy management, and the PPO clipped surrogate loss.

    Args:
        model: Pretrained causal language model (e.g., GPT-2, LLaMA).
            Must support forward(input_ids, attention_mask) -> logits
            and generate(input_ids, ...) -> token_ids.
        tokenizer: Tokenizer compatible with the model.
        entropy_bonus: Weight for entropy regularization in the PPO loss.
        ratio_eps: PPO clipping range (epsilon), typically 0.2.
        forward_micro_batch_size: Micro batch size for log prob inference.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        entropy_bonus: float = 0.0,
        ratio_eps: float = 0.2,
        forward_micro_batch_size: int = 8,
    ) -> None:
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.entropy_bonus = entropy_bonus
        self.ratio_eps = ratio_eps
        self.forward_micro_batch_size = forward_micro_batch_size

        # Reference policy state dict stored on CPU for memory efficiency
        self.init_policy_state_dict: Optional[Dict[str, torch.Tensor]] = None

    def save_init_policy(self) -> None:
        """Save a copy of the current model weights as the reference policy.

        The reference policy is used to compute KL divergence during training.
        Weights are stored on CPU to conserve GPU memory.

        In NeMo Aligner, this is done via retrieve_model_state_dict_in_cpu().
        """
        self.init_policy_state_dict = {
            k: v.cpu().clone() for k, v in self.model.state_dict().items()
        }
        logger.info("Saved initial policy state dict to CPU (%d parameters)",
                     len(self.init_policy_state_dict))

    @torch.no_grad()
    def generate(
        self,
        prompt_tokens: torch.Tensor,
        prompt_lengths: torch.Tensor,
        attention_mask: torch.Tensor,
        max_length: int = 2048,
        min_length: int = 1,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        eos_token_id: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """Generate responses to prompts using the actor model.

        This implements the rollout phase of PPO. The actor generates
        responses autoregressively using the specified sampling parameters.

        Args:
            prompt_tokens: Tokenized prompts, shape (B, S_prompt).
            prompt_lengths: Actual prompt lengths, shape (B,).
            attention_mask: Attention mask for prompts, shape (B, S_prompt).
            max_length: Maximum total sequence length (prompt + response).
            min_length: Minimum response length before EOS is allowed.
            temperature: Sampling temperature. Higher = more random.
            top_k: Top-k sampling. 0 = disabled.
            top_p: Nucleus sampling threshold. 1.0 = disabled.
            eos_token_id: End-of-sequence token ID.

        Returns:
            Dictionary with:
                - response_tokens: (B, max_length) full sequence (prompt + response)
                - response_lengths: (B,) total length of each sequence
                - prompt_lengths: (B,) prompt lengths (passed through)
                - is_end: (B, max_length - 1) boolean mask marking EOS positions
        """
        self.model.eval()

        if eos_token_id is None:
            eos_token_id = self.tokenizer.eos_token_id

        batch_size = prompt_tokens.shape[0]
        device = prompt_tokens.device

        # Initialize output with prompts
        generated = prompt_tokens.clone()
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for step in range(prompt_tokens.shape[1], max_length):
            # Forward pass to get next token logits
            outputs = self.model(
                input_ids=generated,
                attention_mask=(generated != self.tokenizer.pad_token_id),
            )

            if hasattr(outputs, "logits"):
                next_token_logits = outputs.logits[:, -1, :]
            else:
                next_token_logits = outputs[:, -1, :]

            # Apply temperature
            if temperature != 1.0:
                next_token_logits = next_token_logits / temperature

            # Apply top-k filtering
            if top_k > 0:
                top_k_vals, _ = torch.topk(next_token_logits, top_k)
                threshold = top_k_vals[:, -1].unsqueeze(-1)
                next_token_logits[next_token_logits < threshold] = float("-inf")

            # Apply top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(
                    next_token_logits, descending=True
                )
                cumulative_probs = torch.cumsum(
                    F.softmax(sorted_logits, dim=-1), dim=-1
                )
                mask = cumulative_probs - F.softmax(sorted_logits, dim=-1) >= top_p
                sorted_logits[mask] = float("-inf")
                next_token_logits = sorted_logits.scatter(
                    1, sorted_indices, sorted_logits
                )

            # Sample next token
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # Force non-EOS for min_length
            steps_generated = step - prompt_lengths
            force_continue = steps_generated < min_length
            next_token[force_continue] = torch.where(
                next_token[force_continue] == eos_token_id,
                torch.multinomial(
                    probs[force_continue], num_samples=1
                ),
                next_token[force_continue],
            )

            # Replace with pad for already-finished sequences
            next_token[finished] = self.tokenizer.pad_token_id

            # Check for EOS
            just_finished = (next_token.squeeze(-1) == eos_token_id) & ~finished
            finished = finished | just_finished

            generated = torch.cat([generated, next_token], dim=-1)

            if finished.all():
                break

        # Pad to max_length if needed
        if generated.shape[1] < max_length:
            pad_length = max_length - generated.shape[1]
            padding = torch.full(
                (batch_size, pad_length),
                self.tokenizer.pad_token_id,
                dtype=torch.long,
                device=device,
            )
            generated = torch.cat([generated, padding], dim=-1)
        else:
            generated = generated[:, :max_length]

        # Compute response lengths (prompt + generated response)
        response_lengths = torch.zeros(batch_size, dtype=torch.long, device=device)
        for i in range(batch_size):
            eos_positions = (generated[i, prompt_lengths[i]:] == eos_token_id).nonzero()
            if len(eos_positions) > 0:
                response_lengths[i] = prompt_lengths[i] + eos_positions[0].item() + 1
            else:
                response_lengths[i] = generated.shape[1]

        # Build is_end mask
        is_end = torch.zeros(
            batch_size, generated.shape[1] - 1, dtype=torch.bool, device=device
        )
        for i in range(batch_size):
            end_pos = response_lengths[i].item() - 1
            if 0 <= end_pos < is_end.shape[1]:
                is_end[i, end_pos] = True

        return {
            "response_tokens": generated,
            "response_lengths": response_lengths,
            "prompt_lengths": prompt_lengths,
            "is_end": is_end,
        }

    def get_log_probs(
        self,
        response_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Compute log probabilities of a token sequence under the current policy.

        Used to compute log pi(a_t | s_t) for the PPO ratio. Processes in
        micro batches to manage GPU memory.

        Args:
            response_tokens: Full sequences (prompt + response), shape (B, S).

        Returns:
            Log probabilities for each token (shifted), shape (B, S-1).
        """
        all_log_probs = []

        for start in range(0, response_tokens.shape[0], self.forward_micro_batch_size):
            end = start + self.forward_micro_batch_size
            tokens = response_tokens[start:end]

            attention_mask = (tokens != self.tokenizer.pad_token_id)

            outputs = self.model(
                input_ids=tokens,
                attention_mask=attention_mask,
            )

            if hasattr(outputs, "logits"):
                logits = outputs.logits
            else:
                logits = outputs

            # Shift: logits[:, :-1] predict tokens[:, 1:]
            shift_logits = logits[:, :-1, :]
            shift_tokens = tokens[:, 1:]

            log_probs = F.log_softmax(shift_logits, dim=-1)
            token_log_probs = log_probs.gather(
                2, shift_tokens.unsqueeze(-1)
            ).squeeze(-1)

            all_log_probs.append(token_log_probs)

        return torch.cat(all_log_probs, dim=0)

    @torch.no_grad()
    def get_init_policy_log_probs(
        self,
        response_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Compute log probabilities under the initial (reference) policy.

        Temporarily swaps in the saved initial policy weights, computes
        log probs, then restores the current weights. This is how NeMo
        Aligner computes the KL divergence penalty.

        Args:
            response_tokens: Full sequences (prompt + response), shape (B, S).

        Returns:
            Log probabilities under the reference policy, shape (B, S-1).

        Raises:
            RuntimeError: If init_policy_state_dict has not been saved.
        """
        if self.init_policy_state_dict is None:
            raise RuntimeError(
                "Initial policy state dict not saved. Call save_init_policy() first."
            )

        # Save current weights
        current_state = {
            k: v.clone() for k, v in self.model.state_dict().items()
        }

        # Load initial policy weights
        device = next(self.model.parameters()).device
        init_state = {
            k: v.to(device) for k, v in self.init_policy_state_dict.items()
        }
        self.model.load_state_dict(init_state)

        # Compute log probs with reference policy
        log_probs = self.get_log_probs(response_tokens)

        # Restore current weights
        self.model.load_state_dict(current_state)

        return log_probs

    def compute_ppo_loss(
        self,
        response_tokens: torch.Tensor,
        prev_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute the PPO clipped surrogate objective loss.

        The PPO loss prevents the policy from changing too much in a single
        update by clipping the probability ratio:

            L_CLIP = min(r_t * A_t, clip(r_t, 1-eps, 1+eps) * A_t)

        where r_t = pi_new(a_t|s_t) / pi_old(a_t|s_t) and A_t is the
        GAE-computed advantage.

        Args:
            response_tokens: Full sequences, shape (B, S).
            prev_log_probs: Log probs from the rollout policy, shape (B, S-1).
            advantages: GAE advantages, shape (B, S-1).
            mask: Binary mask for response tokens, shape (B, S-1).

        Returns:
            Tuple of (scalar loss, metrics dict with 'actor_loss', 'clip_fraction',
            'approx_kl', and optionally 'entropy').
        """
        # Current policy log probs
        curr_log_probs = self.get_log_probs(response_tokens)

        # Probability ratio
        log_ratio = curr_log_probs - prev_log_probs
        ratio = log_ratio.exp()

        # Clipped ratio
        ratio_clamped = ratio.clamp(1.0 - self.ratio_eps, 1.0 + self.ratio_eps)

        # PPO clipped surrogate loss (maximize advantage, so negate for loss)
        loss_unclipped = -advantages * ratio
        loss_clipped = -advantages * ratio_clamped
        ppo_loss = torch.max(loss_unclipped, loss_clipped)

        # Apply mask and compute mean
        actor_loss = (ppo_loss * mask).sum() / mask.sum().clamp(min=1)

        # Entropy bonus (optional)
        entropy = 0.0
        if self.entropy_bonus > 0:
            log_probs_full = F.log_softmax(
                self._get_logits(response_tokens)[:, :-1, :], dim=-1
            )
            token_entropy = -(log_probs_full.exp() * log_probs_full).sum(dim=-1)
            entropy = (token_entropy * mask).sum() / mask.sum().clamp(min=1)
            actor_loss = actor_loss - self.entropy_bonus * entropy

        # Metrics
        with torch.no_grad():
            clip_fraction = (
                ((ratio - 1.0).abs() > self.ratio_eps).float() * mask
            ).sum() / mask.sum().clamp(min=1)
            approx_kl = ((ratio - 1.0) - log_ratio).mean()

        metrics = {
            "actor_loss": actor_loss.item(),
            "clip_fraction": clip_fraction.item(),
            "approx_kl": approx_kl.item(),
        }
        if self.entropy_bonus > 0:
            metrics["entropy"] = entropy.item() if isinstance(entropy, torch.Tensor) else entropy

        return actor_loss, metrics

    def _get_logits(self, tokens: torch.Tensor) -> torch.Tensor:
        """Get raw logits from the model."""
        attention_mask = (tokens != self.tokenizer.pad_token_id)
        outputs = self.model(input_ids=tokens, attention_mask=attention_mask)
        return outputs.logits if hasattr(outputs, "logits") else outputs
