"""
PPO Trainer for RLHF alignment.

Orchestrates the full PPO training loop: rollout generation, advantage
estimation, actor policy updates, and critic training. This is the central
algorithm that coordinates the actor model, critic server, and reward model
to iteratively align the language model with human preferences.

Reference: NeMo Aligner's PPOTrainer
(nemo_aligner/algorithms/ppo.py, ~640 lines)
"""

import logging
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.utils.ppo_utils import (
    calculate_advantages_and_returns,
    calculate_kl_penalty,
    calculate_ppo_rewards,
    create_mask,
    masked_mean,
    normalize_tensor,
)

logger = logging.getLogger(__name__)


class PPOTrainer:
    """Proximal Policy Optimization trainer for RLHF.

    Implements the PPO-RLHF training loop which alternates between:
    1. **Rollout phase**: Actor generates responses, RM scores them, critic
       provides value estimates.
    2. **Advantage estimation**: GAE computes advantages from rewards and values.
    3. **Actor update**: PPO clipped surrogate objective updates the actor.
    4. **Critic update**: Value function loss updates the critic (via server).

    This corresponds to NeMo Aligner's PPOTrainer.fit() method, simplified
    for clarity without Megatron distributed parallelism.

    Args:
        cfg: Training configuration (OmegaConf DictConfig or dict).
        actor: PPO actor model with generate(), get_log_probs(), compute_ppo_loss().
        optimizer: Optimizer for the actor model.
        scheduler: Learning rate scheduler (optional).
        train_dataloader: DataLoader providing prompt batches.
        val_dataloader: DataLoader for validation (optional).
        rm_critic_client: Client for communicating with the critic/RM server.
        checkpoint_dir: Directory for saving checkpoints.

    Example::

        trainer = PPOTrainer(
            cfg=cfg.trainer.ppo,
            actor=actor_model,
            optimizer=optimizer,
            scheduler=scheduler,
            train_dataloader=train_dl,
            val_dataloader=val_dl,
            rm_critic_client=client,
        )
        trainer.fit()
    """

    def __init__(
        self,
        cfg: Any,
        actor: Any,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any] = None,
        train_dataloader: Optional[DataLoader] = None,
        val_dataloader: Optional[DataLoader] = None,
        rm_critic_client: Optional[Any] = None,
        checkpoint_dir: str = "./checkpoints",
    ) -> None:
        self.cfg = cfg
        self.actor = actor
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.rm_critic = rm_critic_client
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # PPO hyperparameters
        self.initial_policy_kl_penalty = getattr(cfg, "initial_policy_kl_penalty", 0.01)
        self.use_absolute_kl = getattr(cfg, "use_absolute_kl", True)
        self.discount_factor = getattr(cfg, "discount_factor", 1.0)
        self.gae_lambda = getattr(cfg, "gae_lambda", 0.95)
        self.normalize_advantages = getattr(cfg, "normalize_advantages", True)
        self.critic_warmup_steps = getattr(cfg, "critic_warmup_steps", 0)
        self.ppo_epochs = getattr(cfg, "ppo_epochs", 1)

        # Training loop control
        self.max_epochs = getattr(cfg, "max_epochs", 1)
        self.max_steps = getattr(cfg, "max_steps", -1)
        self.val_check_interval = getattr(cfg, "val_check_interval", 10)
        self.save_interval = getattr(cfg, "save_interval", 100)
        self.gradient_clip_val = getattr(cfg, "gradient_clip_val", 1.0)

        # State tracking
        self.step = 0
        self.ppo_optimization_step = 0
        self.consumed_samples = 0

        # Generation parameters
        gen_cfg = getattr(cfg, "generation", None)
        if gen_cfg is not None:
            sampling = getattr(gen_cfg, "sampling", {})
            length = getattr(gen_cfg, "length", {})
            self.gen_temperature = getattr(sampling, "temperature", 1.0)
            self.gen_top_k = getattr(sampling, "top_k", 0)
            self.gen_top_p = getattr(sampling, "top_p", 1.0)
            self.gen_max_length = getattr(length, "max_length", 2048)
            self.gen_min_length = getattr(length, "min_length", 1)
        else:
            self.gen_temperature = 1.0
            self.gen_top_k = 0
            self.gen_top_p = 1.0
            self.gen_max_length = 2048
            self.gen_min_length = 1

        self.compute_init_policy_kl = self.initial_policy_kl_penalty > 0

        logger.info(
            "PPOTrainer initialized: kl_penalty=%.4f, gae_lambda=%.2f, "
            "discount=%.2f, ppo_epochs=%d, critic_warmup=%d",
            self.initial_policy_kl_penalty,
            self.gae_lambda,
            self.discount_factor,
            self.ppo_epochs,
            self.critic_warmup_steps,
        )

    def fit(self) -> Dict[str, List[float]]:
        """Execute the full PPO training loop.

        This is the main entry point. It iterates over epochs and steps,
        performing rollouts, advantage estimation, and policy updates.

        The loop structure mirrors NeMo Aligner's PPOTrainer.fit():
        1. For each step, generate rollouts (actor generates, RM scores)
        2. Compute GAE advantages and returns
        3. Optionally warm up the critic (first step only)
        4. Update the actor using PPO clipped surrogate loss
        5. Update the critic via the server
        6. Periodically validate and checkpoint

        Returns:
            Dictionary of training metric histories.
        """
        if self.train_dataloader is None:
            raise ValueError("train_dataloader must be provided for fit()")

        history: Dict[str, List[float]] = {
            "rewards": [],
            "actor_loss": [],
            "critic_loss": [],
            "kl_divergence": [],
        }

        steps_per_epoch = len(self.train_dataloader)
        total_steps = self.max_steps if self.max_steps > 0 else steps_per_epoch * self.max_epochs

        logger.info(
            "Starting PPO training: %d epochs, %d steps/epoch, %d total steps",
            self.max_epochs,
            steps_per_epoch,
            total_steps,
        )

        for epoch in range(self.max_epochs):
            logger.info("=== Epoch %d/%d ===", epoch + 1, self.max_epochs)

            for batch_idx, batch in enumerate(
                tqdm(self.train_dataloader, desc=f"Epoch {epoch + 1}")
            ):
                if self.max_steps > 0 and self.step >= self.max_steps:
                    logger.info("Reached max_steps=%d, stopping", self.max_steps)
                    break

                step_metrics = self._training_step(batch)
                self.step += 1
                self.consumed_samples += batch["prompt_tokens"].shape[0]

                # Record metrics
                for key in history:
                    if key in step_metrics:
                        history[key].append(step_metrics[key])

                # Log progress
                if self.step % max(getattr(self.cfg, "log_every_n_steps", 1), 1) == 0:
                    self._log_metrics(step_metrics)

                # Validation
                if (
                    self.val_dataloader is not None
                    and self.step % self.val_check_interval == 0
                ):
                    val_metrics = self.run_validation()
                    logger.info(
                        "Validation at step %d: %s",
                        self.step,
                        {k: f"{v:.4f}" for k, v in val_metrics.items()},
                    )

                # Checkpoint
                if self.step % self.save_interval == 0:
                    self._save_checkpoint()

            if self.max_steps > 0 and self.step >= self.max_steps:
                break

        # Final checkpoint
        self._save_checkpoint()
        logger.info("PPO training completed: %d steps, %d samples consumed",
                     self.step, self.consumed_samples)

        return history

    def _training_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Execute a single PPO training step.

        1. Generate rollouts (actor generates, RM/critic scores)
        2. Compute advantages via GAE
        3. Critic warmup (first step only)
        4. Actor PPO update
        5. Critic training update

        Args:
            batch: Prompt batch with prompt_tokens, prompt_lengths, etc.

        Returns:
            Dictionary of step metrics.
        """
        device = next(self.actor.model.parameters()).device
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}

        # --- Phase 1: Rollout ---
        rollout_data = self._generate_rollouts(batch)

        # --- Phase 2: Compute PPO data (advantages, returns) ---
        ppo_data = self._compute_ppo_data(rollout_data)

        # --- Phase 3: Critic warmup (first step only) ---
        critic_loss = 0.0
        if self.step == 0 and self.critic_warmup_steps > 0 and self.rm_critic is not None:
            for warmup_step in range(self.critic_warmup_steps):
                critic_loss = self.rm_critic.train_critic(ppo_data)
                logger.debug("Critic warmup step %d: loss=%.4f", warmup_step, critic_loss)

        # --- Phase 4: Actor PPO update ---
        actor_metrics = self._update_actor(ppo_data)

        # --- Phase 5: Critic update ---
        if self.rm_critic is not None:
            critic_loss = self.rm_critic.train_critic(ppo_data)

        # Combine metrics
        metrics = {
            "rewards": rollout_data.get("mean_reward", 0.0),
            "kl_divergence": rollout_data.get("mean_kl", 0.0),
            "critic_loss": critic_loss,
            "response_length": rollout_data.get("mean_response_length", 0.0),
            **actor_metrics,
        }

        return metrics

    @torch.no_grad()
    def _generate_rollouts(
        self, batch: Dict[str, torch.Tensor]
    ) -> Dict[str, Any]:
        """Generate rollouts: actor produces responses, RM/critic scores them.

        This implements the inference/rollout phase of PPO:
        1. Actor generates responses to prompts
        2. Critic server provides value estimates and reward scores
        3. Compute log probabilities for generated tokens
        4. Optionally compute reference policy log probs for KL penalty

        Args:
            batch: Prompt batch.

        Returns:
            Rollout data dictionary with all tensors needed for PPO updates.
        """
        self.actor.model.eval()

        # 1. Generate responses
        generation_output = self.actor.generate(
            prompt_tokens=batch["prompt_tokens"],
            prompt_lengths=batch["prompt_lengths"],
            attention_mask=batch["attention_mask"],
            max_length=self.gen_max_length,
            min_length=self.gen_min_length,
            temperature=self.gen_temperature,
            top_k=self.gen_top_k,
            top_p=self.gen_top_p,
        )

        response_tokens = generation_output["response_tokens"]
        response_lengths = generation_output["response_lengths"]
        prompt_lengths = generation_output["prompt_lengths"]
        is_end = generation_output["is_end"]

        # 2. Get rewards and values from critic/RM server
        if self.rm_critic is not None:
            rm_result = self.rm_critic.infer_rm_critic({
                "response_tokens": response_tokens,
                "response_lengths": response_lengths,
            })
            rewards = rm_result.rewards.to(response_tokens.device)
            values = rm_result.values.to(response_tokens.device)
        else:
            # Placeholder for standalone testing
            batch_size = response_tokens.shape[0]
            seq_len = response_tokens.shape[1] - 1
            rewards = torch.zeros(batch_size, device=response_tokens.device)
            values = torch.zeros(batch_size, seq_len, device=response_tokens.device)

        # 3. Compute current policy log probabilities
        log_probs = self.actor.get_log_probs(response_tokens)

        # 4. Compute reference policy log probs (for KL penalty)
        init_log_probs = None
        mean_kl = 0.0
        if self.compute_init_policy_kl:
            init_log_probs = self.actor.get_init_policy_log_probs(response_tokens)
            kl = calculate_kl_penalty(
                log_probs, init_log_probs, use_absolute_kl=self.use_absolute_kl
            )
            mean_kl = kl.mean().item()

        # Compute response length statistics
        actual_gen_lengths = response_lengths - prompt_lengths
        mean_response_length = actual_gen_lengths.float().mean().item()

        return {
            "response_tokens": response_tokens,
            "response_lengths": response_lengths,
            "prompt_lengths": prompt_lengths,
            "is_end": is_end,
            "rewards": rewards,
            "values": values,
            "log_probs": log_probs,
            "init_log_probs": init_log_probs,
            "mean_reward": rewards.mean().item(),
            "mean_kl": mean_kl,
            "mean_response_length": mean_response_length,
        }

    def _compute_ppo_data(
        self, rollout_data: Dict[str, Any]
    ) -> Dict[str, torch.Tensor]:
        """Process rollout data into PPO training data.

        Computes KL-penalized rewards, GAE advantages, and returns.
        This mirrors NeMo Aligner's PPOTrainer.generate_ppo_data().

        Args:
            rollout_data: Raw rollout data from _generate_rollouts().

        Returns:
            Dictionary with all tensors needed for actor and critic updates.
        """
        values = rollout_data["values"]
        rewards = rollout_data["rewards"]
        response_lengths = rollout_data["response_lengths"]
        prompt_lengths = rollout_data["prompt_lengths"]
        log_probs = rollout_data["log_probs"]
        init_log_probs = rollout_data["init_log_probs"]

        # Compute KL penalty
        init_policy_kl = None
        if init_log_probs is not None:
            init_policy_kl = calculate_kl_penalty(
                log_probs, init_log_probs, use_absolute_kl=self.use_absolute_kl
            )

        # Build reward sequence with KL penalty
        rewards_with_kl = calculate_ppo_rewards(
            values=values,
            rewards=rewards,
            response_lengths=response_lengths,
            init_policy_kl=init_policy_kl,
            kl_penalty_factor=self.initial_policy_kl_penalty,
        )

        # Create response mask (excludes prompt and padding)
        mask = create_mask(values, prompt_lengths, response_lengths)

        # GAE advantage estimation
        advantages, returns = calculate_advantages_and_returns(
            values=values,
            rewards=rewards_with_kl,
            discount_factor=self.discount_factor,
            gae_lambda=self.gae_lambda,
            mask=mask,
        )

        # Normalize advantages
        if self.normalize_advantages:
            advantages = normalize_tensor(advantages, mask)

        return {
            "response_tokens": rollout_data["response_tokens"],
            "response_lengths": response_lengths,
            "prompt_lengths": prompt_lengths,
            "is_end": rollout_data["is_end"],
            "log_probs": log_probs,
            "values": values,
            "rewards": rewards,
            "advantages": advantages,
            "returns": returns,
            "mask": mask,
        }

    def _update_actor(
        self, ppo_data: Dict[str, torch.Tensor]
    ) -> Dict[str, float]:
        """Update the actor model using PPO clipped surrogate loss.

        Runs multiple PPO epochs over the rollout batch, computing the
        clipped policy ratio loss and updating via gradient descent.

        Args:
            ppo_data: PPO training data from _compute_ppo_data().

        Returns:
            Dictionary of actor update metrics.
        """
        self.actor.model.train()

        total_actor_loss = 0.0
        total_clip_fraction = 0.0
        total_approx_kl = 0.0
        num_updates = 0

        for ppo_epoch in range(self.ppo_epochs):
            self.optimizer.zero_grad()

            actor_loss, metrics = self.actor.compute_ppo_loss(
                response_tokens=ppo_data["response_tokens"],
                prev_log_probs=ppo_data["log_probs"].detach(),
                advantages=ppo_data["advantages"].detach(),
                mask=ppo_data["mask"].detach(),
            )

            actor_loss.backward()

            # Gradient clipping
            if self.gradient_clip_val > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.actor.model.parameters(),
                    self.gradient_clip_val,
                )

            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()

            self.ppo_optimization_step += 1
            total_actor_loss += metrics["actor_loss"]
            total_clip_fraction += metrics["clip_fraction"]
            total_approx_kl += metrics["approx_kl"]
            num_updates += 1

        return {
            "actor_loss": total_actor_loss / max(num_updates, 1),
            "clip_fraction": total_clip_fraction / max(num_updates, 1),
            "approx_kl": total_approx_kl / max(num_updates, 1),
        }

    @torch.no_grad()
    def run_validation(self) -> Dict[str, float]:
        """Run validation on the validation dataset.

        Generates rollouts on validation prompts and computes metrics
        without updating any model parameters.

        Returns:
            Dictionary of validation metrics.
        """
        if self.val_dataloader is None:
            return {}

        self.actor.model.eval()

        total_reward = 0.0
        total_kl = 0.0
        total_length = 0.0
        num_batches = 0

        for batch in self.val_dataloader:
            device = next(self.actor.model.parameters()).device
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

            rollout_data = self._generate_rollouts(batch)

            total_reward += rollout_data["mean_reward"]
            total_kl += rollout_data["mean_kl"]
            total_length += rollout_data["mean_response_length"]
            num_batches += 1

        n = max(num_batches, 1)
        return {
            "val_reward": total_reward / n,
            "val_kl": total_kl / n,
            "val_response_length": total_length / n,
        }

    def _save_checkpoint(self) -> None:
        """Save a training checkpoint.

        Saves the actor model state, optimizer state, scheduler state,
        and trainer state (step, consumed_samples, etc.).
        """
        ckpt_path = self.checkpoint_dir / f"checkpoint_step_{self.step}.pt"

        state = {
            "step": self.step,
            "consumed_samples": self.consumed_samples,
            "ppo_optimization_step": self.ppo_optimization_step,
            "model_state_dict": self.actor.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }
        if self.scheduler is not None:
            state["scheduler_state_dict"] = self.scheduler.state_dict()

        torch.save(state, ckpt_path)
        logger.info("Checkpoint saved to %s", ckpt_path)

        # Trigger critic save
        if self.rm_critic is not None:
            try:
                self.rm_critic.save()
            except Exception as e:
                logger.warning("Failed to save critic checkpoint: %s", e)

    def _log_metrics(self, metrics: Dict[str, float]) -> None:
        """Log training metrics to console."""
        parts = [f"step={self.step}"]
        for key, value in metrics.items():
            if isinstance(value, float):
                parts.append(f"{key}={value:.4f}")
        logger.info(" | ".join(parts))

    def state_dict(self) -> Dict[str, Any]:
        """Return trainer state for checkpointing."""
        return {
            "step": self.step,
            "consumed_samples": self.consumed_samples,
            "ppo_optimization_step": self.ppo_optimization_step,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Restore trainer state from a checkpoint."""
        self.step = state_dict["step"]
        self.consumed_samples = state_dict["consumed_samples"]
        self.ppo_optimization_step = state_dict["ppo_optimization_step"]
        logger.info("Restored trainer state: step=%d", self.step)
