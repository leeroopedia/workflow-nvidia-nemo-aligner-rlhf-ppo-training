#!/usr/bin/env python3
"""
Train a GPT model using PPO-based RLHF.

Main entry point for the PPO actor training process. This script:
1. Loads a pretrained (SFT) model as the actor
2. Saves the initial policy for KL divergence computation
3. Builds prompt dataloaders for rollout generation
4. Connects to the critic/reward model server
5. Runs the PPO training loop

Usage:
    python scripts/train_ppo_actor.py --config config/default.yaml
    python scripts/train_ppo_actor.py --config config/experiments/small_model.yaml
    python scripts/train_ppo_actor.py --config config/default.yaml \\
        --override model.optim.lr=1e-5 \\
        --override trainer.ppo.initial_policy_kl_penalty=0.02

Reference: NeMo Aligner's train_gpt_ppo_actor.py
(examples/nlp/gpt/train_gpt_ppo_actor.py)
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from src.data.collate import rlhf_collate_fn
from src.data.dataset import build_rlhf_datasets
from src.models.actor import PPOActorModel
from src.serving.rm_critic_client import RMCriticClient
from src.training.ppo_trainer import PPOTrainer
from src.utils.config import load_config, validate_ppo_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Configuration overrides in dot notation (e.g., model.optim.lr=1e-5)",
    )
    return parser.parse_args()


def build_overrides(override_list: list) -> dict:
    """Parse CLI override strings into a dictionary."""
    overrides = {}
    for item in override_list:
        if "=" not in item:
            logger.warning("Ignoring malformed override: %s", item)
            continue
        key, value = item.split("=", 1)
        # Try to convert to numeric types
        try:
            value = int(value)
        except ValueError:
            try:
                value = float(value)
            except ValueError:
                if value.lower() in ("true", "false"):
                    value = value.lower() == "true"
        overrides[key] = value
    return overrides


def main() -> None:
    args = parse_args()

    # --- Load configuration ---
    overrides = build_overrides(args.override)
    cfg = load_config(args.config, overrides)
    validate_ppo_config(cfg)

    logger.info("Configuration:\n%s", OmegaConf.to_yaml(cfg))

    # --- Device setup ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    # --- Load pretrained model ---
    model_restore_path = cfg.model.get("restore_path")
    if model_restore_path:
        logger.info("Loading pretrained model from: %s", model_restore_path)
        # For HuggingFace models:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(model_restore_path)
            model = AutoModelForCausalLM.from_pretrained(model_restore_path)

            if tokenizer.pad_token_id is None:
                tokenizer.pad_token_id = tokenizer.eos_token_id

            model = model.to(device)
        except ImportError:
            logger.error(
                "transformers package required for model loading. "
                "Install with: pip install transformers"
            )
            sys.exit(1)
    else:
        logger.error(
            "No model restore path specified. Set model.restore_path in the config "
            "to a pretrained model checkpoint path or HuggingFace model ID."
        )
        sys.exit(1)

    # --- Create actor model ---
    model_ppo_cfg = cfg.model.get("ppo", {})
    actor = PPOActorModel(
        model=model,
        tokenizer=tokenizer,
        entropy_bonus=model_ppo_cfg.get("entropy_bonus", 0.0),
        ratio_eps=model_ppo_cfg.get("ratio_eps", 0.2),
        forward_micro_batch_size=model_ppo_cfg.get("forward_micro_batch_size", 8),
    )

    # Save initial policy for KL divergence
    kl_penalty = cfg.trainer.ppo.get("initial_policy_kl_penalty", 0.0)
    if kl_penalty > 0:
        logger.info("Saving initial policy for KL divergence computation")
        actor.save_init_policy()

    # --- Build datasets and dataloaders ---
    data_cfg = cfg.model.get("data", {})
    train_dataset, val_dataset = build_rlhf_datasets(
        train_file=data_cfg.get("train_file"),
        val_file=data_cfg.get("val_file"),
        tokenizer=tokenizer,
        max_seq_length=data_cfg.get("seq_length", 4096),
    )

    train_dataloader = None
    if train_dataset is not None:
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=cfg.model.get("micro_batch_size", 4),
            shuffle=True,
            num_workers=data_cfg.get("num_workers", 4),
            collate_fn=rlhf_collate_fn,
            pin_memory=True,
            drop_last=True,
        )

    val_dataloader = None
    if val_dataset is not None:
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=cfg.model.get("micro_batch_size", 4),
            shuffle=False,
            num_workers=data_cfg.get("num_workers", 4),
            collate_fn=rlhf_collate_fn,
            pin_memory=True,
        )

    # --- Set up optimizer and scheduler ---
    optim_cfg = cfg.model.get("optim", {})
    optimizer = torch.optim.AdamW(
        actor.model.parameters(),
        lr=optim_cfg.get("lr", 9.65e-6),
        weight_decay=optim_cfg.get("weight_decay", 0.01),
        betas=tuple(optim_cfg.get("betas", [0.9, 0.98])),
    )

    scheduler = None

    # --- Connect to critic/RM server ---
    rm_critic_cfg = cfg.get("remote_critic_rm", {})
    critic_cfg = rm_critic_cfg.get("critic", {})
    rm_cfg = rm_critic_cfg.get("reward_model", {})

    rm_critic_client = RMCriticClient(
        critic_ip=critic_cfg.get("ip", "localhost"),
        critic_port=critic_cfg.get("port", 5556),
        combine_rm_and_critic=rm_critic_cfg.get("combine_rm_and_critic_server", True),
        rm_ip=rm_cfg.get("ip", "localhost"),
        rm_port=rm_cfg.get("port", 5555),
        pad_to_length=rm_critic_cfg.get("pad_to_length"),
    )

    # --- Create PPO trainer ---
    # Merge trainer-level and model-level configs for the trainer
    trainer_ppo_cfg = cfg.trainer.ppo
    if hasattr(cfg.model, "generation"):
        OmegaConf.update(trainer_ppo_cfg, "generation", cfg.model.generation)

    logging_cfg = cfg.get("logging", {})
    checkpoint_dir = str(Path(logging_cfg.get("log_dir", "./logs")) / "checkpoints")

    trainer = PPOTrainer(
        cfg=trainer_ppo_cfg,
        actor=actor,
        optimizer=optimizer,
        scheduler=scheduler,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        rm_critic_client=rm_critic_client,
        checkpoint_dir=checkpoint_dir,
    )

    # --- Train ---
    logger.info("Starting PPO RLHF training")
    history = trainer.fit()
    logger.info("Training completed successfully!")

    # Log final metrics
    if history.get("rewards"):
        logger.info("Final reward: %.4f", history["rewards"][-1])
    if history.get("actor_loss"):
        logger.info("Final actor loss: %.4f", history["actor_loss"][-1])


if __name__ == "__main__":
    main()
