#!/usr/bin/env python3
"""
Serve the PPO critic and reward model via HTTP.

Launches the combined critic + reward model server that the PPO actor
training process communicates with. The server provides three endpoints:
- /infer: Compute reward scores and value estimates for generated responses
- /train: Update the critic network on rollout data
- /save: Save a critic checkpoint

This server must be running before starting the actor training script.

Usage:
    python scripts/serve_ppo_critic.py --config config/default.yaml
    python scripts/serve_ppo_critic.py --config config/default.yaml --port 5556

Reference: NeMo Aligner's serve_ppo_critic.py
(examples/nlp/gpt/serve_ppo_critic.py)
"""

import argparse
import logging
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import torch

from src.models.critic import PPOCriticModel
from src.serving.critic_server import CriticServer
from src.utils.config import load_config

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
        "--port",
        type=int,
        default=None,
        help="Override server port (default: from config or 5556)",
    )
    parser.add_argument(
        "--reward-model-path",
        type=str,
        default=None,
        help="Path to trained reward model checkpoint",
    )
    parser.add_argument(
        "--critic-checkpoint",
        type=str,
        default=None,
        help="Path to critic checkpoint to resume from",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load configuration
    cfg = load_config(args.config)

    # Determine port
    critic_cfg = cfg.get("remote_critic_rm", {}).get("critic", {})
    port = args.port or critic_cfg.get("port", 5556)

    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    # Load reward model and initialize critic
    rm_path = args.reward_model_path or cfg.model.get("restore_path")
    if rm_path:
        logger.info("Loading reward model from: %s", rm_path)
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(rm_path)
            backbone = AutoModelForCausalLM.from_pretrained(
                rm_path, output_hidden_states=True
            )

            if tokenizer.pad_token_id is None:
                tokenizer.pad_token_id = tokenizer.eos_token_id

            backbone = backbone.to(device)
            hidden_size = backbone.config.hidden_size

        except ImportError:
            logger.error(
                "transformers package required. Install with: pip install transformers"
            )
            sys.exit(1)
    else:
        logger.error(
            "No model path specified. Provide --reward-model-path or set "
            "model.restore_path in config."
        )
        sys.exit(1)

    # Create critic model
    critic = PPOCriticModel(
        backbone=backbone,
        hidden_size=hidden_size,
        output_sequence=True,
        loss_clip_val=0.2,
    ).to(device)

    # Load critic checkpoint if provided
    if args.critic_checkpoint:
        state = torch.load(args.critic_checkpoint, map_location=device)
        critic.load_state_dict(state["model_state_dict"])
        logger.info("Loaded critic checkpoint from %s", args.critic_checkpoint)

    # Set up critic optimizer
    optim_cfg = cfg.model.get("optim", {})
    critic_optimizer = torch.optim.AdamW(
        critic.parameters(),
        lr=optim_cfg.get("lr", 9.65e-6),
        weight_decay=optim_cfg.get("weight_decay", 0.01),
    )

    # Define server handler functions
    def infer_fn(tokens: np.ndarray, seq_lengths: np.ndarray):
        """Compute rewards and value estimates for a batch of sequences."""
        with torch.no_grad():
            input_ids = torch.tensor(tokens, dtype=torch.long, device=device)
            attention_mask = (input_ids != tokenizer.pad_token_id).long()

            # Get value estimates from critic
            values = critic.get_values(input_ids, attention_mask)

            # Get reward scores (last token hidden state through value head)
            # In a full implementation, a separate reward model head would be used
            batch_size = input_ids.shape[0]
            rewards = values[torch.arange(batch_size), seq_lengths.flatten() - 1]

        return rewards.cpu().numpy(), values.cpu().numpy()

    def train_fn(train_data: dict) -> float:
        """Update the critic on a batch of rollout data."""
        tokens = torch.tensor(train_data["tokens"], dtype=torch.long, device=device)
        returns = torch.tensor(train_data["returns"], dtype=torch.float32, device=device)
        prev_values = torch.tensor(train_data["prev_values"], dtype=torch.float32, device=device)
        mask = torch.tensor(train_data["mask"], dtype=torch.float32, device=device)
        attention_mask = (tokens != tokenizer.pad_token_id).long()

        critic_optimizer.zero_grad()
        loss, metrics = critic.compute_critic_loss(
            input_ids=tokens,
            returns=returns,
            prev_values=prev_values,
            mask=mask,
            attention_mask=attention_mask,
        )
        loss.backward()

        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
        critic_optimizer.step()

        logger.debug("Critic train: loss=%.4f", metrics["critic_loss"])
        return metrics["critic_loss"]

    def save_fn() -> None:
        """Save a critic checkpoint."""
        logging_cfg = cfg.get("logging", {})
        save_dir = Path(logging_cfg.get("log_dir", "./logs")) / "critic_checkpoints"
        save_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = save_dir / "critic_latest.pt"
        torch.save({
            "model_state_dict": critic.state_dict(),
            "optimizer_state_dict": critic_optimizer.state_dict(),
        }, ckpt_path)
        logger.info("Critic checkpoint saved to %s", ckpt_path)

    # Create and start server
    server = CriticServer(
        infer_fn=infer_fn,
        train_fn=train_fn,
        save_fn=save_fn,
        port=port,
    )

    logger.info("Starting critic/RM server on port %d", port)
    logger.info("Endpoints: /infer, /train, /save")
    logger.info("Waiting for actor process to connect...")

    try:
        server.start(background=False)
    except KeyboardInterrupt:
        logger.info("Shutting down critic server")
        server.shutdown()


if __name__ == "__main__":
    main()
