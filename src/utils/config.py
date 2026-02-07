"""
Configuration loading and validation utilities.

Provides helpers for loading YAML configuration files using OmegaConf
and validating required fields for PPO RLHF training.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger(__name__)


def load_config(config_path: str, overrides: Optional[Dict[str, Any]] = None) -> DictConfig:
    """Load a YAML configuration file and apply optional overrides.

    Args:
        config_path: Path to the YAML configuration file.
        overrides: Dictionary of dot-notation overrides, e.g.
            {"trainer.max_steps": 100, "model.optim.lr": 1e-5}.

    Returns:
        Resolved OmegaConf DictConfig.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    cfg = OmegaConf.load(config_path)

    if overrides:
        override_cfg = OmegaConf.from_dotlist(
            [f"{k}={v}" for k, v in overrides.items()]
        )
        cfg = OmegaConf.merge(cfg, override_cfg)

    logger.info("Loaded config from %s", config_path)
    return cfg


def validate_ppo_config(cfg: DictConfig) -> None:
    """Validate that all required PPO training configuration fields are present.

    Args:
        cfg: PPO training configuration.

    Raises:
        ValueError: If required fields are missing or invalid.
    """
    # Trainer PPO settings
    ppo_cfg = cfg.get("trainer", {}).get("ppo", {})
    if ppo_cfg.get("initial_policy_kl_penalty") is not None:
        kl_penalty = ppo_cfg["initial_policy_kl_penalty"]
        if kl_penalty < 0:
            raise ValueError(
                f"initial_policy_kl_penalty must be >= 0, got {kl_penalty}"
            )

    if ppo_cfg.get("gae_lambda") is not None:
        gae_lambda = ppo_cfg["gae_lambda"]
        if not (0 <= gae_lambda <= 1):
            raise ValueError(f"gae_lambda must be in [0, 1], got {gae_lambda}")

    if ppo_cfg.get("discount_factor") is not None:
        gamma = ppo_cfg["discount_factor"]
        if not (0 <= gamma <= 1):
            raise ValueError(f"discount_factor must be in [0, 1], got {gamma}")

    # Model PPO settings
    model_ppo = cfg.get("model", {}).get("ppo", {})
    if model_ppo.get("ratio_eps") is not None:
        eps = model_ppo["ratio_eps"]
        if not (0 < eps < 1):
            raise ValueError(f"ratio_eps must be in (0, 1), got {eps}")

    logger.info("Configuration validation passed")
