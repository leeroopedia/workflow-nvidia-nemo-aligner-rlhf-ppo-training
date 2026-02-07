"""Actor and critic model definitions for PPO RLHF."""

from src.models.actor import PPOActorModel
from src.models.critic import PPOCriticModel

__all__ = ["PPOActorModel", "PPOCriticModel"]
