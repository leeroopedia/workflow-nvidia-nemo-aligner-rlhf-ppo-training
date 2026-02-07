"""
Remote RM/Critic Client for PPO RLHF.

HTTP client that communicates with the critic server to send rollout data
for scoring (inference) and critic updates (training). In the NeMo Aligner
architecture, the actor and critic run as separate processes - this client
bridges the two via HTTP.

Reference: NeMo Aligner's RemoteGPTRMCriticClient
(nemo_aligner/models/nlp/gpt/reward_critic_clients.py)
"""

import json
import logging
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
from urllib.request import Request, urlopen
from urllib.error import URLError

import numpy as np
import torch

logger = logging.getLogger(__name__)


@dataclass
class RMCriticResult:
    """Container for asynchronous RM/critic inference results.

    In NeMo Aligner, this is RMCriticFutureResult which wraps PyTriton
    async futures. This reference implementation stores results directly.

    Attributes:
        rewards: Scalar rewards from the reward model, shape (B,).
        values: Per-token value estimates from the critic, shape (B, T).
    """

    rewards: torch.Tensor
    values: torch.Tensor


class RMCriticClient:
    """HTTP client for the critic/reward model server.

    Sends rollout data to the critic server for inference (reward scoring +
    value estimation) and training (critic updates). Supports both combined
    RM+critic servers and separate servers.

    Args:
        critic_ip: Critic server IP address.
        critic_port: Critic server port.
        combine_rm_and_critic: If True, the critic server also provides reward
            scores. If False, a separate RM server is used.
        rm_ip: Reward model server IP (only used if combine_rm_and_critic=False).
        rm_port: Reward model server port.
        pad_to_length: If set, pad token sequences to this length before sending.
        timeout: HTTP request timeout in seconds.

    Example::

        client = RMCriticClient(
            critic_ip="localhost",
            critic_port=5556,
            combine_rm_and_critic=True,
        )
        result = client.infer_rm_critic(rollout_batch)
        rewards = result.rewards  # (B,)
        values = result.values    # (B, T)
    """

    def __init__(
        self,
        critic_ip: str = "localhost",
        critic_port: int = 5556,
        combine_rm_and_critic: bool = True,
        rm_ip: str = "localhost",
        rm_port: int = 5555,
        pad_to_length: Optional[int] = None,
        timeout: int = 300,
    ) -> None:
        self.critic_url = f"http://{critic_ip}:{critic_port}"
        self.rm_url = f"http://{rm_ip}:{rm_port}"
        self.combine_rm_and_critic = combine_rm_and_critic
        self.pad_to_length = pad_to_length
        self.timeout = timeout

        logger.info(
            "RMCriticClient initialized (critic=%s, combine=%s)",
            self.critic_url,
            self.combine_rm_and_critic,
        )

    def infer_rm_critic(
        self,
        rollout_batch: Dict[str, torch.Tensor],
    ) -> RMCriticResult:
        """Send rollout data to the critic/RM server for scoring.

        This is the main inference call during the PPO rollout phase.
        The server returns both reward scores (from the RM) and per-token
        value estimates (from the critic).

        Args:
            rollout_batch: Dictionary containing:
                - response_tokens: (B, S) full token sequences
                - response_lengths: (B,) total sequence lengths

        Returns:
            RMCriticResult with rewards and values tensors.
        """
        tokens = rollout_batch["response_tokens"].cpu().numpy()
        seq_lengths = rollout_batch["response_lengths"].cpu().numpy()
        original_seq_length = tokens.shape[-1]

        # Pad to fixed length if configured
        if self.pad_to_length is not None and tokens.shape[-1] < self.pad_to_length:
            pad_width = self.pad_to_length - tokens.shape[-1]
            tokens = np.pad(tokens, ((0, 0), (0, pad_width)), constant_values=0)

        send_data = {
            "tokens": tokens.tolist(),
            "sequence_lengths": seq_lengths.tolist(),
        }

        # Request inference from critic server
        response = self._post(f"{self.critic_url}/infer", send_data)

        rewards = torch.tensor(response["rewards"], dtype=torch.float32).flatten()
        values = torch.tensor(response["values"], dtype=torch.float32)

        # Trim values to original sequence length - 1 (shifted)
        if values.dim() == 2 and values.shape[-1] >= original_seq_length:
            values = values[:, : original_seq_length - 1]

        return RMCriticResult(rewards=rewards, values=values)

    def train_critic(
        self,
        ppo_rollout_data: Dict[str, torch.Tensor],
    ) -> float:
        """Send rollout data to the critic server for a training update.

        After the actor collects rollout data and computes advantages/returns,
        the critic is updated to better predict future rewards.

        Args:
            ppo_rollout_data: Dictionary containing:
                - response_tokens: (B, S) token sequences
                - returns: (B, T) target returns from GAE
                - values: (B, T) previous value estimates
                - mask: (B, T) response token mask

        Returns:
            Critic training loss (scalar).
        """
        send_data = {
            "tokens": ppo_rollout_data["response_tokens"].cpu().numpy().tolist(),
            "returns": ppo_rollout_data["returns"].cpu().numpy().tolist(),
            "prev_values": ppo_rollout_data["values"].cpu().numpy().tolist(),
            "mask": ppo_rollout_data["mask"].cpu().numpy().tolist(),
        }

        response = self._post(f"{self.critic_url}/train", send_data)
        return response["loss_mean"]

    def save(self) -> None:
        """Trigger a checkpoint save on the critic server."""
        self._post(f"{self.critic_url}/save", {})
        logger.info("Critic server checkpoint saved")

    def _post(self, url: str, data: Dict) -> Dict:
        """Send a POST request and return the JSON response.

        Args:
            url: Target URL.
            data: Request payload.

        Returns:
            Parsed JSON response.

        Raises:
            ConnectionError: If the server is unreachable.
        """
        body = json.dumps(data).encode("utf-8")
        request = Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
        )

        try:
            with urlopen(request, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except URLError as e:
            raise ConnectionError(
                f"Failed to connect to server at {url}: {e}"
            ) from e
