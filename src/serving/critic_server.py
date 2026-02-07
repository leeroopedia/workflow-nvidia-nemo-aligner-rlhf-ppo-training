"""
Critic and Reward Model Server for PPO RLHF.

Provides HTTP-based inference and training endpoints for the critic
(value network) and reward model. In the NeMo Aligner architecture,
the critic server runs as a separate process from the actor, communicating
via PyTriton HTTP. This reference implementation uses a simple socket-based
server for clarity.

Reference: NeMo Aligner's CriticServerTrainer
(nemo_aligner/algorithms/critic_server_trainer.py)
"""

import json
import logging
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)


@dataclass
class CriticServer:
    """HTTP server exposing critic inference, training, and save endpoints.

    In NeMo Aligner, this is implemented via PyTriton with three model
    endpoints (critic_infer, critic_train, critic_save). This reference
    implementation uses a simple HTTP server with JSON payloads.

    The server handles three types of requests:
    1. **Inference**: Given token sequences, return reward scores and value estimates
    2. **Training**: Given rollout data (tokens, returns, prev_values, mask),
       update the critic network
    3. **Save**: Trigger a checkpoint save

    Args:
        infer_fn: Function that takes token arrays and returns (rewards, values).
        train_fn: Function that takes training data and returns loss.
        save_fn: Function that triggers checkpoint saving.
        port: Server port number.
        host: Server hostname.

    Example::

        server = CriticServer(
            infer_fn=my_infer,
            train_fn=my_train,
            save_fn=my_save,
            port=5556,
        )
        server.start()  # Blocks until shutdown
    """

    infer_fn: Callable
    train_fn: Callable
    save_fn: Callable
    port: int = 5556
    host: str = "0.0.0.0"

    _server: Optional[HTTPServer] = field(default=None, init=False, repr=False)
    _thread: Optional[threading.Thread] = field(default=None, init=False, repr=False)

    def start(self, background: bool = False) -> None:
        """Start the critic server.

        Args:
            background: If True, run in a background thread and return
                immediately. If False, block until shutdown.
        """
        server_self = self

        class RequestHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                content_length = int(self.headers["Content-Length"])
                body = self.rfile.read(content_length)
                request = json.loads(body)

                if self.path == "/infer":
                    result = server_self._handle_infer(request)
                elif self.path == "/train":
                    result = server_self._handle_train(request)
                elif self.path == "/save":
                    result = server_self._handle_save(request)
                else:
                    self.send_error(404, f"Unknown endpoint: {self.path}")
                    return

                response = json.dumps(result, default=_numpy_to_list)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(response.encode())

            def log_message(self, format: str, *args: Any) -> None:
                logger.debug("CriticServer: %s", format % args)

        self._server = HTTPServer((self.host, self.port), RequestHandler)
        logger.info("Critic server starting on %s:%d", self.host, self.port)

        if background:
            self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
            self._thread.start()
            logger.info("Critic server running in background")
        else:
            self._server.serve_forever()

    def shutdown(self) -> None:
        """Stop the critic server."""
        if self._server is not None:
            self._server.shutdown()
            logger.info("Critic server stopped")

    def _handle_infer(self, request: Dict) -> Dict:
        """Handle an inference request.

        Expected request keys: tokens (list), sequence_lengths (list).
        Returns: rewards (list), values (list).
        """
        tokens = np.array(request["tokens"], dtype=np.int64)
        seq_lengths = np.array(request.get("sequence_lengths", []), dtype=np.int64)

        rewards, values = self.infer_fn(tokens, seq_lengths)

        return {
            "rewards": rewards.tolist() if isinstance(rewards, np.ndarray) else rewards,
            "values": values.tolist() if isinstance(values, np.ndarray) else values,
        }

    def _handle_train(self, request: Dict) -> Dict:
        """Handle a training request.

        Expected request keys: tokens, returns, prev_values, mask.
        Returns: loss_mean (float).
        """
        train_data = {
            "tokens": np.array(request["tokens"], dtype=np.int64),
            "returns": np.array(request["returns"], dtype=np.float32),
            "prev_values": np.array(request["prev_values"], dtype=np.float32),
            "mask": np.array(request["mask"], dtype=np.float32),
        }

        loss = self.train_fn(train_data)

        return {"loss_mean": float(loss)}

    def _handle_save(self, request: Dict) -> Dict:
        """Handle a save/checkpoint request."""
        self.save_fn()
        return {"status": "saved"}


def _numpy_to_list(obj: Any) -> Any:
    """JSON serialization helper for numpy arrays."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
