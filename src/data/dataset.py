"""
RLHF Prompt Dataset for PPO training.

Loads prompt-only JSONL files for the rollout phase of PPO training.
During training, the actor model generates responses to these prompts,
and the reward model scores the generated responses.

Reference: NeMo Aligner's RLHFDataset and build_train_valid_test_rlhf_datasets
(nemo_aligner/data/nlp/builders.py)
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class RLHFPromptDataset(Dataset):
    """Dataset that loads prompts for RLHF PPO training.

    Each sample is a prompt string that the actor model will generate
    a response to during the rollout phase. Prompts are tokenized
    and padded to a fixed sequence length.

    Args:
        file_path: Path to a JSONL file with prompt data.
        tokenizer: Tokenizer with encode/decode methods.
        max_seq_length: Maximum sequence length for tokenized prompts.
        prompt_key: JSON key containing the prompt text.

    Example JSONL format::

        {"prompt": "Explain the theory of relativity in simple terms."}
        {"prompt": "Write a Python function to sort a list."}
    """

    def __init__(
        self,
        file_path: str,
        tokenizer: Any,
        max_seq_length: int = 4096,
        prompt_key: str = "prompt",
    ) -> None:
        self.file_path = Path(file_path)
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.prompt_key = prompt_key

        self.prompts: List[str] = []
        self._load_data()

        logger.info(
            "Loaded %d prompts from %s (max_seq_length=%d)",
            len(self.prompts),
            self.file_path,
            self.max_seq_length,
        )

    def _load_data(self) -> None:
        """Load prompts from a JSONL file."""
        if not self.file_path.exists():
            raise FileNotFoundError(f"Data file not found: {self.file_path}")

        with open(self.file_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    logger.warning("Skipping malformed JSON at line %d", line_num)
                    continue

                if self.prompt_key not in record:
                    logger.warning(
                        "Missing key '%s' at line %d, skipping",
                        self.prompt_key,
                        line_num,
                    )
                    continue

                self.prompts.append(record[self.prompt_key])

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Return tokenized and padded prompt.

        Returns:
            Dictionary with:
                - prompt_tokens: (S,) tokenized prompt, padded to max_seq_length
                - prompt_length: scalar, actual length before padding
        """
        prompt_text = self.prompts[idx]
        token_ids = self.tokenizer.encode(prompt_text)

        # Truncate if necessary
        if len(token_ids) > self.max_seq_length:
            token_ids = token_ids[: self.max_seq_length]

        prompt_length = len(token_ids)

        # Pad to max_seq_length
        padding_length = self.max_seq_length - prompt_length
        padded_ids = token_ids + [self.tokenizer.pad_token_id] * padding_length

        return {
            "prompt_tokens": torch.tensor(padded_ids, dtype=torch.long),
            "prompt_length": torch.tensor(prompt_length, dtype=torch.long),
        }


def build_rlhf_datasets(
    train_file: Optional[str],
    val_file: Optional[str],
    tokenizer: Any,
    max_seq_length: int = 4096,
) -> Tuple[Optional[RLHFPromptDataset], Optional[RLHFPromptDataset]]:
    """Build train and validation RLHF prompt datasets.

    This mirrors NeMo Aligner's build_train_valid_test_rlhf_datasets, which
    creates RLHFDataset instances for each data split.

    Args:
        train_file: Path to training prompts JSONL file.
        val_file: Path to validation prompts JSONL file.
        tokenizer: Tokenizer instance.
        max_seq_length: Maximum prompt sequence length.

    Returns:
        Tuple of (train_dataset, val_dataset). Either may be None if
        the corresponding file path is not provided.
    """
    train_dataset = None
    val_dataset = None

    if train_file:
        train_dataset = RLHFPromptDataset(
            file_path=train_file,
            tokenizer=tokenizer,
            max_seq_length=max_seq_length,
        )
        logger.info("Built training dataset with %d samples", len(train_dataset))

    if val_file:
        val_dataset = RLHFPromptDataset(
            file_path=val_file,
            tokenizer=tokenizer,
            max_seq_length=max_seq_length,
        )
        logger.info("Built validation dataset with %d samples", len(val_dataset))

    return train_dataset, val_dataset
