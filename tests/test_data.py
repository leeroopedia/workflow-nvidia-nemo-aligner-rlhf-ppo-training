"""Tests for RLHF data loading and collation."""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.data.collate import rlhf_collate_fn
from src.data.dataset import RLHFPromptDataset


class SimpleTokenizer:
    """Minimal tokenizer for testing."""

    def __init__(self):
        self.pad_token_id = 0
        self.eos_token_id = 1

    def encode(self, text: str):
        return [ord(c) for c in text[:50]]

    def decode(self, ids):
        return "".join(chr(i) for i in ids if i > 1)


def _create_temp_jsonl(prompts):
    """Create a temporary JSONL file from a list of prompt strings."""
    tmpfile = tempfile.NamedTemporaryFile(
        mode="w", suffix=".jsonl", delete=False
    )
    for prompt in prompts:
        tmpfile.write(json.dumps({"prompt": prompt}) + "\n")
    tmpfile.close()
    return tmpfile.name


def test_dataset_loading():
    """Dataset should load prompts from a JSONL file."""
    prompts = ["Hello world", "Test prompt", "Another one"]
    path = _create_temp_jsonl(prompts)

    tokenizer = SimpleTokenizer()
    dataset = RLHFPromptDataset(
        file_path=path, tokenizer=tokenizer, max_seq_length=64
    )

    assert len(dataset) == 3

    sample = dataset[0]
    assert "prompt_tokens" in sample
    assert "prompt_length" in sample
    assert sample["prompt_tokens"].shape == (64,)
    assert sample["prompt_length"].item() == len("Hello world")

    Path(path).unlink()


def test_dataset_truncation():
    """Long prompts should be truncated to max_seq_length."""
    prompts = ["x" * 200]
    path = _create_temp_jsonl(prompts)

    tokenizer = SimpleTokenizer()
    dataset = RLHFPromptDataset(
        file_path=path, tokenizer=tokenizer, max_seq_length=32
    )

    sample = dataset[0]
    assert sample["prompt_length"].item() == 32

    Path(path).unlink()


def test_collate_fn():
    """Collate function should batch and pad samples correctly."""
    tokenizer = SimpleTokenizer()

    samples = [
        {
            "prompt_tokens": torch.tensor([10, 20, 30, 0, 0]),
            "prompt_length": torch.tensor(3),
        },
        {
            "prompt_tokens": torch.tensor([40, 50, 60, 70, 0]),
            "prompt_length": torch.tensor(4),
        },
    ]

    batch = rlhf_collate_fn(samples)

    assert batch["prompt_tokens"].shape[0] == 2
    assert batch["prompt_lengths"].shape == (2,)
    assert batch["attention_mask"].shape[0] == 2
    assert batch["position_ids"].shape[0] == 2

    # Trimmed to max prompt length in batch (4)
    assert batch["prompt_tokens"].shape[1] == 4

    # Attention mask should reflect actual prompt lengths
    assert batch["attention_mask"][0].sum().item() == 3
    assert batch["attention_mask"][1].sum().item() == 4


if __name__ == "__main__":
    test_dataset_loading()
    test_dataset_truncation()
    test_collate_fn()
    print("All data tests passed!")
