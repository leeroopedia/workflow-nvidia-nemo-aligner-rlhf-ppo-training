#!/usr/bin/env python3
"""
Evaluate an RLHF-aligned model by generating responses to prompts.

Loads a trained actor checkpoint and generates responses to prompts
from a JSONL file, useful for qualitative evaluation of the aligned model.

Usage:
    python scripts/evaluate.py --model-path ./checkpoints/actor_final \\
        --prompts data/eval_prompts.jsonl \\
        --output results.jsonl

    python scripts/evaluate.py --model-path gpt2 \\
        --prompts data/eval_prompts.jsonl \\
        --temperature 0.7 --top-p 0.9
"""

import argparse
import json
import logging
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import torch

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
        "--model-path",
        type=str,
        required=True,
        help="Path to the trained model (HuggingFace model ID or local path)",
    )
    parser.add_argument(
        "--prompts",
        type=str,
        required=True,
        help="Path to a JSONL file with evaluation prompts",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save generated responses (JSONL format)",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Maximum generation length",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Nucleus sampling threshold",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=0,
        help="Top-k sampling (0 = disabled)",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Number of prompts to evaluate (default: all)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    # Load model and tokenizer
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info("Loading model from: %s", args.model_path)
        tokenizer = AutoTokenizer.from_pretrained(args.model_path)
        model = AutoModelForCausalLM.from_pretrained(args.model_path)

        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        model = model.to(device)
        model.eval()
    except ImportError:
        logger.error("transformers package required. Install with: pip install transformers")
        sys.exit(1)

    # Load prompts
    prompts_path = Path(args.prompts)
    if not prompts_path.exists():
        logger.error("Prompts file not found: %s", prompts_path)
        sys.exit(1)

    prompts = []
    with open(prompts_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                record = json.loads(line)
                prompts.append(record.get("prompt", line))

    if args.num_samples is not None:
        prompts = prompts[: args.num_samples]

    logger.info("Evaluating %d prompts", len(prompts))

    # Generate responses
    results = []
    for i, prompt in enumerate(prompts):
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_length,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k if args.top_k > 0 else None,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
            )

        response = tokenizer.decode(
            output_ids[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )

        results.append({
            "prompt": prompt,
            "response": response,
        })

        logger.info(
            "\n--- Sample %d/%d ---\nPrompt: %s\nResponse: %s\n",
            i + 1,
            len(prompts),
            prompt[:100],
            response[:200],
        )

    # Save results
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            for result in results:
                f.write(json.dumps(result) + "\n")
        logger.info("Results saved to %s", output_path)

    logger.info("Evaluation completed: %d prompts processed", len(results))


if __name__ == "__main__":
    main()
