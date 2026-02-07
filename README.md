# NVIDIA NeMo Aligner: RLHF PPO Training

> A reference implementation of Proximal Policy Optimization (PPO) for Reinforcement Learning from Human Feedback (RLHF), based on NVIDIA's NeMo Aligner framework.

## Overview

### What is this?

This project implements the PPO-based RLHF pipeline for aligning large language models with human preferences. It takes a supervised fine-tuned (SFT) model and iteratively improves it by generating responses, scoring them with a reward model, and updating the policy using the PPO algorithm — the same technique used to align models like ChatGPT and Claude.

### Why use this?

Training a language model on next-token prediction alone does not guarantee helpful, harmless, or honest outputs. RLHF with PPO closes this gap by:

- **Using human preferences as a training signal** via a learned reward model, rather than relying solely on maximum likelihood.
- **Preventing mode collapse** through a KL divergence penalty that keeps the aligned model close to the original SFT model.
- **Enabling fine-grained control** over the alignment process through configurable hyperparameters (KL penalty, clipping range, GAE lambda, etc.).

Without this workflow, practitioners would need to manually wire together distributed actor-critic training, reward model serving, and advantage estimation — a complex and error-prone process.

### When to use this?

Use PPO RLHF when:

- You have a supervised fine-tuned (SFT) model and a trained reward model
- You want maximum control over the alignment process
- You have sufficient compute for a multi-process training setup (actor + critic servers)
- You need to fine-tune alignment behavior beyond what DPO or REINFORCE can provide

**Example use cases:**

- Aligning a chat model to be more helpful and less harmful
- Training a coding assistant to produce safer, more correct code
- Customizing model behavior for domain-specific applications with human feedback
- Research on RLHF algorithms and reward model dynamics

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.1+
- GPU with 16GB+ VRAM (for small models) or multi-GPU setup (for larger models)
- A pretrained SFT model (HuggingFace format or NeMo checkpoint)
- A trained reward model
- Prompt dataset in JSONL format

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-nvidia-nemo-aligner-rlhf-ppo-training.git
cd workflow-nvidia-nemo-aligner-rlhf-ppo-training
pip install -r requirements.txt
```

For model loading support (HuggingFace models):

```bash
pip install transformers
```

### Basic Usage

**Step 1: Prepare prompt data** as a JSONL file:

```json
{"prompt": "Explain quantum computing in simple terms."}
{"prompt": "Write a haiku about machine learning."}
{"prompt": "What are the benefits of exercise?"}
```

**Step 2: Start the critic/reward model server** (in a separate terminal):

```bash
python scripts/serve_ppo_critic.py \
    --config config/default.yaml \
    --reward-model-path <path-to-reward-model>
```

**Step 3: Launch PPO actor training:**

```bash
python scripts/train_ppo_actor.py \
    --config config/default.yaml \
    --override model.restore_path=<path-to-sft-model> \
    --override model.data.train_file=data/train_prompts.jsonl \
    --override model.data.val_file=data/val_prompts.jsonl
```

**Step 4: Evaluate the trained model:**

```bash
python scripts/evaluate.py \
    --model-path <path-to-trained-model> \
    --prompts data/eval_prompts.jsonl \
    --output results.jsonl
```

---

## Project Structure

```
workflow-nvidia-nemo-aligner-rlhf-ppo-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml                # Default training configuration
│   └── experiments/
│       └── small_model.yaml        # Config for small-scale experiments
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py              # RLHFPromptDataset - prompt loading
│   │   └── collate.py              # Batch collation with padding
│   ├── models/
│   │   ├── __init__.py
│   │   ├── actor.py                # PPOActorModel - generation + PPO loss
│   │   └── critic.py               # PPOCriticModel - value estimation
│   ├── training/
│   │   ├── __init__.py
│   │   └── ppo_trainer.py          # PPOTrainer - main training loop
│   ├── serving/
│   │   ├── __init__.py
│   │   ├── critic_server.py        # HTTP server for critic + RM
│   │   └── rm_critic_client.py     # HTTP client for actor → critic
│   └── utils/
│       ├── __init__.py
│       ├── ppo_utils.py            # GAE, KL penalty, reward processing
│       └── config.py               # Configuration loading
├── scripts/
│   ├── train_ppo_actor.py          # Main training entry point
│   ├── serve_ppo_critic.py         # Critic/RM server entry point
│   └── evaluate.py                 # Model evaluation script
└── tests/
    ├── __init__.py
    ├── test_ppo_utils.py           # Tests for PPO math utilities
    └── test_data.py                # Tests for data loading
```

**Why this structure?** PPO RLHF is a multi-process system with distinct concerns: the **actor** (generating and learning), the **critic** (value estimation, served remotely), and **shared utilities** (advantage computation, KL penalty). The structure separates these into `models/`, `serving/`, and `training/` directories, mirroring the NeMo Aligner architecture where actor and critic run as separate processes connected via HTTP.

---

## Configuration

All training parameters are controlled via YAML configuration files. The default config (`config/default.yaml`) provides sensible defaults that can be overridden via CLI.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `trainer.ppo.initial_policy_kl_penalty` | Weight for KL divergence penalty against the reference policy | `0.01` |
| `trainer.ppo.gae_lambda` | GAE lambda for advantage smoothing (0=TD(0), 1=Monte Carlo) | `0.95` |
| `trainer.ppo.discount_factor` | Discount factor gamma for returns | `1.0` |
| `trainer.ppo.normalize_advantages` | Normalize advantages to zero mean / unit variance | `true` |
| `trainer.ppo.critic_warmup_steps` | Number of critic-only training steps before PPO starts | `0` |
| `model.ppo.ratio_eps` | PPO clipping range epsilon | `0.2` |
| `model.ppo.entropy_bonus` | Entropy regularization weight | `0.0` |
| `model.ppo.num_rollout_samples` | Number of samples per rollout batch | `512` |
| `model.generation.sampling.temperature` | Sampling temperature for generation | `1.0` |
| `model.optim.lr` | Actor learning rate | `9.65e-6` |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Prepare Prompt Dataset

Create JSONL files containing only prompts (no responses). The actor generates responses during training:

```json
{"prompt": "Human: What is the capital of France?\n\nAssistant:"}
{"prompt": "Human: Explain photosynthesis.\n\nAssistant:"}
```

The prompt format should match whatever template was used during SFT training.

#### 2. Launch the Critic/RM Server

The critic server runs as a separate process, providing reward scores and value estimates via HTTP:

```bash
python scripts/serve_ppo_critic.py \
    --config config/default.yaml \
    --reward-model-path <reward-model-path> \
    --port 5556
```

The server exposes three endpoints:
- `POST /infer` — Returns rewards and per-token value estimates
- `POST /train` — Updates the critic network
- `POST /save` — Triggers a checkpoint save

#### 3. Launch Actor Training

Once the critic server is running, start the actor training process:

```bash
python scripts/train_ppo_actor.py \
    --config config/default.yaml \
    --override model.restore_path=<sft-model-path> \
    --override model.data.train_file=prompts_train.jsonl \
    --override model.data.val_file=prompts_val.jsonl \
    --override trainer.ppo.max_steps=500
```

#### 4. Monitor Training

Key metrics to watch:
- **rewards** — Should generally increase during training
- **kl_divergence** — Should remain bounded; large KL indicates drift from SFT model
- **actor_loss** — PPO surrogate loss
- **critic_loss** — Value function loss
- **response_length** — Monitor for reward hacking (unnaturally long/short responses)

#### 5. Evaluate Results

```bash
python scripts/evaluate.py \
    --model-path <trained-model-path> \
    --prompts eval_prompts.jsonl \
    --temperature 0.7 \
    --output results.jsonl
```

### Advanced Options

**Use a smaller experiment config:**

```bash
python scripts/train_ppo_actor.py --config config/experiments/small_model.yaml
```

**Override multiple parameters:**

```bash
python scripts/train_ppo_actor.py \
    --config config/default.yaml \
    --override trainer.ppo.initial_policy_kl_penalty=0.02 \
    --override model.ppo.ratio_eps=0.1 \
    --override model.generation.sampling.temperature=0.8
```

---

## Architecture

The PPO RLHF pipeline runs as two processes communicating via HTTP:

```
┌──────────────────────────────┐     HTTP      ┌──────────────────────────────┐
│     Actor Process            │ ◄──────────► │   Critic/RM Server Process   │
│                              │               │                              │
│  ┌────────────────────────┐  │   /infer      │  ┌────────────────────────┐  │
│  │  PPO Actor Model       │──┼──────────────►│  │  Reward Model          │  │
│  │  (generates responses) │  │               │  │  (scores responses)    │  │
│  └────────────────────────┘  │               │  └────────────────────────┘  │
│                              │               │                              │
│  ┌────────────────────────┐  │   /train      │  ┌────────────────────────┐  │
│  │  Reference Policy      │  │──────────────►│  │  Critic Network        │  │
│  │  (KL divergence)       │  │               │  │  (value estimates)     │  │
│  └────────────────────────┘  │               │  └────────────────────────┘  │
│                              │               │                              │
│  ┌────────────────────────┐  │               │                              │
│  │  PPO Trainer           │  │               │                              │
│  │  (GAE + policy update) │  │               │                              │
│  └────────────────────────┘  │               │                              │
└──────────────────────────────┘               └──────────────────────────────┘
```

**Training loop per step:**

1. **Rollout**: Actor generates responses to prompts
2. **Scoring**: Critic server returns rewards + value estimates
3. **GAE**: Compute advantages using Generalized Advantage Estimation
4. **Actor Update**: PPO clipped surrogate loss updates the actor
5. **Critic Update**: Value loss updates the critic via the server

---

## Development

### Running Tests

```bash
python -m pytest tests/ -v
```

Or run tests directly:

```bash
python tests/test_ppo_utils.py
python tests/test_data.py
```

### Code Style

This project follows PEP 8 conventions with type hints on all function signatures.

---

## References

- [NeMo Aligner Repository](https://github.com/NVIDIA/NeMo-Aligner) — Original NVIDIA implementation
- [NeMo Aligner RLHF Guide](https://docs.nvidia.com/nemo-framework/user-guide/latest/modelalignment/rlhf.html) — Official documentation
- [NeMo-Aligner: Scalable Toolkit for Efficient Model Alignment](https://arxiv.org/abs/2405.01481) — NeMo Aligner paper
- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) — Original PPO paper (Schulman et al., 2017)
- [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) — InstructGPT / RLHF paper (Ouyang et al., 2022)

---

## License

This reference implementation is provided for educational purposes. The original NeMo Aligner is licensed under the [Apache License 2.0](https://github.com/NVIDIA/NeMo-Aligner/blob/main/LICENSE).
