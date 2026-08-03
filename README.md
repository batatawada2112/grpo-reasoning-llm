# GRPO Reasoning LLM

Implementation of Group Relative Policy Optimization (GRPO) for improving mathematical reasoning in large language models using MLX and LoRA on Apple Silicon.

## Overview

This project implements an end-to-end reinforcement learning pipeline for reasoning language models. The implementation includes:

- LoRA-based parameter-efficient fine-tuning
- GRPO training with custom verifiable reward functions
- Automatic evaluation on GSM8K
- Scaling experiments on Qwen2.5 0.5B and 1.5B models
- Training and inference using Apple's MLX framework

The objective is to investigate whether reinforcement learning improves mathematical reasoning performance while remaining computationally feasible on consumer Apple Silicon hardware.

---

## Features

- GRPO implementation for reasoning LLMs
- Custom reward functions for correctness and output formatting
- LoRA fine-tuning
- Evaluation pipeline for GSM8K
- Support for multiple Qwen2.5 model sizes
- Reproducible training configurations

---

## Repository Structure

```
.
├── config.yaml
├── requirements.txt
├── runs
│   ├── grpo_data
│   ├── results
│   └── sft_data
└── src
    ├── data.py
    ├── eval.py
    ├── grpo.py
    ├── grpo_rewards.py
    ├── rewards.py
    └── sft.py
```

---

## Method

The training pipeline consists of four stages:

1. Prepare GSM8K training and validation data.
2. Fine-tune the base model using LoRA.
3. Optimize the model using Group Relative Policy Optimization with custom reward functions.
4. Evaluate the trained model on a held-out test set.

The reward function combines:

- Correctness reward
- Output format reward
- Integer answer reward

The evaluation pipeline reports:

- Exact-match accuracy
- Output format adherence
- Mean response length
- Median response length

---

## Experimental Results

| Model | Base Accuracy | GRPO Accuracy | Improvement |
|--------|--------------:|--------------:|------------:|
| Qwen2.5-0.5B | 44.5% | 47.0% | +2.5 percentage points |
| Qwen2.5-1.5B | 60.5% | 63.8% | +3.3 percentage points |

These experiments demonstrate consistent improvements in GSM8K mathematical reasoning after GRPO fine-tuning across two model scales.

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

---

## Training

Supervised fine-tuning:

```bash
mlx_lm_lora.train \
    --config runs/sft_lora_config.yaml
```

GRPO fine-tuning:

```bash
mlx_lm_lora.train \
    --config runs/grpo_tiny_config.yaml \
    --train-mode grpo
```

---

## Evaluation

```bash
python -m src.eval \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --adapter runs/grpo_1_5b_20/adapters \
    --split test \
    --limit 200
```

---

## Future Work

- Compare GRPO with PPO-based fine-tuning
- Evaluate on additional reasoning benchmarks
- Investigate larger reward models
- Extend the framework to financial reasoning tasks
- Explore different reward shaping strategies

---

## References

- DeepSeek-R1
- Group Relative Policy Optimization (GRPO)
- Qwen2.5
- Apple MLX
- GSM8K
