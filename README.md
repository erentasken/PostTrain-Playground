# PromptAlign Lab

Tiny, CPU-friendly RLHF playground for learning post-training in practice.

```text
Base Model -> SFT -> Preference Data -> Reward Model -> PPO (RLHF)
```

Designed to run on a laptop CPU, including AMD Ryzen 5 4600H.

## Scope

This repository is intentionally a small-scale prototype for learning and experimentation.
It is designed to run locally, including CPU-only environments, rather than production-scale training infrastructure.

## Why This Project

- Learn SFT in a small, runnable setup
- Train a reward model from preference pairs
- Run PPO-based RLHF without large-cluster complexity
- Compare behavior across Base, SFT, and RLHF models

## Project Layout

- `src/train_sft.py`
- `src/train_reward.py`
- `src/train_ppo.py`
- `src/inference.py`
- `src/evaluate.py`
- `configs/sft.yaml`
- `configs/reward.yaml`
- `configs/ppo.yaml`
- `data/sft_train.jsonl`
- `data/preferences_train.jsonl`
- `data/rlhf_prompts.jsonl`

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Training Flow

1) Train SFT model

```bash
python src/train_sft.py --config configs/sft.yaml
```

2) Train reward model

```bash
python src/train_reward.py --config configs/reward.yaml
```

3) Run PPO RLHF

```bash
python src/train_ppo.py --config configs/ppo.yaml
```

Outputs:

- `outputs/sft_model/`
- `outputs/reward_model/`
- `outputs/ppo_model/`

## Practical Testing

1) Quick single-prompt inference

```bash
python src/inference.py --model outputs/ppo_model --prompt "How should I prepare for an interview?"
```

2) Interactive mode

```bash
python src/inference.py --model outputs/ppo_model
```

3) Side-by-side evaluation

```bash
python src/evaluate.py \
  --base-model distilgpt2 \
  --sft-model outputs/sft_model \
  --rlhf-model outputs/ppo_model
```

Evaluation report is saved to `outputs/eval_report.json`.

## CPU Notes (AMD 4600H)

- Config defaults use `device: cpu`.
- Base model is small (`distilgpt2`) for easier local training.
- If training is slow, reduce:
  - `num_train_epochs`
  - `num_ppo_steps`
  - `max_length`
  - dataset size

## Dataset Formats

SFT row (`data/sft_train.jsonl`):

```json
{"prompt":"Explain recursion simply.","response":"Recursion is when a function calls itself on smaller subproblems until a base case stops it."}
```

Preference row (`data/preferences_train.jsonl`):

```json
{"prompt":"How to handle stress?","chosen":"Try deep breathing, a short walk, and a simple plan.","rejected":"Ignore it."}
```

PPO prompt row (`data/rlhf_prompts.jsonl`):

```json
{"prompt":"How should I prepare for a technical interview?"}
```
