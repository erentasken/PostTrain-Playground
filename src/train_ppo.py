import argparse
import json
import os
import random
from typing import Any, Dict, List

import numpy as np
import torch
import yaml
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from trl import AutoModelForCausalLMWithValueHead, PPOConfig, PPOTrainer, create_reference_model


PROMPT_TEMPLATE = "### Instruction:\n{prompt}\n\n### Response:\n"


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_name: str) -> str:
    requested = (device_name or "auto").lower()
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_prompts(path: str) -> List[str]:
    prompts: List[str] = []
    if path.endswith(".jsonl"):
        with open(path, "r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                prompt = str(row.get("prompt", "")).strip()
                if prompt:
                    prompts.append(prompt)
    else:
        with open(path, "r", encoding="utf-8") as file:
            prompts = [line.strip() for line in file if line.strip()]
    if not prompts:
        raise ValueError(f"No prompts found in {path}")
    return prompts


def build_ppo_config(cfg: Dict[str, Any], sft_model_path: str) -> PPOConfig:
    return PPOConfig(
        model_name=sft_model_path,
        learning_rate=float(cfg.get("learning_rate", 1e-5)),
        batch_size=int(cfg.get("batch_size", 1)),
        mini_batch_size=int(cfg.get("mini_batch_size", 1)),
        gradient_accumulation_steps=int(cfg.get("gradient_accumulation_steps", 1)),
        target_kl=float(cfg.get("target_kl", 0.1)),
        cliprange=float(cfg.get("cliprange", 0.2)),
        seed=int(cfg.get("seed", 42)),
        log_with=None,
        tracker_project_name="alignlm-rlhf",
    )


def ensure_list_of_tensors(tensors: Any) -> List[torch.Tensor]:
    if isinstance(tensors, torch.Tensor):
        return [row for row in tensors]
    if isinstance(tensors, list):
        return tensors
    raise TypeError(f"Unsupported tensor container type: {type(tensors)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PPO RLHF training from SFT + reward model.")
    parser.add_argument("--config", type=str, default="configs/ppo.yaml", help="Path to PPO config.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))

    sft_model_path = cfg.get("sft_model_path", "outputs/sft_model")
    reward_model_path = cfg.get("reward_model_path", "outputs/reward_model")
    prompts_file = cfg.get("prompts_file", "data/rlhf_prompts.jsonl")
    output_dir = cfg.get("output_dir", "outputs/ppo_model")
    max_prompt_length = int(cfg.get("max_prompt_length", 128))
    max_new_tokens = int(cfg.get("max_new_tokens", 64))
    num_ppo_steps = int(cfg.get("num_ppo_steps", 20))
    logging_steps = int(cfg.get("logging_steps", 1))
    device_name = resolve_device(cfg.get("device", "auto"))

    if not os.path.exists(sft_model_path):
        raise FileNotFoundError(
            f"SFT model path not found: {sft_model_path}. Run train_sft.py first or update config."
        )
    if not os.path.exists(reward_model_path):
        raise FileNotFoundError(
            f"Reward model path not found: {reward_model_path}. "
            "Run train_reward.py first or update config."
        )

    os.makedirs(output_dir, exist_ok=True)
    prompts = load_prompts(prompts_file)

    tokenizer = AutoTokenizer.from_pretrained(sft_model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    policy_model = AutoModelForCausalLMWithValueHead.from_pretrained(sft_model_path)
    ref_model = create_reference_model(policy_model)

    reward_model = AutoModelForSequenceClassification.from_pretrained(reward_model_path)
    reward_model.eval()
    reward_model.to(device_name)

    ppo_config = build_ppo_config(cfg, sft_model_path)
    ppo_trainer = PPOTrainer(
        config=ppo_config,
        model=policy_model,
        ref_model=ref_model,
        tokenizer=tokenizer,
    )
    trainer_device = getattr(getattr(ppo_trainer, "accelerator", None), "device", torch.device(device_name))

    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": True,
        "top_k": 0,
        "top_p": 1.0,
        "temperature": 1.0,
        "pad_token_id": tokenizer.eos_token_id,
        "return_prompt": False,
    }

    reward_history: List[float] = []

    for step in range(1, num_ppo_steps + 1):
        batch_prompts = random.sample(prompts, k=min(int(cfg.get("batch_size", 1)), len(prompts)))
        query_texts = [PROMPT_TEMPLATE.format(prompt=prompt) for prompt in batch_prompts]

        query_tensors = [
            tokenizer(
                query_text,
                truncation=True,
                max_length=max_prompt_length,
                return_tensors="pt",
            )["input_ids"].squeeze(0).to(trainer_device)
            for query_text in query_texts
        ]

        response_tensors = ppo_trainer.generate(query_tensors, **generation_kwargs)
        response_tensors = ensure_list_of_tensors(response_tensors)

        reward_texts = []
        for query_tensor, response_tensor in zip(query_tensors, response_tensors):
            full_ids = torch.cat([query_tensor, response_tensor], dim=0)
            reward_texts.append(tokenizer.decode(full_ids, skip_special_tokens=True))

        reward_inputs = tokenizer(
            reward_texts,
            truncation=True,
            max_length=max_prompt_length + max_new_tokens,
            padding=True,
            return_tensors="pt",
        )
        reward_inputs = {key: value.to(device_name) for key, value in reward_inputs.items()}
        with torch.no_grad():
            reward_scores = reward_model(**reward_inputs).logits.squeeze(-1)

        rewards = [score.detach().to(trainer_device) for score in reward_scores]
        step_stats = ppo_trainer.step(query_tensors, response_tensors, rewards)
        _ = step_stats

        mean_reward = reward_scores.mean().item()
        reward_history.append(mean_reward)

        if step % logging_steps == 0 or step == 1:
            print(f"[ppo step {step}/{num_ppo_steps}] mean_reward={mean_reward:.4f}")

    trained_model = getattr(ppo_trainer, "model", policy_model)
    if hasattr(trained_model, "pretrained_model"):
        trained_model.pretrained_model.save_pretrained(output_dir)
    else:
        trained_model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    metrics = {
        "num_ppo_steps": num_ppo_steps,
        "mean_reward": float(np.mean(reward_history)) if reward_history else 0.0,
        "max_reward": float(np.max(reward_history)) if reward_history else 0.0,
        "min_reward": float(np.min(reward_history)) if reward_history else 0.0,
    }
    with open(os.path.join(output_dir, "ppo_training_metrics.json"), "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)

    print(f"PPO RLHF training complete. Model saved to: {output_dir}")


if __name__ == "__main__":
    main()
