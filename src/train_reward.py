import argparse
import json
import math
import os
import random
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from datasets import load_dataset
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_scheduler


PAIR_TEMPLATE = "### Instruction:\n{prompt}\n\n### Response:\n{response}"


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


def pick_dtype(device: str) -> torch.dtype:
    if device == "cpu":
        return torch.float32
    return torch.float16


def to_device(batch: Dict[str, torch.Tensor], device: str) -> Dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def evaluate_pair_accuracy(
    model: torch.nn.Module, dataloader: DataLoader, device: str
) -> Dict[str, float]:
    model.eval()
    total = 0
    correct = 0
    losses = []

    with torch.no_grad():
        for raw_batch in dataloader:
            batch = to_device(raw_batch, device)
            chosen = model(
                input_ids=batch["chosen_input_ids"],
                attention_mask=batch["chosen_attention_mask"],
            ).logits.squeeze(-1)
            rejected = model(
                input_ids=batch["rejected_input_ids"],
                attention_mask=batch["rejected_attention_mask"],
            ).logits.squeeze(-1)
            loss = -F.logsigmoid(chosen - rejected).mean()
            losses.append(loss.item())
            correct += (chosen > rejected).sum().item()
            total += chosen.shape[0]

    model.train()
    accuracy = (correct / total) if total > 0 else 0.0
    avg_loss = float(np.mean(losses)) if losses else 0.0
    return {"pair_accuracy": accuracy, "pair_loss": avg_loss}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a reward model for RLHF.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/reward.yaml",
        help="Path to reward model training config.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))

    device = resolve_device(cfg.get("device", "auto"))
    base_model_path = cfg.get("base_model_path", "outputs/sft_model")
    train_file = cfg.get("train_file", "data/preferences_train.jsonl")
    output_dir = cfg.get("output_dir", "outputs/reward_model")
    max_length = int(cfg.get("max_length", 256))
    learning_rate = float(cfg.get("learning_rate", 5e-5))
    num_epochs = int(cfg.get("num_train_epochs", 1))
    batch_size = int(cfg.get("per_device_train_batch_size", 1))
    grad_accum_steps = int(cfg.get("gradient_accumulation_steps", 1))
    warmup_ratio = float(cfg.get("warmup_ratio", 0.03))
    weight_decay = float(cfg.get("weight_decay", 0.0))
    logging_steps = int(cfg.get("logging_steps", 10))

    os.makedirs(output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(base_model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = pick_dtype(device)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model_path,
        num_labels=1,
        torch_dtype=torch_dtype,
        ignore_mismatched_sizes=True,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.to(device)
    model.train()

    raw_dataset = load_dataset("json", data_files=train_file, split="train")
    required_fields = {"prompt", "chosen", "rejected"}
    if not required_fields.issubset(raw_dataset.column_names):
        raise ValueError(f"{train_file} must contain fields: {sorted(required_fields)}")

    def preprocess(row: Dict[str, str]) -> Dict[str, Any]:
        prompt = row["prompt"].strip()
        chosen_text = PAIR_TEMPLATE.format(prompt=prompt, response=row["chosen"].strip())
        rejected_text = PAIR_TEMPLATE.format(prompt=prompt, response=row["rejected"].strip())

        chosen = tokenizer(
            chosen_text,
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )
        rejected = tokenizer(
            rejected_text,
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )
        return {
            "chosen_input_ids": chosen["input_ids"],
            "chosen_attention_mask": chosen["attention_mask"],
            "rejected_input_ids": rejected["input_ids"],
            "rejected_attention_mask": rejected["attention_mask"],
        }

    train_dataset = raw_dataset.map(preprocess, remove_columns=raw_dataset.column_names)
    train_dataset.set_format(
        type="torch",
        columns=[
            "chosen_input_ids",
            "chosen_attention_mask",
            "rejected_input_ids",
            "rejected_attention_mask",
        ],
    )

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    eval_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)

    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    updates_per_epoch = math.ceil(len(train_dataloader) / max(1, grad_accum_steps))
    total_updates = max(1, updates_per_epoch * num_epochs)
    warmup_steps = int(total_updates * warmup_ratio)
    scheduler = get_scheduler(
        name="cosine",
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_updates,
    )

    global_step = 0
    running_loss = 0.0
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(num_epochs):
        for step, raw_batch in enumerate(train_dataloader, start=1):
            batch = to_device(raw_batch, device)
            chosen = model(
                input_ids=batch["chosen_input_ids"],
                attention_mask=batch["chosen_attention_mask"],
            ).logits.squeeze(-1)
            rejected = model(
                input_ids=batch["rejected_input_ids"],
                attention_mask=batch["rejected_attention_mask"],
            ).logits.squeeze(-1)
            loss = -F.logsigmoid(chosen - rejected).mean()
            loss_for_backward = loss / max(1, grad_accum_steps)
            loss_for_backward.backward()
            running_loss += loss.item()

            is_update_step = (step % grad_accum_steps == 0) or (step == len(train_dataloader))
            if is_update_step:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % logging_steps == 0 or global_step == 1:
                    avg_loss = running_loss / logging_steps if logging_steps > 0 else running_loss
                    print(
                        f"[epoch {epoch + 1}/{num_epochs}] "
                        f"update_step={global_step} loss={avg_loss:.4f}"
                    )
                    running_loss = 0.0

    metrics = evaluate_pair_accuracy(model, eval_dataloader, device)
    print(
        "Reward model train-set metrics: "
        f"pair_accuracy={metrics['pair_accuracy']:.3f}, pair_loss={metrics['pair_loss']:.4f}"
    )

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    with open(os.path.join(output_dir, "reward_training_metrics.json"), "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)

    print(f"Reward model training complete. Model saved to: {output_dir}")


if __name__ == "__main__":
    main()
