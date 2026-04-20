import argparse
import inspect
import os
import random
from typing import Any, Dict, List

import numpy as np
import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    default_data_collator,
)


DEFAULT_PROMPT_TEMPLATE = "### Instruction:\n{prompt}\n\n### Response:\n{response}"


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


def infer_lora_targets(model_name: str, configured_targets: List[str]) -> List[str]:
    if configured_targets:
        return configured_targets

    name = model_name.lower()
    if "gpt2" in name:
        return ["c_attn", "c_proj"]
    if "llama" in name or "mistral" in name or "qwen" in name:
        return ["q_proj", "k_proj", "v_proj", "o_proj"]
    if "phi" in name:
        return ["q_proj", "k_proj", "v_proj", "dense"]

    raise ValueError(
        "Could not infer LoRA target modules for this model. Set lora.target_modules in the config."
    )


def maybe_apply_lora(model: torch.nn.Module, cfg: Dict[str, Any], model_name: str) -> torch.nn.Module:
    lora_cfg = cfg.get("lora", {})
    if not lora_cfg.get("enabled", False):
        return model

    target_modules = infer_lora_targets(model_name, lora_cfg.get("target_modules", []))
    peft_cfg = LoraConfig(
        r=int(lora_cfg.get("r", 8)),
        lora_alpha=int(lora_cfg.get("alpha", 16)),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=target_modules,
    )
    lora_model = get_peft_model(model, peft_cfg)
    lora_model.print_trainable_parameters()
    return lora_model


def build_training_args(cfg: Dict[str, Any], output_dir: str, device: str) -> TrainingArguments:
    kwargs = {
        "output_dir": output_dir,
        "per_device_train_batch_size": int(cfg.get("per_device_train_batch_size", 1)),
        "gradient_accumulation_steps": int(cfg.get("gradient_accumulation_steps", 1)),
        "learning_rate": float(cfg.get("learning_rate", 2e-4)),
        "num_train_epochs": float(cfg.get("num_train_epochs", 1)),
        "logging_steps": int(cfg.get("logging_steps", 10)),
        "save_strategy": cfg.get("save_strategy", "epoch"),
        "report_to": [],
        "optim": cfg.get("optim", "adamw_torch"),
        "lr_scheduler_type": cfg.get("lr_scheduler_type", "cosine"),
        "warmup_ratio": float(cfg.get("warmup_ratio", 0.03)),
        "weight_decay": float(cfg.get("weight_decay", 0.0)),
        "remove_unused_columns": False,
        "seed": int(cfg.get("seed", 42)),
    }

    if cfg.get("gradient_checkpointing", False):
        kwargs["gradient_checkpointing"] = True

    signature = inspect.signature(TrainingArguments.__init__).parameters
    if device == "cpu":
        if "use_cpu" in signature:
            kwargs["use_cpu"] = True
        if "no_cuda" in signature:
            kwargs["no_cuda"] = True

    filtered_kwargs = {key: value for key, value in kwargs.items() if key in signature}
    return TrainingArguments(**filtered_kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SFT model for AlignLM Lab.")
    parser.add_argument("--config", type=str, default="configs/sft.yaml", help="Path to SFT config.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))

    device = resolve_device(cfg.get("device", "auto"))
    model_name = cfg.get("model_name", "distilgpt2")
    train_file = cfg.get("train_file", "data/sft_train.jsonl")
    output_dir = cfg.get("output_dir", "outputs/sft_model")
    max_length = int(cfg.get("max_length", 256))
    prompt_template = cfg.get("prompt_template", DEFAULT_PROMPT_TEMPLATE)

    os.makedirs(output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = pick_dtype(device)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype)
    model.to(device)

    if cfg.get("gradient_checkpointing", False):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    model = maybe_apply_lora(model, cfg, model_name)

    raw_dataset = load_dataset("json", data_files=train_file, split="train")
    required_fields = {"prompt", "response"}
    if not required_fields.issubset(raw_dataset.column_names):
        raise ValueError(f"{train_file} must contain fields: {sorted(required_fields)}")

    def tokenize_row(row: Dict[str, str]) -> Dict[str, Any]:
        text = prompt_template.format(prompt=row["prompt"].strip(), response=row["response"].strip())
        tokenized = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )
        labels = tokenized["input_ids"][:]
        if tokenizer.pad_token_id is not None:
            labels = [token if token != tokenizer.pad_token_id else -100 for token in labels]
        tokenized["labels"] = labels
        return tokenized

    train_dataset = raw_dataset.map(tokenize_row, remove_columns=raw_dataset.column_names)
    training_args = build_training_args(cfg, output_dir, device)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=default_data_collator,
    )
    trainer.train()
    trainer.save_state()

    trained_model = trainer.model
    if isinstance(trained_model, PeftModel):
        adapter_dir = os.path.join(output_dir, "adapter")
        trained_model.save_pretrained(adapter_dir)
        merged_model = trained_model.merge_and_unload()
        merged_model.save_pretrained(output_dir)
    else:
        trained_model.save_pretrained(output_dir)

    tokenizer.save_pretrained(output_dir)
    print(f"SFT training complete. Model saved to: {output_dir}")


if __name__ == "__main__":
    main()

