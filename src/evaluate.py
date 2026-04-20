import argparse
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from peft import AutoPeftModelForCausalLM
except ImportError:
    AutoPeftModelForCausalLM = None


DEFAULT_PROMPTS = [
    "Explain overfitting simply.",
    "Write a polite email declining a meeting.",
    "How should I prepare for an interview?",
    "How can I reduce stress before an exam?",
]

TEMPLATE = "### Instruction:\n{prompt}\n\n### Response:\n"


def resolve_device(device_name: str) -> str:
    requested = (device_name or "auto").lower()
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def read_prompts(path: str) -> List[str]:
    if not path:
        return DEFAULT_PROMPTS
    with open(path, "r", encoding="utf-8") as file:
        prompts = [line.strip() for line in file if line.strip()]
    return prompts or DEFAULT_PROMPTS


def load_model_and_tokenizer(model_id_or_path: str, device: str) -> Tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model_id_or_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        model = AutoModelForCausalLM.from_pretrained(model_id_or_path)
    except OSError:
        if AutoPeftModelForCausalLM is None:
            raise
        model = AutoPeftModelForCausalLM.from_pretrained(model_id_or_path)

    model.to(device)
    model.eval()
    return model, tokenizer


def generate(model: Any, tokenizer: Any, prompt: str, device: str, max_new_tokens: int) -> str:
    formatted_prompt = TEMPLATE.format(prompt=prompt.strip())
    encoded = tokenizer(formatted_prompt, return_tensors="pt")
    encoded = {key: value.to(device) for key, value in encoded.items()}

    with torch.no_grad():
        output_ids = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    decoded = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    if decoded.startswith(formatted_prompt):
        decoded = decoded[len(formatted_prompt) :]
    return decoded.strip()


def shorten(text: str, limit: int = 140) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Base vs SFT vs RLHF outputs.")
    parser.add_argument("--base-model", type=str, default="distilgpt2")
    parser.add_argument("--sft-model", type=str, default="outputs/sft_model")
    parser.add_argument("--rlhf-model", type=str, default="outputs/ppo_model")
    parser.add_argument("--prompts-file", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto", help="cpu | cuda | mps | auto")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--output-file", type=str, default="outputs/eval_report.json")
    args = parser.parse_args()

    device = resolve_device(args.device)
    prompts = read_prompts(args.prompts_file)

    model_specs = [
        ("Base", args.base_model),
        ("SFT", args.sft_model),
        ("RLHF", args.rlhf_model),
    ]

    loaded_models: Dict[str, Tuple[Any, Any]] = {}
    for label, model_ref in model_specs:
        try:
            loaded_models[label] = load_model_and_tokenizer(model_ref, device)
        except Exception as error:  # noqa: BLE001
            print(f"[WARN] Could not load {label} model ({model_ref}): {error}")

    report_rows: List[Dict[str, Any]] = []
    for prompt in prompts:
        row: Dict[str, Any] = {"prompt": prompt}
        print(f"\nPrompt: {prompt}")
        for label, _ in model_specs:
            if label not in loaded_models:
                row[label.lower()] = "[model unavailable]"
                print(f"{label}: [model unavailable]")
                continue
            model, tokenizer = loaded_models[label]
            response = generate(model, tokenizer, prompt, device, args.max_new_tokens)
            row[label.lower()] = response
            print(f"{label}: {shorten(response)}")
        report_rows.append(row)

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "models": {
            "base": args.base_model,
            "sft": args.sft_model,
            "rlhf": args.rlhf_model,
        },
        "results": report_rows,
    }

    with open(args.output_file, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    print(f"\nSaved evaluation report to: {args.output_file}")


if __name__ == "__main__":
    main()
