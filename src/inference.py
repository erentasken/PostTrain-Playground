import argparse
from typing import Any, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from peft import AutoPeftModelForCausalLM
except ImportError:
    AutoPeftModelForCausalLM = None


DEFAULT_TEMPLATE = "### Instruction:\n{prompt}\n\n### Response:\n"


def resolve_device(device_name: str) -> str:
    requested = (device_name or "auto").lower()
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model_and_tokenizer(model_path: str, device: str) -> Tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        model = AutoModelForCausalLM.from_pretrained(model_path)
    except OSError:
        if AutoPeftModelForCausalLM is None:
            raise
        model = AutoPeftModelForCausalLM.from_pretrained(model_path)

    model.to(device)
    model.eval()
    return model, tokenizer


def generate_response(
    model: Any,
    tokenizer: Any,
    prompt: str,
    device: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
    raw_prompt: bool,
) -> str:
    formatted_prompt = prompt if raw_prompt else DEFAULT_TEMPLATE.format(prompt=prompt.strip())
    encoded = tokenizer(formatted_prompt, return_tensors="pt")
    encoded = {key: value.to(device) for key, value in encoded.items()}

    with torch.no_grad():
        output_ids = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            pad_token_id=tokenizer.eos_token_id,
        )

    decoded = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    if decoded.startswith(formatted_prompt):
        decoded = decoded[len(formatted_prompt) :]
    return decoded.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference with a trained AlignLM model.")
    parser.add_argument("--model", type=str, required=True, help="Path or model id.")
    parser.add_argument("--prompt", type=str, default=None, help="Single prompt to run.")
    parser.add_argument("--device", type=str, default="auto", help="cpu | cuda | mps | auto")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument(
        "--raw-prompt",
        action="store_true",
        help="Use prompt as-is without the instruction template.",
    )
    args = parser.parse_args()

    device = resolve_device(args.device)
    model, tokenizer = load_model_and_tokenizer(args.model, device)

    if args.prompt:
        response = generate_response(
            model=model,
            tokenizer=tokenizer,
            prompt=args.prompt,
            device=device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            raw_prompt=args.raw_prompt,
        )
        print(response)
        return

    print("Interactive mode. Type 'exit' to stop.")
    while True:
        prompt = input("\nPrompt> ").strip()
        if not prompt:
            continue
        if prompt.lower() in {"exit", "quit"}:
            break
        response = generate_response(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            device=device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            raw_prompt=args.raw_prompt,
        )
        print(f"\nResponse> {response}")


if __name__ == "__main__":
    main()

