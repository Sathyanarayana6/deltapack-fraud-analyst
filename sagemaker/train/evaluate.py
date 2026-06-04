"""
evaluate.py
Compare base Qwen 2.5 3B vs fine-tuned (base + LoRA adapter) on the
validation set. Measures JSON format adherence, classification accuracy,
and logical consistency.

Runs INSIDE a SageMaker training container (GPU required for inference).
Results are saved to /opt/ml/model/ and auto-uploaded to S3.
"""

# ----------------------------------------------------------------------
# Bootstrap — same pattern as train.py. Install pinned libs compatible
# with the SageMaker PyTorch 2.1 DLC before importing anything.
# ----------------------------------------------------------------------
import subprocess
import sys

PINS = [
    "transformers==4.44.2",
    "peft==0.12.0",
    "trl==0.11.4",
    "bitsandbytes==0.43.3",
    "accelerate==0.34.2",
    "datasets==2.21.0",
    "huggingface_hub==0.25.2",
]


def _bootstrap():
    print("[bootstrap] Installing pinned dependencies")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *PINS])
    print("[bootstrap] Done")


_bootstrap()


# ----------------------------------------------------------------------
# Imports (safe now that correct versions are installed)
# ----------------------------------------------------------------------
import argparse
import json
import os
import tarfile
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--max_samples", type=int, default=100)
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument(
        "--val_dir",
        default=os.environ.get("SM_CHANNEL_VAL", "/opt/ml/input/data/val"),
    )
    p.add_argument(
        "--adapter_dir",
        default=os.environ.get("SM_CHANNEL_MODEL", "/opt/ml/input/data/model"),
    )
    p.add_argument(
        "--output_dir",
        default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"),
    )
    return p.parse_args()


# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------
REQUIRED_KEYS = {"is_fraud", "risk_level", "recommended_action", "rationale"}


def try_parse_json(text):
    """Try to extract a JSON object from model output."""
    text = text.strip()
    # Direct parse
    try:
        return json.loads(text), True
    except json.JSONDecodeError:
        pass
    # Find first { ... last }
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start : end + 1]), True
        except json.JSONDecodeError:
            pass
    return {}, False


def extract_ground_truth(example):
    """Get the ground-truth is_fraud from the assistant message."""
    gt = json.loads(example["messages"][2]["content"])
    return gt["is_fraud"]


def run_inference(model, tokenizer, examples, max_new_tokens):
    """Run greedy inference on examples, return parsed results."""
    results = []
    for i, ex in enumerate(examples):
        # Build prompt: system + user only (no assistant — model generates that)
        messages = [ex["messages"][0], ex["messages"][1]]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

        # Decode only the newly generated tokens
        generated = outputs[0][inputs["input_ids"].shape[1] :]
        response = tokenizer.decode(generated, skip_special_tokens=True)

        parsed, valid_json = try_parse_json(response)

        results.append(
            {
                "index": i,
                "response": response[:500],
                "valid_json": valid_json,
                "parsed": parsed,
                "predicted_fraud": parsed.get("is_fraud", None),
                "has_required_keys": REQUIRED_KEYS.issubset(parsed.keys()),
            }
        )

        if (i + 1) % 10 == 0:
            print(f"  [{i + 1}/{len(examples)}] done")

    return results


def compute_metrics(results, ground_truths):
    """Compute JSON validity, accuracy, and consistency metrics."""
    n = len(results)

    json_valid = sum(1 for r in results if r["valid_json"]) / n
    has_keys = sum(1 for r in results if r["has_required_keys"]) / n

    # Classification accuracy (only where the model produced an is_fraud value)
    correct = 0
    total_classified = 0
    for r, gt in zip(results, ground_truths):
        if r["predicted_fraud"] is not None:
            total_classified += 1
            if bool(r["predicted_fraud"]) == bool(gt):
                correct += 1
    accuracy = correct / total_classified if total_classified > 0 else 0

    # Consistency: does risk_level logically match is_fraud?
    consistent = 0
    total_with_keys = 0
    for r in results:
        if r["valid_json"] and r["has_required_keys"]:
            total_with_keys += 1
            fraud = r["parsed"].get("is_fraud")
            risk = r["parsed"].get("risk_level", "").lower()
            if (fraud and risk == "high") or (not fraud and risk == "low"):
                consistent += 1
    consistency = consistent / total_with_keys if total_with_keys > 0 else 0

    return {
        "json_valid_rate": round(json_valid * 100, 1),
        "has_required_keys_rate": round(has_keys * 100, 1),
        "classification_accuracy": round(accuracy * 100, 1),
        "consistency_rate": round(consistency * 100, 1),
        "total_examples": n,
        "total_classified": total_classified,
    }


def resolve_adapter_path(adapter_dir):
    """Handle both extracted adapter dir and raw model.tar.gz."""
    adapter_path = Path(adapter_dir)

    # Check if SageMaker downloaded a tar.gz we need to extract
    tar_path = adapter_path / "model.tar.gz"
    if tar_path.exists():
        extract_dir = Path("/tmp/adapter_extracted")
        print(f"Extracting {tar_path} -> {extract_dir}")
        extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path) as t:
            t.extractall(extract_dir)
        # The adapter files might be at the root or in a subdirectory
        if (extract_dir / "adapter_config.json").exists():
            return extract_dir
        # Check one level down
        for sub in extract_dir.iterdir():
            if sub.is_dir() and (sub / "adapter_config.json").exists():
                return sub
        return extract_dir

    # Already extracted — adapter_config.json should be present
    if (adapter_path / "adapter_config.json").exists():
        return adapter_path

    # Check subdirectories
    for sub in adapter_path.iterdir():
        if sub.is_dir() and (sub / "adapter_config.json").exists():
            return sub

    print(f"WARNING: adapter_config.json not found in {adapter_path}")
    print(f"Contents: {list(adapter_path.rglob('*'))}")
    return adapter_path


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    args = parse_args()

    # Load validation data
    val_path = str(Path(args.val_dir) / "val.jsonl")
    dataset = load_dataset("json", data_files=val_path, split="train")

    if len(dataset) > args.max_samples:
        dataset = dataset.shuffle(seed=42).select(range(args.max_samples))

    examples = list(dataset)
    ground_truths = [extract_ground_truth(ex) for ex in examples]
    print(f"Evaluating {len(examples)} examples")

    # Load base model (4-bit, same config as training)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading base model (4-bit)...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )

    # ----- BASE MODEL EVALUATION -----
    print("\n" + "=" * 50)
    print("BASE MODEL EVALUATION")
    print("=" * 50)
    base_results = run_inference(model, tokenizer, examples, args.max_new_tokens)
    base_metrics = compute_metrics(base_results, ground_truths)
    print(f"Base metrics: {json.dumps(base_metrics, indent=2)}")

    # ----- LOAD ADAPTER AND EVALUATE FINE-TUNED -----
    adapter_path = resolve_adapter_path(args.adapter_dir)
    print(f"\nLoading LoRA adapter from: {adapter_path}")
    model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()

    print("\n" + "=" * 50)
    print("FINE-TUNED MODEL EVALUATION")
    print("=" * 50)
    ft_results = run_inference(model, tokenizer, examples, args.max_new_tokens)
    ft_metrics = compute_metrics(ft_results, ground_truths)
    print(f"Fine-tuned metrics: {json.dumps(ft_metrics, indent=2)}")

    # ----- COMPARISON -----
    comparison = {
        "base": base_metrics,
        "fine_tuned": ft_metrics,
        "improvement": {
            k: round(ft_metrics[k] - base_metrics[k], 1)
            for k in ["json_valid_rate", "classification_accuracy", "consistency_rate"]
        },
    }

    print(f"\n{'=' * 60}")
    print(f"{'Metric':<30} {'Base':>10} {'Fine-tuned':>12} {'Delta':>8}")
    print(f"{'=' * 60}")
    for k in [
        "json_valid_rate",
        "has_required_keys_rate",
        "classification_accuracy",
        "consistency_rate",
    ]:
        label = k.replace("_", " ").title()
        base_val = base_metrics[k]
        ft_val = ft_metrics[k]
        delta = ft_val - base_val
        print(f"{label:<30} {base_val:>9}% {ft_val:>11}% {delta:>+7.1f}%")
    print(f"{'=' * 60}")

    # ----- SAVE RESULTS -----
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "eval_results.json", "w") as f:
        json.dump(comparison, f, indent=2)

    with open(out / "base_predictions.json", "w") as f:
        json.dump(base_results, f, indent=2, default=str)

    with open(out / "finetuned_predictions.json", "w") as f:
        json.dump(ft_results, f, indent=2, default=str)

    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()