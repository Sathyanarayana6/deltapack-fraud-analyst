"""
merge_adapter.py
Merge the LoRA adapter into the base model to produce a single,
self-contained model in safetensors format.

Required for Bedrock Custom Model Import, which does not accept
separate adapters — the adapter must be merged into the base weights.

Runs inside a SageMaker training container. Output is uploaded to S3
automatically.
"""

# ----------------------------------------------------------------------
# Bootstrap (same pins as train.py / evaluate.py)
# ----------------------------------------------------------------------
import subprocess
import sys

PINS = [
    "transformers==4.44.2",
    "peft==0.12.0",
    "accelerate==0.34.2",
    "huggingface_hub==0.25.2",
]


def _bootstrap():
    print("[bootstrap] Installing pinned dependencies")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *PINS])
    print("[bootstrap] Done")


_bootstrap()

# ----------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------
import argparse
import os
import tarfile
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument(
        "--adapter_dir",
        default=os.environ.get("SM_CHANNEL_MODEL", "/opt/ml/input/data/model"),
    )
    p.add_argument(
        "--output_dir",
        default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"),
    )
    return p.parse_args()


def resolve_adapter_path(adapter_dir):
    """Handle both raw tar.gz and pre-extracted adapter directory."""
    adapter_path = Path(adapter_dir)

    tar_path = adapter_path / "model.tar.gz"
    if tar_path.exists():
        extract_dir = Path("/tmp/adapter_extracted")
        print(f"Extracting {tar_path} -> {extract_dir}")
        extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path) as t:
            t.extractall(extract_dir)
        if (extract_dir / "adapter_config.json").exists():
            return extract_dir
        for sub in extract_dir.iterdir():
            if sub.is_dir() and (sub / "adapter_config.json").exists():
                return sub
        return extract_dir

    if (adapter_path / "adapter_config.json").exists():
        return adapter_path

    for sub in adapter_path.iterdir():
        if sub.is_dir() and (sub / "adapter_config.json").exists():
            return sub

    print(f"WARNING: adapter_config.json not found in {adapter_path}")
    print(f"Contents: {list(adapter_path.rglob('*'))}")
    return adapter_path


def main():
    args = parse_args()

    print(f"Loading tokenizer from {args.model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)

    # Load base model in FULL precision (bf16), NOT 4-bit.
    # Merging needs the real weights — you can't merge into a quantized model.
    print(f"Loading base model in bf16 (full precision for merge)...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    # Load the LoRA adapter on top
    adapter_path = resolve_adapter_path(args.adapter_dir)
    print(f"Loading LoRA adapter from {adapter_path}...")
    model = PeftModel.from_pretrained(model, str(adapter_path))

    # Merge adapter weights into the base model permanently.
    # After this, the model is a regular transformers model with no
    # adapter abstraction — just modified weights.
    print("Merging adapter into base model...")
    model = model.merge_and_unload()

    # Save everything Bedrock Custom Model Import needs:
    #   - model safetensors (the merged weights)
    #   - config.json (architecture description)
    #   - tokenizer files (tokenizer.json, tokenizer_config.json, etc.)
    #   - generation_config.json
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Saving merged model to {out}...")
    model.save_pretrained(out, safe_serialization=True)
    tokenizer.save_pretrained(out)

    # List what we saved (useful for debugging Bedrock import issues)
    files = sorted(out.iterdir())
    print(f"\nSaved {len(files)} files:")
    for f in files:
        size_mb = f.stat().st_size / (1024 * 1024)
        print(f"  {f.name:40s} {size_mb:>8.1f} MB")

    total_mb = sum(f.stat().st_size for f in files) / (1024 * 1024)
    print(f"  {'TOTAL':40s} {total_mb:>8.1f} MB")
    print("\nMerge complete. SageMaker will tar and upload to S3.")


if __name__ == "__main__":
    main()