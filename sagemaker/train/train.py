"""
train.py
QLoRA fine-tune of an open instruction model (default: Qwen 2.5 3B) on the
fraud-analyst dataset.

Runs inside a SageMaker HuggingFace DLC (PyTorch 2.1, CUDA 12.1).
Hyperparameters arrive as command-line flags from the launcher.
"""

# ----------------------------------------------------------------------
# Bootstrap dependencies BEFORE any third-party imports.
# Versions are pinned to ones compatible with the SageMaker PyTorch 2.1
# DLC. bitsandbytes >= 0.44 dropped support for PyTorch < 2.2, which is
# why we pin to 0.43.x here -- the modern version simply won't find CUDA
# on this container.
# ----------------------------------------------------------------------
import subprocess
import sys
from pathlib import Path


PINS = [
    "transformers==4.44.2",
    "peft==0.12.0",
    "trl==0.11.4",
    "bitsandbytes==0.43.3",
    "accelerate==0.34.2",
    "datasets==2.21.0",
    "wandb==0.18.7",
    "huggingface_hub==0.25.2",
]


def _bootstrap_dependencies():
    print("[bootstrap] Installing pinned dependencies (PyTorch 2.1 compatible)")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", *PINS]
    )
    print("[bootstrap] Done. Key versions:")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "show",
         "transformers", "peft", "trl", "bitsandbytes", "accelerate"]
    )


_bootstrap_dependencies()


# ----------------------------------------------------------------------
# CUDA diagnostics -- print before importing bitsandbytes so any
# environment issue shows up clearly instead of as a cryptic import.
# ----------------------------------------------------------------------
import torch
print(f"[cuda] torch={torch.__version__} cuda_available={torch.cuda.is_available()} "
      f"cuda_version={torch.version.cuda} device_count={torch.cuda.device_count()}")
if torch.cuda.is_available():
    print(f"[cuda] device_0={torch.cuda.get_device_name(0)}")


# ----------------------------------------------------------------------
# Now safe to import everything else.
# ----------------------------------------------------------------------
import argparse
import os

from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--per_device_train_batch_size", type=int, default=2)
    p.add_argument("--gradient_accumulation_steps", type=int, default=8)
    p.add_argument("--learning_rate", type=float, default=2e-4)
    p.add_argument("--max_seq_length", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--train_dir", default=os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
    p.add_argument("--val_dir",   default=os.environ.get("SM_CHANNEL_VAL",   "/opt/ml/input/data/val"))
    p.add_argument("--output_dir", default=os.environ.get("SM_MODEL_DIR",    "/opt/ml/model"))
    return p.parse_args()


def main():
    args = parse_args()
    print(f"Training model: {args.model_id}")
    print(f"Train dir: {args.train_dir} | Val dir: {args.val_dir} | Out: {args.output_dir}")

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

    print("Loading 4-bit quantized base model...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )

    train_path = str(Path(args.train_dir) / "train.jsonl")
    val_path   = str(Path(args.val_dir)   / "val.jsonl")
    train_ds = load_dataset("json", data_files=train_path, split="train")
    val_ds   = load_dataset("json", data_files=val_path,   split="train")
    print(f"Train rows: {len(train_ds)} | Val rows: {len(val_ds)}")

    report_to = ["wandb"] if os.environ.get("WANDB_API_KEY") else "none"

    sft_cfg = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        max_seq_length=args.max_seq_length,
        report_to=report_to,
        seed=args.seed,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        peft_config=lora_cfg,
        tokenizer=tokenizer,
    )

    print("Starting training...")
    trainer.train()

    print("Training finished. Saving adapter + tokenizer...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved to {args.output_dir} (SageMaker will tar this and upload to S3).")


if __name__ == "__main__":
    main()