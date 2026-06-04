"""
launch_training.py
Submit the QLoRA training job to SageMaker.

Run from project root with venv active:
    python scripts/launch_training.py

Reads secrets and config from .env. The actual training happens on a
SageMaker GPU instance for ~1-2 hours, then the instance auto-terminates.
"""

import os
import time

import boto3
import sagemaker
from dotenv import load_dotenv
from sagemaker.huggingface import HuggingFace

# ----------------------------------------------------------------------
# Config — most of these come from .env so secrets stay out of git.
# ----------------------------------------------------------------------
load_dotenv()

ROLE_ARN  = os.environ["SAGEMAKER_ROLE_ARN"]
BUCKET    = os.environ.get("S3_BUCKET", "sagemaker-deltapack-fraud-sathya-2026")
REGION    = os.environ.get("AWS_REGION", "us-east-1")
HF_TOKEN  = os.environ["HF_TOKEN"]
WANDB_KEY = os.environ.get("WANDB_API_KEY", "")

JOB_NAME  = f"deltapack-llama32-{int(time.time())}"
INSTANCE  = "ml.g5.xlarge"          # 1x A10G 24GB, ~$1.21/hr on-demand
USE_SPOT  = False                    # ~60-70% cheaper, can be interrupted
MAX_RUN   = 60 * 60 * 4             # hard cap: kill the job after 4 hours
MAX_WAIT  = 60 * 60 * 8             # spot total: queue + run, must be >= MAX_RUN

# Hyperparameters passed to train.py as command-line flags.
HP = {
    "model_id": "Qwen/Qwen2.5-3B-Instruct",
    "epochs": 3,
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 8,
    "learning_rate": 2e-4,
    "lora_r": 16,
    "lora_alpha": 32,
    "max_seq_length": 1024,
}

# ----------------------------------------------------------------------
# Session + data upload
# ----------------------------------------------------------------------
boto_sess = boto3.Session(region_name=REGION)
sm_sess   = sagemaker.Session(boto_sess)

print(f"Uploading train/val JSONL to s3://{BUCKET}/data/{JOB_NAME}/ ...")
train_s3 = sm_sess.upload_data(
    "data/train.jsonl", bucket=BUCKET, key_prefix=f"data/{JOB_NAME}/train"
)
val_s3 = sm_sess.upload_data(
    "data/val.jsonl",   bucket=BUCKET, key_prefix=f"data/{JOB_NAME}/val"
)
print(f"  train: {train_s3}")
print(f"  val:   {val_s3}")

# ----------------------------------------------------------------------
# Environment variables passed through to the training container.
# HF_TOKEN lets the container pull gated Llama weights.
# WANDB_API_KEY enables training metrics to log to Weights & Biases.
# ----------------------------------------------------------------------
env = {
    "HF_TOKEN": HF_TOKEN,
    "HUGGING_FACE_HUB_TOKEN": HF_TOKEN,
}
if WANDB_KEY:
    env["WANDB_API_KEY"] = WANDB_KEY
    env["WANDB_PROJECT"] = "deltapack-fraud-analyst"

# ----------------------------------------------------------------------
# Build and launch the estimator.
# transformers_version / pytorch_version pick the base DLC image;
# train/requirements.txt pins modern training libs on top.
# ----------------------------------------------------------------------
estimator = HuggingFace(
    entry_point="train.py",
    source_dir="sagemaker/train",
    role=ROLE_ARN,
    instance_type=INSTANCE,
    instance_count=1,
    transformers_version="4.36",
    pytorch_version="2.1",
    py_version="py310",
    hyperparameters=HP,
    environment=env,
    use_spot_instances=USE_SPOT,
    max_run=MAX_RUN,
    max_wait=MAX_WAIT if USE_SPOT else None,
    output_path=f"s3://{BUCKET}/models",
    base_job_name="deltapack-llama32",
    sagemaker_session=sm_sess,
    disable_output_compression=False,
)

print(f"\nLaunching SageMaker job: {JOB_NAME}")
print(f"Instance: {INSTANCE} | Spot: {USE_SPOT}")
estimator.fit(
    {"train": train_s3, "val": val_s3},
    job_name=JOB_NAME,
    wait=True,
)
print(f"\nDone. Trained adapter at: {estimator.model_data}")