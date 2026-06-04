"""
launch_eval.py
Submit the evaluation job to SageMaker.

Run from project root with venv active:
    python scripts/launch_eval.py

Compares base Qwen 2.5 3B vs your fine-tuned adapter on the validation set.
Takes ~15-20 minutes, costs ~$0.30-0.40.
"""

import os
import time

import boto3
import sagemaker
from dotenv import load_dotenv
from sagemaker.huggingface import HuggingFace

# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
load_dotenv()

ROLE_ARN  = os.environ["SAGEMAKER_ROLE_ARN"]
BUCKET    = os.environ.get("S3_BUCKET", "sagemaker-deltapack-fraud-sathya-2026")
REGION    = os.environ.get("AWS_REGION", "us-east-1")
HF_TOKEN  = os.environ.get("HF_TOKEN", "")

JOB_NAME  = f"deltapack-eval-{int(time.time())}"
INSTANCE  = "ml.g5.xlarge"

# S3 path to your trained LoRA adapter from Round 4.
ADAPTER_S3 = (
    "s3://sagemaker-deltapack-fraud-sathya-2026"
    "/models/deltapack-llama32-1780462971/output/"
)

# Hyperparameters for evaluate.py
HP = {
    "max_samples": 100,
    "max_new_tokens": 256,
}

# ----------------------------------------------------------------------
# Session + data upload
# ----------------------------------------------------------------------
boto_sess = boto3.Session(region_name=REGION)
sm_sess   = sagemaker.Session(boto_sess)

print(f"Uploading val.jsonl to S3...")
val_s3 = sm_sess.upload_data(
    "data/val.jsonl", bucket=BUCKET, key_prefix=f"data/{JOB_NAME}/val"
)
print(f"  val: {val_s3}")

# ----------------------------------------------------------------------
# Environment — HF token lets the container download Qwen from HF.
# ----------------------------------------------------------------------
env = {}
if HF_TOKEN:
    env["HF_TOKEN"] = HF_TOKEN
    env["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

# ----------------------------------------------------------------------
# Build and launch
# ----------------------------------------------------------------------
estimator = HuggingFace(
    entry_point="evaluate.py",
    source_dir="sagemaker/train",
    role=ROLE_ARN,
    instance_type=INSTANCE,
    instance_count=1,
    transformers_version="4.36",
    pytorch_version="2.1",
    py_version="py310",
    hyperparameters=HP,
    environment=env,
    use_spot_instances=False,
    max_run=60 * 60 * 2,
    output_path=f"s3://{BUCKET}/eval",
    base_job_name="deltapack-eval",
    sagemaker_session=sm_sess,
)

print(f"\nLaunching eval job: {JOB_NAME}")
print(f"Instance: {INSTANCE}")
print(f"Adapter: {ADAPTER_S3}")

estimator.fit(
    {"val": val_s3, "model": ADAPTER_S3},
    job_name=JOB_NAME,
    wait=True,
)

print(f"\nDone. Eval results at: {estimator.model_data}")