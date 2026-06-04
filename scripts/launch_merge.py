"""
launch_merge.py
Submit the adapter-merge job to SageMaker.

Run from project root with venv active:
    python scripts/launch_merge.py

Merges the LoRA adapter into the base Qwen 2.5 3B model, producing a
single self-contained model in safetensors format ready for Bedrock
Custom Model Import. Takes ~10-15 minutes, costs ~$0.20-0.30.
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

JOB_NAME  = f"deltapack-merge-{int(time.time())}"
INSTANCE  = "ml.g5.xlarge"

# S3 path to the 3-epoch trained adapter (Round 4 output).
ADAPTER_S3 = (
    "s3://sagemaker-deltapack-fraud-sathya-2026"
    "/models/deltapack-llama32-1780462971/output/"
)

# ----------------------------------------------------------------------
# Session
# ----------------------------------------------------------------------
boto_sess = boto3.Session(region_name=REGION)
sm_sess   = sagemaker.Session(boto_sess)

env = {}
if HF_TOKEN:
    env["HF_TOKEN"] = HF_TOKEN
    env["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

# ----------------------------------------------------------------------
# Build and launch
# ----------------------------------------------------------------------
estimator = HuggingFace(
    entry_point="merge_adapter.py",
    source_dir="sagemaker/train",
    role=ROLE_ARN,
    instance_type=INSTANCE,
    instance_count=1,
    transformers_version="4.36",
    pytorch_version="2.1",
    py_version="py310",
    hyperparameters={},
    environment=env,
    use_spot_instances=False,
    max_run=60 * 60 * 1,
    disable_output_compression=True,
    output_path=f"s3://{BUCKET}/merged",
    base_job_name="deltapack-merge",
    sagemaker_session=sm_sess,
)

print(f"Launching merge job: {JOB_NAME}")
print(f"Instance: {INSTANCE}")
print(f"Adapter: {ADAPTER_S3}")

estimator.fit(
    {"model": ADAPTER_S3},
    job_name=JOB_NAME,
    wait=True,
)

print(f"\nDone. Merged model at: {estimator.model_data}")