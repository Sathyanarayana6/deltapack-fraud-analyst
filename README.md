# DeltaPack Fraud Analyst

A QLoRA fine-tuned LLM that analyzes card transactions and produces structured fraud verdicts — deployed as a serverless API on Amazon Bedrock.

**[Live demo](https://deltapack-fraud-analyst-ymyadux6mcc3taqtvf6ciz.streamlit.app/)** · **[Architecture](#architecture)** · **[Results](#evaluation-results)**

---

## Problem

Payment processors handle millions of transactions daily. Traditional fraud detection models output a probability score — accurate, but opaque. A human reviewer still has to investigate why the model flagged a transaction. This project explores whether a fine-tuned LLM can act as a junior fraud analyst: not just classifying transactions, but producing a structured verdict with a risk assessment, a recommended action, and a written rationale.

## Approach

Take a general-purpose open-weight model (Qwen 2.5 3B Instruct) that knows nothing about fraud, and teach it this specific task through parameter-efficient fine-tuning. The model learns from 6,000 balanced examples derived from the IEEE-CIS Fraud Detection dataset, formatted as instruction-response pairs in chat format.

The fine-tuning uses QLoRA — LoRA adapters applied to a 4-bit quantized base model — which trains less than 1% of the parameters while keeping GPU memory requirements low enough for a single 24GB GPU.

### What the model produces

Given a transaction's details (amount, card network, card type, email domains, device type), the model returns:

```json
{
  "is_fraud": true,
  "risk_level": "high",
  "recommended_action": "block",
  "rationale": "This credit visa transaction of $423.50 matches patterns associated with confirmed fraud."
}
```

Valid JSON, every time, with all four required fields.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                    Secured by IAM + KMS                            │
│                                                                     │
│  ┌──────────────┐     ┌──────────────┐     ┌────────────────────┐  │
│  │ Local dev +  │────>│  S3 storage  │────>│ SageMaker training │  │
│  │   GitHub     │     │  Data + model│     │  QLoRA on g5.xlarge│  │
│  └──────────────┘     └──────────────┘     └────────┬───────────┘  │
│                                                      │              │
│                              ┌────────────┐          │              │
│                              │    W&B     │<─────────┤              │
│                              │  tracking  │          │              │
│                              └────────────┘          v              │
│                                              ┌───────────────────┐  │
│  ┌──────────────────┐                        │  Eval + quality   │  │
│  │ Bedrock Custom   │<───────────────────────│     gate          │  │
│  │ Model Import     │    (if passes eval)    └───────────────────┘  │
│  │ Serverless API   │                                               │
│  └──────────────────┘                                               │
└─────────────────────────────────────────────────────────────────────┘
```

The pipeline separates concerns: the laptop orchestrates jobs and manages data, SageMaker handles GPU training (auto-terminates after each run), and Bedrock serves the merged model as a serverless API with no idle cost. Versioned LoRA adapters ("delta packs") are stored in S3 independently of the merged serving model, enabling incremental training and adapter comparison.

## Evaluation results

Measured on 100 held-out transactions the model never saw during training.

| Metric | Base Qwen 2.5 | Fine-tuned | Improvement |
|---|---|---|---|
| JSON format compliance | 100% | 100% | — |
| Fraud classification accuracy | 54% | 72% | +18 pts |
| Verdict consistency | 100% | 100% | — |

The base model scored 54% on classification — essentially random guessing on balanced data. The fine-tuned model's 72% accuracy reflects a deliberate design constraint: only 6 interpretable features (amount, card network, card type, email domains, device type) were used out of 394 available. The 380 anonymized features were excluded so the model reasons in plain language rather than opaque codes.

### Convergence analysis

Training for 1 epoch vs 3 epochs produced nearly identical accuracy (71% vs 72%), confirming the model converged within the first pass through the data. This indicates feature selection — not training duration — is the binding constraint on accuracy. For maximum classification performance, a tabular model (XGBoost, LightGBM) on the full feature set would be the right tool. This project intentionally trades raw accuracy for structured, explainable output.

## Tech stack

| Component | Technology | Purpose |
|---|---|---|
| Base model | Qwen 2.5 3B Instruct | General-purpose LLM, adapted via fine-tuning |
| Fine-tuning | QLoRA (PyTorch + HF Transformers + PEFT + TRL) | Parameter-efficient training on 4-bit quantized base |
| Quantization | bitsandbytes NF4 + double quantization | Fit 3B model on single 24GB GPU |
| Training infra | SageMaker Training (ml.g5.xlarge) | Managed GPU, auto-terminates after job |
| Experiment tracking | Weights & Biases | Loss curves, eval metrics, run comparison |
| Model registry | S3 (versioned adapter artifacts) | Versioned "delta packs" for incremental training |
| Serving | Bedrock Custom Model Import | Serverless inference, pay-per-call, same API as managed models |
| Demo | Streamlit | Interactive web interface for live inference |
| Dataset | IEEE-CIS Fraud Detection (Kaggle) | 590K real transactions, 3.5% fraud rate |

## Key design decisions

**QLoRA over full fine-tuning.** Training the full 3B parameters would require 4x the GPU memory and offer marginal quality improvement for a structured-output task. QLoRA trains ~1% of parameters (the LoRA adapter) while the base model stays frozen in 4-bit. Total training cost: under $3 per run.

**Interpretable features only.** The IEEE-CIS dataset contains 394 columns, but most are anonymized. Using only human-readable fields means the model's rationale references real concepts (card networks, email domains) rather than opaque codes like V258. This is a conscious trade-off: lower accuracy, but the output is genuinely useful as an analyst report.

**Bedrock Custom Model Import over SageMaker endpoints.** A SageMaker real-time endpoint bills ~$1,760/month if left running. Bedrock Custom Model Import serves the model on-demand with no idle cost — critical for a portfolio project with near-zero traffic. It also uses the same InvokeModel API as managed foundation models, enabling direct build-vs-buy comparisons.

**Merged model for serving, adapters for versioning.** Bedrock requires merged weights (no separate adapters). The raw LoRA adapters are kept in S3 as versioned artifacts for experiment tracking and potential adapter stacking. The merge step is a separate SageMaker job, decoupled from training.

## Build vs buy

This project implements the same capability two ways:

- **Buy (managed):** Call a foundation model (e.g., Claude on Bedrock) with a system prompt asking it to act as a fraud analyst. Zero training, instant setup, per-token cost.
- **Build (fine-tuned):** Train a small open model specifically for this task. Upfront training cost (~$3), but the model produces consistent structured output with higher task-specific accuracy, and inference cost is lower at scale.

The right choice depends on volume, latency requirements, and how task-specific the output needs to be. For fewer than ~1,000 calls/day with tolerance for format variation, the managed model wins. For high-volume structured output where format consistency and cost matter, the fine-tuned model wins.

## Project structure

```
deltapack-fraud-analyst/
├── app.py                          # Streamlit demo (runs locally or on Streamlit Cloud)
├── requirements.txt                # Streamlit Cloud dependencies
├── data/
│   ├── train.jsonl                 # 5,400 training examples (chat format)
│   └── val.jsonl                   # 600 validation examples
├── scripts/
│   ├── prepare_data.py             # IEEE-CIS → instruction JSONL
│   ├── launch_training.py          # Submit QLoRA job to SageMaker
│   ├── launch_eval.py              # Submit evaluation job to SageMaker
│   ├── launch_merge.py             # Submit adapter merge job to SageMaker
│   └── test_bedrock.py             # Test deployed model via Bedrock API
├── sagemaker/
│   └── train/
│       ├── train.py                # QLoRA training (runs on SageMaker GPU)
│       ├── evaluate.py             # Base vs fine-tuned comparison (SageMaker GPU)
│       └── merge_adapter.py        # Merge LoRA into base weights (SageMaker GPU)
└── .env.example                    # Template for secrets (never committed)
```

## Reproduction

### Prerequisites

- AWS account with SageMaker and Bedrock access (us-east-1)
- Python 3.10+
- Kaggle account (for IEEE-CIS dataset)
- Hugging Face account

### Setup

```bash
git clone https://github.com/Sathyanarayana6/deltapack-fraud-analyst.git
cd deltapack-fraud-analyst
python -m venv venv
source venv/bin/activate          # or .\venv\Scripts\Activate.ps1 on Windows
pip install -r requirements.txt

# Copy and fill in secrets
cp .env.example .env
# Edit .env with your AWS role ARN, HF token, and optionally W&B key
```

### Pipeline

```bash
# 1. Prepare training data (requires Kaggle IEEE-CIS dataset in data/)
python scripts/prepare_data.py

# 2. Fine-tune (launches SageMaker job, ~30 min for 1 epoch)
python scripts/launch_training.py

# 3. Evaluate (launches SageMaker job, ~20 min)
python scripts/launch_eval.py

# 4. Merge adapter into base model (launches SageMaker job, ~10 min)
python scripts/launch_merge.py

# 5. Import into Bedrock (via AWS Console or CLI)
# See Bedrock Custom Model Import documentation

# 6. Run the demo
streamlit run app.py
```

### Cost

Total AWS spend for the full pipeline (training, evaluation, merge, serving): under $12. Bedrock imported model storage: ~$12/month while active. Delete the imported model when not in use.

## What I would improve

- **Richer features.** Incorporate time-of-day, transaction velocity, and card-level aggregates to push classification accuracy higher while keeping features interpretable.
- **Two-stage pipeline.** Pair a tabular classifier (XGBoost on full features) for high-accuracy scoring with the LLM for explainable verdict generation — best of both worlds.
- **Checkpoint resumption.** Add S3-backed checkpointing to train.py so spot interruptions don't lose progress.
- **CI/CD quality gate.** GitHub Actions pipeline that runs evaluation automatically and only promotes a new adapter if it beats the current one.
- **Adapter stacking.** Train domain-specific adapters (e.g., card-present vs card-not-present fraud) and stack them for specialized analysis.

## Author

**Sathyanarayana Balla**
- GitHub: [Sathyanarayana6](https://github.com/Sathyanarayana6)
- LinkedIn: [sathyanarayana-balla](https://linkedin.com/in/sathyanarayana-balla-3888721b7)
- Email: sathyaballa64@gmail.com
