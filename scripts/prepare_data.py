"""
prepare_data.py
Turn the IEEE-CIS fraud dataset into instruction-tuning examples for Llama 3.2.

Each output line is one chat-format example:
  system    -> defines the fraud-analyst role and the required output shape
  user      -> a plain-English description of one transaction
  assistant -> the target JSON verdict the model should learn to produce

We deliberately use only the human-readable columns (amount, card network,
card type, email domains, device) and ignore the ~380 anonymized columns,
because a fraud *analyst* model has to reason in plain language.
"""

import json
import random
import pandas as pd
from pathlib import Path

# ---- knobs you can tune -------------------------------------------------
TRANSACTION_CSV = "data/train_transaction.csv"
IDENTITY_CSV    = "data/train_identity.csv"
OUT_DIR         = Path("data")
N_PER_CLASS     = 3000     # how many fraud and how many legit examples to use
VAL_FRACTION    = 0.1      # fraction held out for validation
SEED            = 42
# ------------------------------------------------------------------------

USE_COLS = ["TransactionID", "isFraud", "TransactionAmt", "ProductCD",
            "card4", "card6", "P_emaildomain", "R_emaildomain"]

SYSTEM_PROMPT = (
    "You are a payment fraud analyst. Given the details of a card transaction, "
    "assess its fraud risk and respond ONLY with a JSON object containing the "
    'keys: is_fraud (boolean), risk_level ("low", "medium", or "high"), '
    'recommended_action ("approve", "review", or "block"), and rationale '
    "(a one-sentence explanation)."
)


def clean(value, default="unknown"):
    """Replace pandas NaN / blanks with a readable placeholder."""
    if pd.isna(value) or str(value).strip() == "":
        return default
    return value


def describe(row):
    """Turn one transaction row into a plain-English prompt."""
    return (
        "Transaction details:\n"
        f"- Amount: ${row['TransactionAmt']:.2f}\n"
        f"- Product code: {clean(row['ProductCD'])}\n"
        f"- Card network: {clean(row['card4'])}\n"
        f"- Card type: {clean(row['card6'])}\n"
        f"- Purchaser email domain: {clean(row['P_emaildomain'])}\n"
        f"- Recipient email domain: {clean(row['R_emaildomain'])}\n"
        f"- Device type: {clean(row.get('DeviceType'))}\n\n"
        "Assess the fraud risk."
    )


def verdict(row):
    """Build the target JSON answer from the ground-truth isFraud label."""
    network = clean(row["card4"])
    card_type = clean(row["card6"])
    amount = row["TransactionAmt"]
    if bool(row["isFraud"]):
        obj = {
            "is_fraud": True,
            "risk_level": "high",
            "recommended_action": "block",
            "rationale": (
                f"This {card_type} {network} transaction of ${amount:.2f} "
                "matches patterns associated with confirmed fraud."
            ),
        }
    else:
        obj = {
            "is_fraud": False,
            "risk_level": "low",
            "recommended_action": "approve",
            "rationale": (
                f"This {card_type} {network} transaction of ${amount:.2f} "
                "is consistent with normal, legitimate activity."
            ),
        }
    return json.dumps(obj)


def main():
    random.seed(SEED)

    print("Loading transactions...")
    df = pd.read_csv(TRANSACTION_CSV, usecols=USE_COLS)

    # Merge in DeviceType from the identity file if present (optional feature).
    try:
        ident = pd.read_csv(IDENTITY_CSV, usecols=["TransactionID", "DeviceType"])
        df = df.merge(ident, on="TransactionID", how="left")
    except (FileNotFoundError, ValueError):
        df["DeviceType"] = "unknown"
        print("Identity file not used - DeviceType set to 'unknown'.")

    # Balance the classes. Fraud is only ~3.5% of the data, so a model trained
    # on the raw mix would just learn to answer "approve" every time.
    fraud = df[df["isFraud"] == 1]
    legit = df[df["isFraud"] == 0]
    n = min(N_PER_CLASS, len(fraud), len(legit))
    fraud_s = fraud.sample(n=n, random_state=SEED)
    legit_s = legit.sample(n=n, random_state=SEED)
    balanced = pd.concat([fraud_s, legit_s]).sample(frac=1, random_state=SEED)
    print(f"Using {len(fraud_s)} fraud + {len(legit_s)} legit = {len(balanced)} examples.")

    # Build chat-format records.
    records = []
    for _, row in balanced.iterrows():
        records.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": describe(row)},
                {"role": "assistant", "content": verdict(row)},
            ]
        })

    # Shuffle, then split into train / validation.
    random.shuffle(records)
    n_val = int(len(records) * VAL_FRACTION)
    val, train = records[:n_val], records[n_val:]

    OUT_DIR.mkdir(exist_ok=True)
    for name, rows in [("train", train), ("val", val)]:
        path = OUT_DIR / f"{name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"Wrote {len(rows)} examples -> {path}")


if __name__ == "__main__":
    main()