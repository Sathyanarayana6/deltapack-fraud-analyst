"""
DeltaPack Fraud Analyst — Transaction Analysis Dashboard
"""

import json
import streamlit as st
import boto3
import time


# Load AWS credentials from Streamlit secrets (for cloud deployment)
import os
if hasattr(st, "secrets"):
    for key in ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_DEFAULT_REGION"]:
        if key in st.secrets:
            os.environ[key] = st.secrets[key]

# -- config ----------------------------------------------------------------
MODEL_ARN = "arn:aws:bedrock:us-east-1:079032834335:imported-model/uowykdcsvghq"
REGION = "us-east-1"
MODEL_LABEL = "Qwen 2.5 3B Instruct (QLoRA fine-tuned)"
VERSION = "v2.0"

SYSTEM_PROMPT = (
    "You are a payment fraud analyst. Given the details of a card transaction, "
    "assess its fraud risk and respond ONLY with a JSON object containing the "
    'keys: is_fraud (boolean), risk_level ("low", "medium", or "high"), '
    'recommended_action ("approve", "review", or "block"), and rationale '
    "(a one-sentence explanation)."
)

# -- page setup ------------------------------------------------------------
st.set_page_config(
    page_title="DeltaPack Fraud Analyst",
    page_icon="shield",
    layout="wide",
)

# -- custom css ------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

    .block-container { padding-top: 2rem; max-width: 1100px; }

    .header-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0 0 1.2rem;
        border-bottom: 1px solid #e5e7eb;
        margin-bottom: 1.5rem;
    }
    .header-title {
        font-family: 'Inter', sans-serif;
        font-size: 1.4rem;
        font-weight: 600;
        color: #111827;
        letter-spacing: -0.02em;
    }
    .header-subtitle {
        font-size: 0.8rem;
        color: #6b7280;
        margin-top: 2px;
    }
    .status-pill {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.72rem;
        font-weight: 500;
        letter-spacing: 0.03em;
    }
    .status-active {
        background: #ecfdf5;
        color: #065f46;
    }

    .section-label {
        font-family: 'Inter', sans-serif;
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #9ca3af;
        margin-bottom: 0.8rem;
    }

    .verdict-card {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 10px;
        padding: 1.2rem;
        margin-bottom: 0.8rem;
    }

    .risk-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 6px 16px;
        border-radius: 6px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .risk-high { background: #fef2f2; color: #991b1b; border: 1px solid #fecaca; }
    .risk-medium { background: #fffbeb; color: #92400e; border: 1px solid #fde68a; }
    .risk-low { background: #ecfdf5; color: #065f46; border: 1px solid #a7f3d0; }

    .action-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 500;
    }
    .action-block { background: #fef2f2; color: #991b1b; }
    .action-review { background: #fffbeb; color: #92400e; }
    .action-approve { background: #ecfdf5; color: #065f46; }

    .rationale-box {
        background: #f9fafb;
        border-left: 3px solid #d1d5db;
        padding: 0.7rem 1rem;
        font-size: 0.85rem;
        color: #374151;
        border-radius: 0 6px 6px 0;
        margin-top: 0.8rem;
    }

    .metric-row {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 12px;
    }
    .metric-box {
        background: #f9fafb;
        border: 1px solid #f3f4f6;
        border-radius: 8px;
        padding: 0.8rem 1rem;
    }
    .metric-label {
        font-size: 0.7rem;
        color: #9ca3af;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 4px;
    }
    .metric-value {
        font-family: 'Inter', sans-serif;
        font-size: 1.3rem;
        font-weight: 600;
        color: #111827;
    }
    .metric-delta {
        font-size: 0.72rem;
        color: #059669;
        margin-top: 2px;
    }
    .metric-neutral {
        font-size: 0.72rem;
        color: #9ca3af;
        margin-top: 2px;
    }

    .field-row {
        display: flex;
        justify-content: space-between;
        padding: 6px 0;
        border-bottom: 1px solid #f3f4f6;
        font-size: 0.82rem;
    }
    .field-label { color: #6b7280; }
    .field-value { color: #111827; font-weight: 500; }

    .footer-bar {
        border-top: 1px solid #e5e7eb;
        margin-top: 2rem;
        padding-top: 1rem;
        display: flex;
        justify-content: space-between;
        font-size: 0.72rem;
        color: #9ca3af;
    }

    div[data-testid="stForm"] {
        border: 1px solid #e5e7eb;
        border-radius: 10px;
        padding: 1rem;
    }

    .waiting-state {
        display: flex;
        align-items: center;
        justify-content: center;
        min-height: 200px;
        color: #9ca3af;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)


# -- header ----------------------------------------------------------------
st.markdown(f"""
<div class="header-bar">
    <div>
        <div class="header-title">DeltaPack fraud analyst</div>
        <div class="header-subtitle">Transaction risk assessment — {MODEL_LABEL}</div>
    </div>
    <div>
        <span class="status-pill status-active">Model active — {VERSION}</span>
    </div>
</div>
""", unsafe_allow_html=True)


# -- bedrock client --------------------------------------------------------
@st.cache_resource
def get_client():
    return boto3.client("bedrock-runtime", region_name=REGION)


import time

def call_model(prompt_text):
    client = get_client()
    body = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt_text},
        ],
        "max_tokens": 256,
        "temperature": 0,
    }
    for attempt in range(4):
        try:
            resp = client.invoke_model(
                modelId=MODEL_ARN,
                body=json.dumps(body),
                contentType="application/json",
                accept="application/json",
            )
            result = json.loads(resp["body"].read())
            return result["choices"][0]["message"]["content"]
        except Exception as e:
            if "ModelNotReady" in str(e) and attempt < 3:
                time.sleep(50)
            else:
                raise


# -- layout: two columns --------------------------------------------------
col_input, col_spacer, col_result = st.columns([4, 0.3, 5])

# -- left column: transaction input ----------------------------------------
with col_input:
    st.markdown('<div class="section-label">Transaction input</div>', unsafe_allow_html=True)

    with st.form("txn_form", clear_on_submit=False):
        amount = st.number_input(
            "Amount (USD)", min_value=0.01, value=423.50, step=10.0, format="%.2f"
        )

        row1_a, row1_b = st.columns(2)
        with row1_a:
            product_code = st.selectbox(
                "Product code", ["W", "H", "C", "S", "R"], index=2
            )
        with row1_b:
            card_network = st.selectbox(
                "Card network", ["visa", "mastercard", "discover", "american express"]
            )

        row2_a, row2_b = st.columns(2)
        with row2_a:
            card_type = st.selectbox("Card type", ["credit", "debit"])
        with row2_b:
            device_type = st.selectbox("Device", ["mobile", "desktop", "unknown"])

        row3_a, row3_b = st.columns(2)
        with row3_a:
            purchaser_email = st.text_input("Purchaser email domain", value="gmail.com")
        with row3_b:
            recipient_email = st.text_input("Recipient email domain", value="unknown")

        submitted = st.form_submit_button("Run analysis", use_container_width=True)


# -- right column: verdict -------------------------------------------------
with col_result:
    st.markdown('<div class="section-label">Analysis result</div>', unsafe_allow_html=True)

    if submitted:
        prompt = (
            "Transaction details:\n"
            f"- Amount: ${amount:.2f}\n"
            f"- Product code: {product_code}\n"
            f"- Card network: {card_network}\n"
            f"- Card type: {card_type}\n"
            f"- Purchaser email domain: {purchaser_email}\n"
            f"- Recipient email domain: {recipient_email}\n"
            f"- Device type: {device_type}\n\n"
            "Assess the fraud risk."
        )

        try:
            with st.spinner(""):
                raw = call_model(prompt)

            # parse
            try:
                start = raw.find("{")
                end = raw.rfind("}") + 1
                verdict = json.loads(raw[start:end]) if start != -1 else json.loads(raw)
            except json.JSONDecodeError:
                st.error("Model returned non-JSON response.")
                st.code(raw)
                st.stop()

            is_fraud = verdict.get("is_fraud", False)
            risk = verdict.get("risk_level", "unknown").lower()
            action = verdict.get("recommended_action", "unknown").lower()
            rationale = verdict.get("rationale", "—")

            risk_class = {"high": "risk-high", "medium": "risk-medium", "low": "risk-low"}.get(risk, "risk-medium")
            action_class = {"block": "action-block", "review": "action-review", "approve": "action-approve"}.get(action, "action-review")

            # verdict card
            st.markdown(f"""
            <div class="verdict-card">
                <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.8rem;">
                    <span class="risk-badge {risk_class}">
                        {'&#9679;' } {risk.upper()} RISK
                    </span>
                    <span class="action-badge {action_class}">
                        {action.upper()}
                    </span>
                </div>
                <div class="field-row">
                    <span class="field-label">Fraud detected</span>
                    <span class="field-value" style="color: {'#991b1b' if is_fraud else '#065f46'}">
                        {'Yes' if is_fraud else 'No'}
                    </span>
                </div>
                <div class="field-row">
                    <span class="field-label">Amount</span>
                    <span class="field-value">${amount:.2f}</span>
                </div>
                <div class="field-row">
                    <span class="field-label">Card</span>
                    <span class="field-value">{card_network} / {card_type}</span>
                </div>
                <div class="field-row">
                    <span class="field-label">Device</span>
                    <span class="field-value">{device_type}</span>
                </div>
                <div class="rationale-box">{rationale}</div>
            </div>
            """, unsafe_allow_html=True)

            with st.expander("Raw model response"):
                st.json(verdict)

        except Exception as e:
            err = str(e)
            if "ModelNotReady" in err:
                st.warning(
                    "Model is warming up (cold start). Wait 1-2 minutes, then click Run analysis again."
                )
            else:
                st.error(f"Bedrock error: {err}")
    else:
        st.markdown(
            '<div class="waiting-state">Submit a transaction to see the analysis</div>',
            unsafe_allow_html=True,
        )


# -- evaluation metrics ----------------------------------------------------
st.markdown("---")
st.markdown('<div class="section-label">Model evaluation — 100 held-out transactions</div>', unsafe_allow_html=True)

st.markdown("""
<div class="metric-row">
    <div class="metric-box">
        <div class="metric-label">JSON compliance</div>
        <div class="metric-value">100%</div>
        <div class="metric-neutral">base: 100%</div>
    </div>
    <div class="metric-box">
        <div class="metric-label">Fraud classification</div>
        <div class="metric-value">72%</div>
        <div class="metric-delta">+18 pts vs base (54%)</div>
    </div>
    <div class="metric-box">
        <div class="metric-label">Verdict consistency</div>
        <div class="metric-value">100%</div>
        <div class="metric-neutral">base: 100%</div>
    </div>
</div>
""", unsafe_allow_html=True)


# -- footer ----------------------------------------------------------------
st.markdown(f"""
<div class="footer-bar">
    <span>DeltaPack Fraud Analyst {VERSION} — Sathyanarayana Balla</span>
    <span>Qwen 2.5 3B · QLoRA fine-tuned · Amazon Bedrock</span>
</div>
""", unsafe_allow_html=True)