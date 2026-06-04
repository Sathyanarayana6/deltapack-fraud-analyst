"""Quick test: send one transaction to the Bedrock-deployed model."""
import boto3
import json

client = boto3.client("bedrock-runtime", region_name="us-east-1")

MODEL_ID = "arn:aws:bedrock:us-east-1:079032834335:imported-model/uowykdcsvghq"

body = {
    "messages": [
        {
            "role": "system",
            "content": (
                "You are a payment fraud analyst. Given the details of a card "
                "transaction, assess its fraud risk and respond ONLY with a JSON "
                "object containing the keys: is_fraud (boolean), risk_level "
                '("low", "medium", or "high"), recommended_action ("approve", '
                '"review", or "block"), and rationale (a one-sentence explanation).'
            ),
        },
        {
            "role": "user",
            "content": (
                "Transaction details:\n"
                "- Amount: $423.50\n"
                "- Product code: C\n"
                "- Card network: visa\n"
                "- Card type: credit\n"
                "- Purchaser email domain: gmail.com\n"
                "- Recipient email domain: unknown\n"
                "- Device type: mobile\n\n"
                "Assess the fraud risk."
            ),
        },
    ],
    "max_tokens": 256,
    "temperature": 0,
}

response = client.invoke_model(
    modelId=MODEL_ID,
    body=json.dumps(body),
    contentType="application/json",
    accept="application/json",
)

result = json.loads(response["body"].read())
print(json.dumps(result, indent=2))