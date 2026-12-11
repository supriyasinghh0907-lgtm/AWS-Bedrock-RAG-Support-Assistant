"""Amazon Bedrock adapters: Titan Text Embeddings V2 and the Converse API.

Model IDs come from environment variables, so a different model (or a newer
version) can be swapped in without a code change.
"""
import json
import os
import time

import boto3

EMBED_MODEL = os.environ.get("EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0")
CHAT_MODEL = os.environ.get("CHAT_MODEL_ID", "us.amazon.nova-micro-v1:0")

_client = None


def client():
    global _client
    if _client is None:
        _client = boto3.client("bedrock-runtime")
    return _client


def _with_retry(fn, attempts=4):
    """Retry throttling errors with exponential backoff (Bedrock rate limits)."""
    for i in range(attempts):
        try:
            return fn()
        except client().exceptions.ThrottlingException:
            if i == attempts - 1:
                raise
            time.sleep(0.5 * 2 ** i)


def embed(text):
    body = json.dumps({"inputText": text[:8000], "dimensions": 512, "normalize": True})
    resp = _with_retry(lambda: client().invoke_model(modelId=EMBED_MODEL, body=body))
    return json.loads(resp["body"].read())["embedding"]


def generate(system_prompt, user_prompt):
    resp = _with_retry(lambda: client().converse(
        modelId=CHAT_MODEL,
        system=[{"text": system_prompt}],
        messages=[{"role": "user", "content": [{"text": user_prompt}]}],
        inferenceConfig={"maxTokens": 300, "temperature": 0.0},
    ))
    return resp["output"]["message"]["content"][0]["text"]
