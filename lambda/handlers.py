"""AWS Lambda handlers.

ingest_handler: runs when a document is uploaded to the docs/ prefix in S3.
                Re-embeds every document and writes index/index.json.
ask_handler:    behind API Gateway POST /ask. Loads the index (cached across
                warm invocations), retrieves, and answers with Bedrock.
"""
import json
import logging
import os
import time

import boto3

from rag import core, bedrock

log = logging.getLogger()
log.setLevel(logging.INFO)
s3 = boto3.client("s3")
BUCKET = os.environ.get("KB_BUCKET", "")
INDEX_KEY = "index/index.json"
_cache = {"index": None, "etag": None}


def ingest_handler(event, context):
    docs = {}
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix="docs/"):
        for obj in page.get("Contents", []):
            if obj["Key"].endswith((".md", ".txt")):
                docs[obj["Key"].split("/")[-1]] = s3.get_object(Bucket=BUCKET, Key=obj["Key"])["Body"].read().decode()
    index = core.build_index(docs, bedrock.embed)
    s3.put_object(Bucket=BUCKET, Key=INDEX_KEY, Body=json.dumps(index).encode(), ContentType="application/json")
    log.info(json.dumps({"event": "ingest", "documents": len(docs), "chunks": len(index)}))
    return {"documents": len(docs), "chunks": len(index)}


def _load_index():
    head = s3.head_object(Bucket=BUCKET, Key=INDEX_KEY)
    if _cache["etag"] != head["ETag"]:
        _cache["index"] = json.loads(s3.get_object(Bucket=BUCKET, Key=INDEX_KEY)["Body"].read())
        _cache["etag"] = head["ETag"]
    return _cache["index"]


def _response(code, body):
    return {"statusCode": code, "headers": {"Content-Type": "application/json"}, "body": json.dumps(body)}


def ask_handler(event, context):
    start = time.time()
    try:
        question = json.loads(event.get("body") or "{}").get("question", "")
    except json.JSONDecodeError:
        return _response(400, {"status": "invalid", "answer": "Body must be JSON: {\"question\": \"...\"}"})
    try:
        result = core.answer(question, _load_index(), bedrock.embed, bedrock.generate)
    except Exception:
        log.exception("ask failed")
        return _response(502, {"status": "error", "answer": "Something went wrong. Please try again."})
    result["latency_ms"] = round((time.time() - start) * 1000)
    log.info(json.dumps({"event": "ask", "status": result["status"], "latency_ms": result["latency_ms"],
                         "sources": [s["doc_id"] for s in result["sources"]]}))
    return _response(200 if result["status"] != "invalid" else 400, result)
