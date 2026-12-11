import io, json
import handlers
from rag import core


class FakeS3:
    def __init__(self, files):
        self.files = dict(files)
    def get_paginator(self, _):
        files = self.files
        class P:
            def paginate(self, Bucket, Prefix):
                return [{"Contents": [{"Key": k} for k in files if k.startswith(Prefix)]}]
        return P()
    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.files[Key].encode() if isinstance(self.files[Key], str) else self.files[Key])}
    def put_object(self, Bucket, Key, Body, ContentType=None):
        self.files[Key] = Body
    def head_object(self, Bucket, Key):
        return {"ETag": str(hash(self.files[Key]))}


def setup(monkeypatch):
    fake = FakeS3({"docs/04_pricing.md": "# Pricing\nThe standard diagnostic visit costs 89 dollars.",
                   "docs/10_services.md": "# Services\nWe repair water heaters and furnaces."})
    monkeypatch.setattr(handlers, "s3", fake)
    monkeypatch.setattr(handlers.bedrock, "embed", core.local_embed)
    monkeypatch.setattr(handlers.bedrock, "generate", lambda s, p: "It is 89 dollars [1].")
    handlers._cache.update(index=None, etag=None)
    return fake


def test_ingest_writes_index(monkeypatch):
    fake = setup(monkeypatch)
    assert handlers.ingest_handler({}, None) == {"documents": 2, "chunks": 2}
    assert len(json.loads(fake.files["index/index.json"])) == 2


def test_ask_end_to_end(monkeypatch):
    setup(monkeypatch); handlers.ingest_handler({}, None)
    r = handlers.ask_handler({"body": json.dumps({"question": "How much is a diagnostic visit?"})}, None)
    body = json.loads(r["body"])
    assert r["statusCode"] == 200 and body["sources"][0]["doc_id"] == "04_pricing.md" and "latency_ms" in body


def test_ask_rejects_bad_json(monkeypatch):
    setup(monkeypatch)
    assert handlers.ask_handler({"body": "not json"}, None)["statusCode"] == 400


def test_ask_returns_502_when_model_fails(monkeypatch):
    setup(monkeypatch); handlers.ingest_handler({}, None)
    def boom(s, p): raise RuntimeError("bedrock down")
    monkeypatch.setattr(handlers.bedrock, "generate", boom)
    r = handlers.ask_handler({"body": json.dumps({"question": "How much is a diagnostic visit?"})}, None)
    assert r["statusCode"] == 502
