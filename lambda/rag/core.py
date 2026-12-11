"""Pure RAG logic: chunking, retrieval, grounding guardrail, and prompt building.

No AWS calls here, so every function is unit-testable. The embedder and the
language model are passed in, which lets the same code run against Amazon
Bedrock in production and against fakes in tests and offline evaluation.
"""
import math
import os
import re

# below this similarity, the question is not covered by the knowledge base.
# 0.30 suits the offline embedder; Titan V2 scores run lower, so production uses 0.17
# (tuned on the golden set: lowest in-scope 0.136, highest out-of-scope 0.145).
MIN_SCORE = float(os.environ.get("MIN_SCORE", "0.30"))
TOP_K = 3


def chunk(doc_id, text, max_words=80):
    """Split a document into chunks of about max_words words, keeping the title."""
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    title = lines[0].lstrip("# ").strip() if lines and lines[0].startswith("#") else doc_id
    body = " ".join(l for l in lines if not l.startswith("#"))
    words = body.split()
    chunks = []
    for i in range(0, max(len(words), 1), max_words):
        piece = " ".join(words[i:i + max_words])
        chunks.append({"doc_id": doc_id, "title": title, "text": f"{title}. {piece}"})
    return chunks


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def build_index(docs, embed):
    """docs: {doc_id: text}. Returns a list of chunks, each with its embedding."""
    index = []
    for doc_id, text in sorted(docs.items()):
        for c in chunk(doc_id, text):
            c["vector"] = embed(c["text"])
            index.append(c)
    return index


def retrieve(question, index, embed, k=TOP_K):
    q = embed(question)
    scored = sorted(({**c, "score": cosine(q, c["vector"])} for c in index),
                    key=lambda c: c["score"], reverse=True)
    return [{k2: v for k2, v in c.items() if k2 != "vector"} for c in scored[:k]]


SYSTEM_PROMPT = (
    "You answer customer questions for Brightline Home Services. Use ONLY the numbered "
    "sources provided. Cite sources like [1]. If the sources do not answer the question, "
    "say you do not know and offer to connect the customer with a person. Never invent "
    "prices, times, or policies. Keep answers under 80 words."
)


def build_prompt(question, hits):
    sources = "\n".join(f"[{i + 1}] {h['text']}" for i, h in enumerate(hits))
    return f"Sources:\n{sources}\n\nCustomer question: {question}"


def answer(question, index, embed, generate, k=TOP_K):
    """Full RAG answer with a grounding guardrail. Returns a JSON-ready dict."""
    question = (question or "").strip()
    if not question:
        return {"status": "invalid", "answer": "Please ask a question.", "sources": []}
    if len(question) > 500:
        return {"status": "invalid", "answer": "Please keep questions under 500 characters.", "sources": []}
    hits = retrieve(question, index, embed, k)
    if not hits or hits[0]["score"] < MIN_SCORE:
        return {"status": "not_covered",
                "answer": "I don't have that information. I can connect you with a Brightline team member.",
                "sources": []}
    text = generate(SYSTEM_PROMPT, build_prompt(question, hits))
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 0 < int(n) <= len(hits)})
    return {"status": "answered", "answer": text,
            "sources": [{"doc_id": hits[n - 1]["doc_id"], "title": hits[n - 1]["title"],
                         "score": round(hits[n - 1]["score"], 3)} for n in cited]
                       or [{"doc_id": h["doc_id"], "title": h["title"], "score": round(h["score"], 3)} for h in hits[:1]]}


# ---------- offline embedder for tests and local evaluation ----------
STOP = set("a an the is are do does i my we our you your to of in on for and or can what how when if it be with at by from".split())


def local_embed(text, dims=512):
    """Deterministic hashed bag-of-words vector (no AWS needed)."""
    v = [0.0] * dims
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOP:
            continue
        w = w[:-1] if w.endswith("s") and len(w) > 4 else w      # light stemming
        v[hash_word(w) % dims] += 1.0
    return v


def hash_word(w):
    h = 2166136261
    for ch in w.encode():
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
    return h
