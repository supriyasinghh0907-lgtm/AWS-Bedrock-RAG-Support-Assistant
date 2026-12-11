import os
from rag import core

DOCS = {f: open(os.path.join(os.path.dirname(__file__), "..", "docs", f)).read()
        for f in os.listdir(os.path.join(os.path.dirname(__file__), "..", "docs"))}
INDEX = core.build_index(DOCS, core.local_embed)
FAKE_LLM = lambda system, prompt: "The diagnostic visit is 89 dollars [1]."


def test_chunk_keeps_title():
    c = core.chunk("x.md", "# Pricing\nThe visit costs 89 dollars.")
    assert c[0]["title"] == "Pricing" and c[0]["text"].startswith("Pricing.")


def test_long_doc_splits_into_chunks():
    assert len(core.chunk("x.md", "# T\n" + "word " * 200, max_words=80)) == 3


def test_cosine_identical_and_orthogonal():
    assert round(core.cosine([1, 2], [1, 2]), 6) == 1.0
    assert core.cosine([1, 0], [0, 1]) == 0.0


def test_retrieves_pricing_doc():
    hits = core.retrieve("How much does a diagnostic visit cost?", INDEX, core.local_embed)
    assert hits[0]["doc_id"] == "04_pricing.md" and "vector" not in hits[0]


def test_answer_returns_cited_source():
    r = core.answer("How much does a diagnostic visit cost?", INDEX, core.local_embed, FAKE_LLM)
    assert r["status"] == "answered" and r["sources"][0]["doc_id"] == "04_pricing.md"


def test_out_of_scope_is_refused_without_calling_model():
    called = []
    r = core.answer("What is the capital of France?", INDEX, core.local_embed,
                    lambda s, p: called.append(1) or "x")
    assert r["status"] == "not_covered" and not called


def test_empty_and_oversized_questions_rejected():
    assert core.answer("  ", INDEX, core.local_embed, FAKE_LLM)["status"] == "invalid"
    assert core.answer("a" * 501, INDEX, core.local_embed, FAKE_LLM)["status"] == "invalid"


def test_prompt_numbers_sources_and_forbids_invention():
    hits = core.retrieve("emergency fee", INDEX, core.local_embed)
    assert core.build_prompt("q", hits).count("[") >= 3
    assert "Never invent" in core.SYSTEM_PROMPT
