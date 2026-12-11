"""Evaluate the RAG app.

Local mode (default, no AWS): retrieval quality with the offline embedder.
  python eval/run_eval.py
Live mode (after deploy): calls your API and scores answers, sources, and latency.
  python eval/run_eval.py --live --url https://.../prod/ask --key YOUR_API_KEY
"""
import argparse, json, os, statistics, sys, time, urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "lambda"))
from rag import core

HERE = os.path.dirname(__file__)
golden = json.load(open(os.path.join(HERE, "golden.json")))


def local():
    docs = {f: open(os.path.join(HERE, "..", "docs", f)).read() for f in os.listdir(os.path.join(HERE, "..", "docs"))}
    index = core.build_index(docs, core.local_embed)
    in_scope = [g for g in golden if g["doc"]]
    out_scope = [g for g in golden if not g["doc"]]
    hit1 = sum(core.retrieve(g["q"], index, core.local_embed, 1)[0]["doc_id"] == g["doc"] for g in in_scope)
    hit3 = sum(g["doc"] in [h["doc_id"] for h in core.retrieve(g["q"], index, core.local_embed, 3)] for g in in_scope)
    fake = lambda system, prompt: "Answer from source [1]."
    refused = sum(core.answer(g["q"], index, core.local_embed, fake)["status"] == "not_covered" for g in out_scope)
    print(json.dumps({"mode": "local", "questions": len(golden), "chunks": len(index),
                      "retrieval_hit_at_1_pct": round(100 * hit1 / len(in_scope), 1),
                      "retrieval_hit_at_3_pct": round(100 * hit3 / len(in_scope), 1),
                      "out_of_scope_refused": f"{refused}/{len(out_scope)}"}, indent=2))


def live(url, key):
    results, lat = [], []
    for g in golden:
        req = urllib.request.Request(url, data=json.dumps({"question": g["q"]}).encode(),
                                     headers={"Content-Type": "application/json", "x-api-key": key})
        t = time.time()
        body = json.loads(urllib.request.urlopen(req, timeout=60).read())
        lat.append((time.time() - t) * 1000)
        if g["doc"]:
            ok = body["status"] == "answered" and g["doc"] in [s["doc_id"] for s in body["sources"]]
        else:
            ok = body["status"] == "not_covered"
        results.append(ok)
        print(("PASS" if ok else "FAIL"), g["q"], "->", body["status"], [s["doc_id"] for s in body["sources"]])
        time.sleep(0.6)                                   # stay under the API throttle
    print(json.dumps({"mode": "live", "questions": len(golden),
                      "correct_source_or_refusal_pct": round(100 * sum(results) / len(results), 1),
                      "latency_ms_p50": round(statistics.median(lat)),
                      "latency_ms_p95": round(statistics.quantiles(lat, n=20)[18])}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--live", action="store_true"); p.add_argument("--url"); p.add_argument("--key")
    a = p.parse_args()
    live(a.url, a.key) if a.live else local()
