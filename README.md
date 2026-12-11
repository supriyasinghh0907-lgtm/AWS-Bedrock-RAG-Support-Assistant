# Brightline Support Assistant: Generative AI RAG on AWS

A customer-support assistant that answers questions from a company's own knowledge base, deployed on AWS with infrastructure as code. It retrieves the most relevant policy documents, answers with Amazon Bedrock, cites its sources, and refuses questions the knowledge base does not cover.

Brightline Home Services is a fictional field-service company; all 12 knowledge base documents were written for this project.

```mermaid
flowchart LR
    U[Client] -->|POST /ask + API key| G[API Gateway<br/>throttled, usage plan]
    G --> A[Ask Lambda]
    A -->|read index| S[(S3 knowledge base<br/>encrypted, private)]
    A -->|embed + Converse| B[Amazon Bedrock<br/>Titan Embeddings V2<br/>Claude Haiku]
    D[New document] -->|upload docs/| S
    S -->|ObjectCreated event| I[Ingest Lambda]
    I -->|embed chunks| B
    I -->|write index.json| S
    A & I --> C[CloudWatch Logs<br/>structured JSON]
```

## How it works
1. **Ingest:** uploading a document to `docs/` in S3 triggers the ingest Lambda, which chunks every document, embeds each chunk with Titan Text Embeddings V2, and writes `index/index.json`.
2. **Ask:** `POST /ask` with `{"question": "..."}`. The ask Lambda loads the index (cached across warm invocations), finds the top 3 chunks by cosine similarity, and calls Amazon Nova Micro (US cross-region inference profile) through the Bedrock Converse API with a grounded prompt.
3. **Guardrails:** questions below a similarity threshold are refused without calling the model; the prompt forbids invented prices or policies; answers must cite numbered sources; empty or oversized inputs are rejected; throttling errors retry with backoff.

## Production standards
| Area | What's in place |
|---|---|
| Security | Private, encrypted S3 bucket with SSL enforced; API key required; IAM scoped so each Lambda can invoke only the 2 Bedrock models it uses |
| Reliability | Retries with exponential backoff on Bedrock throttling; 502 with a safe message on failure; index cache keyed by S3 ETag |
| Cost control | API throttling (2 requests per second, burst 5) and a 500 request daily quota |
| Operations | Structured JSON logs with status, latency, and cited sources; 1 week log retention |
| Testing | 15 automated tests: RAG logic, Lambda handlers with fake AWS clients, and CDK infrastructure assertions |

## Evaluation
`eval/golden.json` holds 30 questions: 28 the knowledge base answers and 2 it should refuse.

**Live results on AWS (Titan Embeddings V2 + Amazon Nova Micro, us-east-1):**

| Run | Correct source or correct refusal | Latency p50 | Latency p95 |
|---|---|---|---|
| First deploy (refusal threshold 0.30) | 63.3% | 554 ms | 829 ms |
| After retuning the threshold to 0.17 | **96.7%** (29 of 30) | 625 ms | 1,256 ms |

**What happened:** the first live run refused 11 questions it should have answered. Measuring real Titan similarity scores showed retrieval was perfect (right document in the top 3 for 28 of 28 questions) but the refusal threshold had been tuned on the offline embedder. In-scope questions scored 0.136 to 0.775 and off-topic ones 0.099 and 0.145, so the threshold moved to 0.17: every off-topic question is still refused, and 1 in-scope question (hourly labor rate, 0.136) is the remaining miss. Next fix: smaller chunks or hybrid keyword search for short factual questions.

Offline check (no AWS, `python eval/run_eval.py`): right document in the top 3 for 96.4% of questions.

## Repo layout
```
app.py, cdk.json, infra/stack.py   AWS CDK app (Python)
lambda/handlers.py                 ingest and ask Lambda handlers
lambda/rag/core.py                 chunking, retrieval, guardrails, prompt (pure, testable)
lambda/rag/bedrock.py              Bedrock embeddings and Converse adapters
docs/                              12 knowledge base documents
eval/                              golden set and evaluation script
tests/                             15 pytest tests
DEPLOY.md                          step-by-step deployment guide
```

## Run tests locally
```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q tests
python eval/run_eval.py
```

Deploy with [DEPLOY.md](DEPLOY.md). Tear down with `cdk destroy` when finished.
