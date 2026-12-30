# CloudOps Incident Helper AI Agent — v2 (Production Hardened)

A production-hardened upgrade to the framework-free CloudOps tool-calling AI agent on **Amazon Bedrock Converse API**—implementing five real SRE & security upgrades with automated offline verification (`pytest`).

## What Was Upgraded in v2

1. **Argument-Bound, Expiring, Single-Use Human Approvals (`approval.py`)**
   - HMAC-SHA256 signed token bound to `(user_id, session_id, tool_name, canonical_args_hash)`.
   - Constant-time signature verification (`hmac.compare_digest`), 120-second TTL, and single-use consumption—replacing blanket boolean approval flags.
2. **Concurrent-Safe Atomic Idempotency (`ticket_store.py`)**
   - **`DynamoDBTicketStore`:** `idempotency_key` partition key, `ConditionExpression="attribute_not_exists(idempotency_key)"`, `ReturnValuesOnConditionCheckFailure="ALL_OLD"`, UUID ticket IDs (`TKT-<hex>`), and **7-day TTL (`expires_at`)**.
   - **`SQLiteTicketStore` (default local backend):** Atomic `PRIMARY KEY` uniqueness + TTL pruning so concurrency tests run locally at **`$0.00`**.
3. **Hardened Agent Loop Error & `stopReason` Handling (`agent.py`)**
   - Exponential backoff with **full jitter** for transient AWS errors (`ThrottlingException`, `ServiceUnavailableException`, `ModelTimeoutException`, `InternalServerException`).
   - Immediate **fail-fast** terminal error state for `ValidationException` and `AccessDeniedException`.
   - Structured recoverable tool errors returned to the model with retry hints.
   - Explicit handling for `end_turn`, `stop_sequence`, `max_tokens`, `guardrail_intervened`, `content_filtered`, and unexpected stop reasons.
4. **Hybrid Runbook Search with Reranking (`runbook_search.py`)**
   - Combines **BM25** keyword search + **Amazon Titan Text Embeddings v2** semantic search (cached once in memory) via **Reciprocal Rank Fusion (RRF, `k=60`)** + lightweight Bedrock listwise reranker.
   - Gracefully falls back to `bm25_fallback` if embeddings fail transiently.
5. **Independent Server-Side Input Validation (`validators.py`)**
   - **Pydantic v2** validators enforcing an approved service registry, allowed severities (`P1–P4`), summary length (`10–240`), control-character rejection, and non-empty fields independently of LLM tool schemas.

## Run & Verify Locally

```powershell
cd H:\Projects\cloudops-tools-agent-v2
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Run all 8 offline hardening tests ($0 — verifies concurrency, expiry, retries, stopReasons & validation!)
pytest -v

# 2. Launch the interactive Streamlit UI (uses SQLite + Bedrock)
streamlit run app.py
```

![Demo](docs/demo.png)

## Optional: Switch Ticket Store to DynamoDB

Create a DynamoDB table with:
- **Partition key:** `idempotency_key` (`String`)
- **Billing mode:** `PAY_PER_REQUEST`
- **TTL attribute:** `expires_at`

Then set environment variables before running Streamlit:
```powershell
$env:TICKET_BACKEND = "dynamodb"
$env:TICKETS_TABLE_NAME = "your-tickets-table"
streamlit run app.py
```
