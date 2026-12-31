# CloudOps Incident Helper AI Agent — v3 (Production Hardened)

![CI Status](https://github.com/sumankalyankandrapeti/cloudops-tool-agent/actions/workflows/ci.yml/badge.svg)

A production-hardened, framework-free CloudOps tool-calling AI agent on **Amazon Bedrock Converse API**—built iteratively from a clean v1 prototype to a v3 architecture with verified auth, distributed atomic approvals, logical TTL idempotency, indexed GSI queries, resilient AWS retries, hybrid RAG, and Pydantic validation.

## Production Hardening Stack (v2 + v3)

1. **Atomic, Persistent, Multi-Instance Approvals (`approval.py`)**
   - State machine (`PENDING → CONSUMED`) persisted in **DynamoDB** (or atomic **SQLite** locally)—survives restarts and multiple workers.
   - Single conditional update verifies `status = PENDING`, `user_id`, `session_id`, `tool_name`, `args_hash`, and `expires_at > :now` simultaneously so **only one concurrent worker can consume an approval**.
   - Loads stable HMAC signing keys from **AWS Secrets Manager (`APPROVAL_SECRET_ARN`)** or `APPROVAL_SIGNING_KEY` and **fails closed** when `APPROVAL_BACKEND=dynamodb`.
   - Independent short approval TTL (`APPROVAL_TTL_SECONDS`, default `120s`), separate from ticket idempotency TTL.
2. **Verified Authentication (`auth.py`)**
   - **`AUTH_MODE=cognito` / `oidc`:** Verifies **RS256 JWTs** via JWKS (`PyJWT`), issuer, audience/`client_id`, and expiry—deriving `user_id` strictly from verified claims (never trusting browser-submitted strings!).
   - **`AUTH_MODE=local_demo`:** Fixed server-side demo identity with visible warning banner (no editable `user_id` input).
3. **Concurrent-Safe Idempotency with Logical TTL Expiry (`ticket_store.py`)**
   - Conditional `PutItem` uses `attribute_not_exists(idempotency_key) OR expires_at <= :now`, so expired records are **atomically replaceable even before DynamoDB's async TTL sweep deletes them**.
   - UUID ticket IDs (`TKT-<hex>`) + 7-day idempotency retention (`IDEMPOTENCY_TTL_DAYS`).
4. **Global Recent-Tickets GSI (`RecentTicketsIndex`)**
   - Replaced `table.scan(Limit=limit)` with an indexed **`table.query()`** on `RecentTicketsIndex` (`entity_type = "TICKET"`, `ScanIndexForward = False`), filtering out logically expired records.
   - *(Scale note: above ~1,000 writes/sec, shard `entity_type` by day `TICKET#YYYY-MM-DD`.)*
5. **Resilient Agent Loop (`agent.py`)** — Exponential backoff + full jitter on transient AWS errors, fail-fast on `AccessDeniedException` / `ValidationException`, explicit handling for `max_tokens`, `guardrail_intervened`, and `content_filtered`.
6. **Hybrid Runbook Search (`runbook_search.py`)** — BM25 + Titan Embed v2 + RRF (`k=60`) + listwise reranker with graceful BM25 fallback.
7. **Independent Validation (`validators.py`)** — Pydantic v2 checks for approved service registry, severities (`P1–P4`), length, control chars, and disallowed script content.

## Run & Verify Locally ($0)

```powershell
cd H:\projects\cloudops-tool-agent
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Run all 14 offline production-hardening tests
pytest -v

# Launch Streamlit UI (local SQLite + local_demo auth mode)
streamlit run app.py
```

![Demo](docs/demo.png)

## AWS Production Configuration

### 1. Approvals DynamoDB Table (`APPROVALS_TABLE_NAME`)
- **Partition key:** `approval_id` (`String`)
- **Billing:** `PAY_PER_REQUEST`
- **TTL attribute:** `expires_at` (`Number`, epoch seconds — short TTL, e.g. `120s`)

### 2. Tickets DynamoDB Table (`TICKETS_TABLE_NAME`)
- **Partition key:** `idempotency_key` (`String`)
- **Billing:** `PAY_PER_REQUEST`
- **TTL attribute:** `expires_at` (`Number`, epoch seconds — default `7 days`)
- **GSI `RecentTicketsIndex`:** Partition key `entity_type` (`String`), Sort key `created_at` (`String`)

### 3. Environment Variables
```powershell
$env:AUTH_MODE = "cognito"
$env:OIDC_ISSUER_URL = "https://cognito-idp.us-east-1.amazonaws.com/us-east-1_XXXX"
$env:OIDC_CLIENT_ID = "your-cognito-app-client-id"

$env:APPROVAL_BACKEND = "dynamodb"
$env:APPROVALS_TABLE_NAME = "cloudops-approvals"
$env:APPROVAL_SECRET_ARN = "arn:aws:secretsmanager:us-east-1:123456789012:secret:approval-key"

$env:TICKET_BACKEND = "dynamodb"
$env:TICKETS_TABLE_NAME = "cloudops-tickets"
$env:RECENT_TICKETS_GSI = "RecentTicketsIndex"
```
