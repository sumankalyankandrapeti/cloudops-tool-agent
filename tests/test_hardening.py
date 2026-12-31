import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import TerminalAgentError, converse_with_retry, run_agent
from approval import (
    DynamoDBApprovalStore,
    SQLiteApprovalStore,
    canonical_args_hash,
    load_signing_key,
)
from auth import AuthenticationError, CognitoOIDCVerifier, authenticate_user
from runbook_search import HybridRunbookSearcher
from ticket_store import (
    RECENT_TICKETS_GSI,
    DynamoDBTicketStore,
    SQLiteTicketStore,
    make_idempotency_key,
)
from validators import CreateTicketInput

TEST_SECRET = b"x" * 32


def _client_error(code: str, message: str = "err") -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": message}}, "DynamoDB")


# ── v3 Upgrades 1 & 2: Persistent, Atomic, Multi-Worker Approvals ──────────

def test_approval_binds_args_user_session_and_single_use(tmp_path):
    store = SQLiteApprovalStore(str(tmp_path / "approvals.db"), secret_key=TEST_SECRET, default_ttl_seconds=60)
    args = {"service_name": "payments-api", "severity": "P1", "summary": "High 502 error rate"}
    issued = store.issue(user_id="alice", session_id="s1", tool_name="create_ticket", args=args)

    ok, reason = store.verify_and_consume(
        approval_id=issued["approval_id"],
        user_id="alice",
        session_id="s1",
        tool_name="create_ticket",
        args={**args, "severity": "P4"},
    )
    assert not ok and reason == "approval_arguments_mismatch"

    ok, reason = store.verify_and_consume(
        approval_id=issued["approval_id"],
        user_id="bob",
        session_id="s1",
        tool_name="create_ticket",
        args=args,
    )
    assert not ok and reason == "approval_user_or_session_mismatch"

    assert store.verify_and_consume(
        approval_id=issued["approval_id"],
        user_id="alice",
        session_id="s1",
        tool_name="create_ticket",
        args=args,
    ) == (True, "approved")
    assert store.verify_and_consume(
        approval_id=issued["approval_id"],
        user_id="alice",
        session_id="s1",
        tool_name="create_ticket",
        args=args,
    ) == (False, "approval_already_used")


def test_approval_concurrent_consumption_only_one_wins(tmp_path):
    db_file = str(tmp_path / "approvals.db")
    store = SQLiteApprovalStore(db_file, secret_key=TEST_SECRET, default_ttl_seconds=60)
    args = {"service_name": "payments-api", "severity": "P1", "summary": "Concurrent approval race"}
    issued = store.issue(user_id="alice", session_id="s1", tool_name="create_ticket", args=args)

    def worker(_):
        # Each worker uses its own store instance (simulates separate app workers!)
        worker_store = SQLiteApprovalStore(db_file, secret_key=TEST_SECRET)
        return worker_store.verify_and_consume(
            approval_id=issued["approval_id"],
            user_id="alice",
            session_id="s1",
            tool_name="create_ticket",
            args=args,
        )

    with ThreadPoolExecutor(max_workers=8) as ex:
        outcomes = list(ex.map(worker, range(8)))

    approved = [o for o in outcomes if o == (True, "approved")]
    rejected = [o for o in outcomes if not o[0]]
    assert len(approved) == 1
    assert len(rejected) == 7
    assert all(r[1] == "approval_already_used" for r in rejected)


def test_approval_persists_across_instances_and_expires(tmp_path):
    db_file = str(tmp_path / "approvals.db")
    writer = SQLiteApprovalStore(db_file, secret_key=TEST_SECRET)
    args = {"service_name": "payments-api", "severity": "P1", "summary": "Cross-worker test summary"}
    issued = writer.issue(user_id="alice", session_id="s1", tool_name="create_ticket", args=args, ttl_seconds=1)

    reader = SQLiteApprovalStore(db_file, secret_key=TEST_SECRET)
    time.sleep(1.1)
    assert reader.verify_and_consume(
        approval_id=issued["approval_id"],
        user_id="alice",
        session_id="s1",
        tool_name="create_ticket",
        args=args,
    ) == (False, "approval_expired")


def test_load_signing_key_fails_closed_when_stable_required(monkeypatch):
    monkeypatch.delenv("APPROVAL_SECRET_ARN", raising=False)
    monkeypatch.delenv("APPROVAL_SIGNING_KEY", raising=False)
    with pytest.raises(RuntimeError, match="APPROVAL_SECRET_ARN or APPROVAL_SIGNING_KEY"):
        load_signing_key(require_stable=True)


def test_dynamodb_approval_conditional_update_enforces_pending_and_expiry():
    mock_table = MagicMock()
    store = DynamoDBApprovalStore(table=mock_table, secret_key=TEST_SECRET)
    args = {"service_name": "payments-api", "severity": "P1", "summary": "Valid summary for test"}
    issued = store.issue(user_id="alice", session_id="s1", tool_name="create_ticket", args=args)

    put_item = mock_table.put_item.call_args.kwargs["Item"]
    mock_table.get_item.return_value = {"Item": put_item}

    ok, reason = store.verify_and_consume(
        approval_id=issued["approval_id"],
        user_id="alice",
        session_id="s1",
        tool_name="create_ticket",
        args=args,
    )
    assert ok and reason == "approved"
    cond = mock_table.update_item.call_args.kwargs["ConditionExpression"]
    assert "#s = :pending" in cond
    assert "user_id = :uid" in cond
    assert "session_id = :sid" in cond
    assert "tool_name = :tool" in cond
    assert "args_hash = :hash" in cond
    assert "expires_at > :now" in cond
    assert mock_table.update_item.call_args.kwargs["ExpressionAttributeValues"][":hash"] == canonical_args_hash(args)


# ── v3 Upgrade 3: Cognito / OIDC Auth Verification ─────────────────────────

def test_cognito_auth_fails_closed_without_config_or_token(monkeypatch):
    monkeypatch.setenv("AUTH_MODE", "cognito")
    monkeypatch.delenv("OIDC_ISSUER_URL", raising=False)
    monkeypatch.delenv("OIDC_CLIENT_ID", raising=False)
    with pytest.raises(AuthenticationError):
        authenticate_user(bearer_token=None)

    verifier = CognitoOIDCVerifier(
        issuer_url="https://cognito-idp.us-east-1.amazonaws.com/us-east-1_DEMO",
        client_id="demo-client-id",
        jwks_client=MagicMock(),
    )
    with pytest.raises(AuthenticationError, match="Missing authentication token"):
        verifier.verify_bearer_token("")


def test_local_demo_auth_uses_server_configured_user(monkeypatch):
    monkeypatch.setenv("AUTH_MODE", "local_demo")
    monkeypatch.setenv("LOCAL_DEMO_USER", "verified-demo@company.com")
    user = authenticate_user()
    assert user.user_id == "verified-demo@company.com"
    assert user.auth_provider == "local_demo"


# ── v3 Upgrades 4 & 5: Logical TTL Expiry + Recent-Tickets GSI ─────────────

def test_concurrent_idempotent_ticket_creation(tmp_path):
    store = SQLiteTicketStore(str(tmp_path / "test_tickets.db"))
    key = make_idempotency_key(
        user_id="alice",
        session_id="s1",
        service_name="payments-api",
        severity="P1",
        summary="Elevated 502 errors after deploy",
    )

    def worker(_):
        return store.create_atomic(
            idempotency_key=key,
            user_id="alice",
            service_name="payments-api",
            severity="P1",
            summary="Elevated 502 errors after deploy",
        )

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(worker, range(8)))

    created = [r for r in results if r["status"] == "created"]
    dupes = [r for r in results if r["status"] == "duplicate_prevented"]
    assert len(created) == 1
    assert len(dupes) == 7
    assert len({r["ticket"]["ticket_id"] for r in results}) == 1


def test_dynamodb_ticket_put_enforces_logical_expiry_and_queries_gsi():
    mock_table = MagicMock()
    store = DynamoDBTicketStore(table=mock_table)

    res = store.create_atomic(
        idempotency_key="abc123",
        user_id="alice",
        service_name="payments-api",
        severity="P1",
        summary="Elevated 502 errors after deploy",
    )
    assert res["status"] == "created"
    put_kwargs = mock_table.put_item.call_args.kwargs
    assert "attribute_not_exists(idempotency_key) OR expires_at <= :now" == put_kwargs["ConditionExpression"]
    assert put_kwargs["Item"]["entity_type"] == "TICKET"
    assert ":now" in put_kwargs["ExpressionAttributeValues"]

    mock_table.query.return_value = {"Items": [put_kwargs["Item"]]}
    recent = store.list_recent(limit=5)
    assert len(recent) == 1
    q_kwargs = mock_table.query.call_args.kwargs
    assert q_kwargs["IndexName"] == RECENT_TICKETS_GSI
    assert q_kwargs["ScanIndexForward"] is False
    mock_table.scan.assert_not_called()


# ── v2 Regressions: Validators, Backoff, StopReasons, BM25 Fallback ────────

def test_validator_rejects_bad_inputs():
    with pytest.raises(ValidationError):
        CreateTicketInput(service_name="billing-api", severity="P1", summary="Valid long summary here")
    with pytest.raises(ValidationError):
        CreateTicketInput(service_name="payments-api", severity="CRITICAL", summary="Valid long summary here")
    with pytest.raises(ValidationError):
        CreateTicketInput(service_name="payments-api", severity="P1", summary="short")
    with pytest.raises(ValidationError):
        CreateTicketInput(service_name="payments-api", severity="P1", summary="bad\x00summary text")


def test_backoff_retries_throttling_and_succeeds():
    mock_client = MagicMock()
    mock_client.converse.side_effect = [
        _client_error("ThrottlingException", "Rate exceeded"),
        _client_error("ServiceUnavailableException", "Temporary"),
        {"output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}}, "stopReason": "end_turn"},
    ]
    sleeps = []
    resp, retries = converse_with_retry(mock_client, {}, sleep_fn=sleeps.append)
    assert retries == 2
    assert len(sleeps) == 2
    assert resp["stopReason"] == "end_turn"


def test_access_denied_fails_fast_without_retry():
    mock_client = MagicMock()
    mock_client.converse.side_effect = _client_error("AccessDeniedException", "Forbidden")
    with pytest.raises(TerminalAgentError) as exc_info:
        converse_with_retry(mock_client, {}, sleep_fn=lambda _: None)
    assert exc_info.value.error_type == "access_denied"
    assert mock_client.converse.call_count == 1


def test_explicit_max_tokens_and_guardrail_stop_reasons():
    mock_client = MagicMock()
    mock_client.converse.return_value = {
        "output": {"message": {"role": "assistant", "content": [{"text": "Partial..."}]}},
        "stopReason": "max_tokens",
        "usage": {"inputTokens": 10, "outputTokens": 700},
    }
    res = run_agent("test", user_id="u1", session_id="s1", client=mock_client)
    assert res["status"] == "truncated_max_tokens"
    assert "truncated" in res["answer"].lower()

    mock_client.converse.return_value = {
        "output": {"message": {"role": "assistant", "content": []}},
        "stopReason": "guardrail_intervened",
        "usage": {"inputTokens": 10, "outputTokens": 0},
    }
    res2 = run_agent("test", user_id="u1", session_id="s1", client=mock_client)
    assert res2["status"] == "blocked_by_safety"


def test_bm25_runbook_search_fallback():
    searcher = HybridRunbookSearcher(enable_embeddings=False, enable_rerank=False)
    res = searcher.search("502 deploy ALB rollback", top_k=2)
    assert res["retrieval_mode"] == "bm25_fallback"
    assert res["matches"][0]["id"] == "rb-payments-502"
