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
from approval import ApprovalManager
from runbook_search import HybridRunbookSearcher
from ticket_store import SQLiteTicketStore, make_idempotency_key
from validators import CreateTicketInput


def _client_error(code: str, message: str = "err") -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": message}}, "Converse")


def test_approval_binds_args_user_session_and_single_use():
    mgr = ApprovalManager(default_ttl_seconds=60)
    args = {"service_name": "payments-api", "severity": "P1", "summary": "High 502 error rate"}
    issued = mgr.issue(user_id="alice", session_id="s1", tool_name="create_ticket", args=args)

    # Tampered argument rejected
    ok, reason = mgr.verify_and_consume(
        approval_id=issued["approval_id"],
        user_id="alice",
        session_id="s1",
        tool_name="create_ticket",
        args={**args, "severity": "P4"},
    )
    assert not ok and reason == "approval_arguments_mismatch"

    # Different user rejected
    ok, reason = mgr.verify_and_consume(
        approval_id=issued["approval_id"],
        user_id="bob",
        session_id="s1",
        tool_name="create_ticket",
        args=args,
    )
    assert not ok and reason == "approval_user_or_session_mismatch"

    # Exact match succeeds once; replay fails
    assert mgr.verify_and_consume(
        approval_id=issued["approval_id"],
        user_id="alice",
        session_id="s1",
        tool_name="create_ticket",
        args=args,
    ) == (True, "approved")
    assert mgr.verify_and_consume(
        approval_id=issued["approval_id"],
        user_id="alice",
        session_id="s1",
        tool_name="create_ticket",
        args=args,
    ) == (False, "approval_already_used")


def test_approval_expires():
    mgr = ApprovalManager()
    args = {"service_name": "payments-api", "severity": "P1", "summary": "High 502 error rate"}
    issued = mgr.issue(user_id="alice", session_id="s1", tool_name="create_ticket", args=args, ttl_seconds=1)
    time.sleep(1.1)
    assert mgr.verify_and_consume(
        approval_id=issued["approval_id"],
        user_id="alice",
        session_id="s1",
        tool_name="create_ticket",
        args=args,
    ) == (False, "approval_expired")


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
