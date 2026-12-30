import hashlib
import hmac
import json
import os
import secrets
import time
from dataclasses import dataclass


def canonical_args_hash(args: dict) -> str:
    canonical = json.dumps(args, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class ApprovalRecord:
    approval_id: str
    signature: str
    user_id: str
    session_id: str
    tool_name: str
    args_hash: str
    expires_at: float
    consumed: bool = False


class ApprovalManager:
    """Binds human approval to exact tool, arguments, user, session, short TTL & single use."""

    def __init__(self, secret_key: bytes | None = None, default_ttl_seconds: int = 120):
        env_key = os.getenv("APPROVAL_SIGNING_KEY")
        self._secret = secret_key or (env_key.encode("utf-8") if env_key else secrets.token_bytes(32))
        self._default_ttl = default_ttl_seconds
        self._records: dict[str, ApprovalRecord] = {}

    def _sign(self, payload: str) -> str:
        return hmac.new(self._secret, payload.encode("utf-8"), hashlib.sha256).hexdigest()

    @staticmethod
    def _payload(
        approval_id: str,
        user_id: str,
        session_id: str,
        tool_name: str,
        args_hash: str,
        expires_at: int,
    ) -> str:
        return f"{approval_id}|{user_id}|{session_id}|{tool_name}|{args_hash}|{expires_at}"

    def issue(
        self,
        *,
        user_id: str,
        session_id: str,
        tool_name: str,
        args: dict,
        ttl_seconds: int | None = None,
    ) -> dict:
        approval_id = f"apr_{secrets.token_hex(8)}"
        expires_at = int(time.time()) + (ttl_seconds or self._default_ttl)
        args_hash = canonical_args_hash(args)
        payload = self._payload(approval_id, user_id, session_id, tool_name, args_hash, expires_at)
        sig = self._sign(payload)

        self._records[approval_id] = ApprovalRecord(
            approval_id=approval_id,
            signature=sig,
            user_id=user_id,
            session_id=session_id,
            tool_name=tool_name,
            args_hash=args_hash,
            expires_at=expires_at,
        )
        return {
            "approval_id": approval_id,
            "user_id": user_id,
            "session_id": session_id,
            "tool_name": tool_name,
            "args": args,
            "args_hash": args_hash,
            "expires_at": expires_at,
        }

    def verify_and_consume(
        self,
        *,
        approval_id: str | None,
        user_id: str,
        session_id: str,
        tool_name: str,
        args: dict,
    ) -> tuple[bool, str]:
        if not approval_id:
            return False, "missing_approval"

        record = self._records.get(approval_id)
        if not record:
            return False, "unknown_approval"

        if record.consumed:
            return False, "approval_already_used"

        if time.time() > record.expires_at:
            return False, "approval_expired"

        if record.user_id != user_id or record.session_id != session_id:
            return False, "approval_user_or_session_mismatch"

        if record.tool_name != tool_name:
            return False, "approval_tool_mismatch"

        actual_hash = canonical_args_hash(args)
        if not hmac.compare_digest(record.args_hash, actual_hash):
            return False, "approval_arguments_mismatch"

        expected_payload = self._payload(
            record.approval_id,
            record.user_id,
            record.session_id,
            record.tool_name,
            record.args_hash,
            int(record.expires_at),
        )
        expected_sig = self._sign(expected_payload)
        if not hmac.compare_digest(record.signature, expected_sig):
            return False, "approval_signature_invalid"

        # Single-use: consume immediately before executing side effect
        record.consumed = True
        return True, "approved"
