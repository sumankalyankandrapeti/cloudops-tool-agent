import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import boto3
from botocore.exceptions import ClientError

APPROVAL_TTL_SECONDS = int(os.getenv("APPROVAL_TTL_SECONDS", "120"))


def canonical_args_hash(args: dict) -> str:
    canonical = json.dumps(args, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_signing_key(*, require_stable: bool = False) -> bytes:
    """Loads a stable HMAC signing key from AWS Secrets Manager or env var.

    Fail-closed when require_stable=True (e.g. APPROVAL_BACKEND=dynamodb) so
    multiple workers can never silently use mismatched ephemeral keys.
    """
    secret_arn = os.getenv("APPROVAL_SECRET_ARN")
    if secret_arn:
        region = os.getenv("AWS_REGION", "us-east-1")
        sm = boto3.client("secretsmanager", region_name=region)
        resp = sm.get_secret_value(SecretId=secret_arn)
        raw = resp.get("SecretString")
        if raw:
            try:
                parsed = json.loads(raw)
                key_val = parsed.get("signing_key") or parsed.get("key") or raw
            except json.JSONDecodeError:
                key_val = raw
            return key_val.encode("utf-8")
        if resp.get("SecretBinary"):
            return bytes(resp["SecretBinary"])
        raise RuntimeError(f"Secret '{secret_arn}' contained no SecretString or SecretBinary.")

    env_key = os.getenv("APPROVAL_SIGNING_KEY")
    if env_key:
        if len(env_key.encode("utf-8")) < 32 and require_stable:
            raise RuntimeError("APPROVAL_SIGNING_KEY must be at least 32 bytes in production.")
        return env_key.encode("utf-8")

    if require_stable:
        raise RuntimeError(
            "APPROVAL_SECRET_ARN or APPROVAL_SIGNING_KEY is required when "
            "APPROVAL_BACKEND=dynamodb (fail-closed to prevent mismatched worker keys)."
        )

    # Local single-process fallback only (dev/test mode)
    return secrets.token_bytes(32)


@dataclass
class ApprovalIssueResult:
    approval_id: str
    user_id: str
    session_id: str
    tool_name: str
    args: dict
    args_hash: str
    expires_at: int
    status: str = "PENDING"

    def to_dict(self) -> dict:
        return {
            "approval_id": self.approval_id,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "tool_name": self.tool_name,
            "args": self.args,
            "args_hash": self.args_hash,
            "expires_at": self.expires_at,
            "status": self.status,
        }


class _BaseApprovalStore:
    def __init__(self, secret_key: bytes, default_ttl_seconds: int = APPROVAL_TTL_SECONDS):
        self._secret = secret_key
        self._default_ttl = default_ttl_seconds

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

    def _verify_signature(self, record: dict) -> bool:
        expected_payload = self._payload(
            record["approval_id"],
            record["user_id"],
            record["session_id"],
            record["tool_name"],
            record["args_hash"],
            int(record["expires_at"]),
        )
        expected_sig = self._sign(expected_payload)
        return hmac.compare_digest(str(record.get("signature", "")), expected_sig)

    @staticmethod
    def _diagnose_rejection(
        record: dict | None,
        *,
        user_id: str,
        session_id: str,
        tool_name: str,
        actual_hash: str,
        now_epoch: int,
    ) -> str:
        if not record:
            return "unknown_approval"
        if record.get("status") != "PENDING":
            return "approval_already_used"
        if int(record.get("expires_at", 0)) <= now_epoch:
            return "approval_expired"
        if record.get("user_id") != user_id or record.get("session_id") != session_id:
            return "approval_user_or_session_mismatch"
        if record.get("tool_name") != tool_name:
            return "approval_tool_mismatch"
        if not hmac.compare_digest(str(record.get("args_hash", "")), actual_hash):
            return "approval_arguments_mismatch"
        return "approval_conflict"


class DynamoDBApprovalStore(_BaseApprovalStore):
    """Production approval store: DynamoDB persistence + atomic conditional consumption.

    Table schema (SEPARATE TTL lifecycle from tickets table!):
      - Partition key: approval_id (String)
      - TTL attribute: expires_at (Number, epoch seconds — short TTL, e.g. 120s)
    """

    def __init__(
        self,
        *,
        table_name: str | None = None,
        region: str | None = None,
        secret_key: bytes | None = None,
        default_ttl_seconds: int = APPROVAL_TTL_SECONDS,
        table=None,
    ):
        key = secret_key or load_signing_key(require_stable=True)
        super().__init__(secret_key=key, default_ttl_seconds=default_ttl_seconds)
        if table is not None:
            self.table = table
            self.table_name = getattr(table, "name", table_name or "mock-approvals")
        else:
            self.table_name = table_name or os.environ["APPROVALS_TABLE_NAME"]
            dynamodb = boto3.resource(
                "dynamodb", region_name=region or os.getenv("AWS_REGION", "us-east-1")
            )
            self.table = dynamodb.Table(self.table_name)

    def issue(
        self,
        *,
        user_id: str,
        session_id: str,
        tool_name: str,
        args: dict,
        ttl_seconds: int | None = None,
    ) -> dict:
        now_epoch = int(time.time())
        approval_id = f"apr_{secrets.token_hex(12)}"
        expires_at = now_epoch + (ttl_seconds or self._default_ttl)
        args_hash = canonical_args_hash(args)
        payload = self._payload(approval_id, user_id, session_id, tool_name, args_hash, expires_at)
        signature = self._sign(payload)

        item = {
            "approval_id": approval_id,
            "signature": signature,
            "user_id": user_id,
            "session_id": session_id,
            "tool_name": tool_name,
            "args_hash": args_hash,
            "args_json": json.dumps(args, sort_keys=True),
            "status": "PENDING",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "expires_at": expires_at,
        }
        self.table.put_item(
            Item=item,
            ConditionExpression="attribute_not_exists(approval_id)",
        )
        return ApprovalIssueResult(
            approval_id=approval_id,
            user_id=user_id,
            session_id=session_id,
            tool_name=tool_name,
            args=args,
            args_hash=args_hash,
            expires_at=expires_at,
        ).to_dict()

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

        record = self.table.get_item(
            Key={"approval_id": approval_id}, ConsistentRead=True
        ).get("Item")
        if not record:
            return False, "unknown_approval"

        if not self._verify_signature(record):
            return False, "approval_signature_invalid"

        now_epoch = int(time.time())
        actual_hash = canonical_args_hash(args)

        # ATOMIC conditional transition: PENDING -> CONSUMED
        # Only ONE concurrent worker across all instances can succeed!
        try:
            self.table.update_item(
                Key={"approval_id": approval_id},
                UpdateExpression="SET #s = :consumed, consumed_at = :now",
                ConditionExpression=(
                    "#s = :pending AND user_id = :uid AND session_id = :sid "
                    "AND tool_name = :tool AND args_hash = :hash AND expires_at > :now"
                ),
                ExpressionAttributeNames={"#s": "status"},
                ExpressionAttributeValues={
                    ":consumed": "CONSUMED",
                    ":pending": "PENDING",
                    ":uid": user_id,
                    ":sid": session_id,
                    ":tool": tool_name,
                    ":hash": actual_hash,
                    ":now": now_epoch,
                },
                ReturnValuesOnConditionCheckFailure="ALL_OLD",
            )
            return True, "approved"
        except ClientError as exc:
            err = exc.response.get("Error", {})
            if err.get("Code") == "ConditionalCheckFailedException":
                latest = exc.response.get("Attributes") or self.table.get_item(
                    Key={"approval_id": approval_id}, ConsistentRead=True
                ).get("Item")
                reason = self._diagnose_rejection(
                    latest,
                    user_id=user_id,
                    session_id=session_id,
                    tool_name=tool_name,
                    actual_hash=actual_hash,
                    now_epoch=now_epoch,
                )
                return False, reason
            raise


class SQLiteApprovalStore(_BaseApprovalStore):
    """Persistent local store (survives restarts & multi-worker threads via atomic UPDATE)."""

    def __init__(
        self,
        db_path: str = "approvals.db",
        *,
        secret_key: bytes | None = None,
        default_ttl_seconds: int = APPROVAL_TTL_SECONDS,
    ):
        key = secret_key or load_signing_key(require_stable=False)
        super().__init__(secret_key=key, default_ttl_seconds=default_ttl_seconds)
        self.db_path = Path(db_path)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS approvals (
                    approval_id TEXT PRIMARY KEY,
                    signature TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    args_hash TEXT NOT NULL,
                    args_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    consumed_at INTEGER,
                    expires_at INTEGER NOT NULL
                )
                """
            )

    def issue(
        self,
        *,
        user_id: str,
        session_id: str,
        tool_name: str,
        args: dict,
        ttl_seconds: int | None = None,
    ) -> dict:
        now_epoch = int(time.time())
        approval_id = f"apr_{secrets.token_hex(12)}"
        expires_at = now_epoch + (ttl_seconds or self._default_ttl)
        args_hash = canonical_args_hash(args)
        payload = self._payload(approval_id, user_id, session_id, tool_name, args_hash, expires_at)
        signature = self._sign(payload)
        created_at = datetime.now(timezone.utc).isoformat()

        with self._connect() as conn:
            # Opportunistically purge long-expired records
            conn.execute("DELETE FROM approvals WHERE expires_at <= ?", (now_epoch - 3600,))
            conn.execute(
                """
                INSERT INTO approvals (
                    approval_id, signature, user_id, session_id, tool_name,
                    args_hash, args_json, status, created_at, expires_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?)
                """,
                (
                    approval_id,
                    signature,
                    user_id,
                    session_id,
                    tool_name,
                    args_hash,
                    json.dumps(args, sort_keys=True),
                    created_at,
                    expires_at,
                ),
            )
        return ApprovalIssueResult(
            approval_id=approval_id,
            user_id=user_id,
            session_id=session_id,
            tool_name=tool_name,
            args=args,
            args_hash=args_hash,
            expires_at=expires_at,
        ).to_dict()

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

        now_epoch = int(time.time())
        actual_hash = canonical_args_hash(args)

        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            record = dict(row) if row else None
            if not record:
                return False, "unknown_approval"

            if not self._verify_signature(record):
                return False, "approval_signature_invalid"

            # Atomic conditional transition: ONLY ONE concurrent caller gets rowcount == 1!
            cursor = conn.execute(
                """
                UPDATE approvals
                SET status = 'CONSUMED', consumed_at = ?
                WHERE approval_id = ?
                  AND status = 'PENDING'
                  AND user_id = ?
                  AND session_id = ?
                  AND tool_name = ?
                  AND args_hash = ?
                  AND expires_at > ?
                """,
                (now_epoch, approval_id, user_id, session_id, tool_name, actual_hash, now_epoch),
            )
            if cursor.rowcount == 1:
                return True, "approved"

            # Re-read latest state for accurate rejection reason
            latest_row = conn.execute(
                "SELECT * FROM approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            latest = dict(latest_row) if latest_row else None
            reason = self._diagnose_rejection(
                latest,
                user_id=user_id,
                session_id=session_id,
                tool_name=tool_name,
                actual_hash=actual_hash,
                now_epoch=now_epoch,
            )
            return False, reason


def get_approval_store():
    backend = os.getenv("APPROVAL_BACKEND", "sqlite").lower()
    if backend == "dynamodb":
        return DynamoDBApprovalStore()
    return SQLiteApprovalStore()
