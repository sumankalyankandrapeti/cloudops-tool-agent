import hashlib
import json
import os
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
import boto3
from botocore.exceptions import ClientError

IDEMPOTENCY_TTL_SECONDS = int(os.getenv("IDEMPOTENCY_TTL_DAYS", "7")) * 86400


def make_idempotency_key(
    *,
    user_id: str,
    session_id: str,
    service_name: str,
    severity: str,
    summary: str,
) -> str:
    payload = json.dumps(
        {
            "user_id": user_id,
            "session_id": session_id,
            "service_name": service_name.lower(),
            "severity": severity.upper(),
            "summary": " ".join(summary.lower().split()),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_ticket_id() -> str:
    return f"TKT-{uuid.uuid4().hex[:10].upper()}"


class DynamoDBTicketStore:
    """Production store: atomic conditional PutItem + UUID ticket ID + TTL retention.

    Table schema:
      - Partition key: idempotency_key (String)
      - TTL attribute: expires_at (Number, epoch seconds)
    """

    def __init__(self, table_name: str | None = None, region: str | None = None):
        self.table_name = table_name or os.environ["TICKETS_TABLE_NAME"]
        self.dynamodb = boto3.resource(
            "dynamodb", region_name=region or os.getenv("AWS_REGION", "us-east-1")
        )
        self.table = self.dynamodb.Table(self.table_name)

    def create_atomic(
        self,
        *,
        idempotency_key: str,
        user_id: str,
        service_name: str,
        severity: str,
        summary: str,
    ) -> dict:
        now_epoch = int(time.time())
        item = {
            "idempotency_key": idempotency_key,
            "ticket_id": make_ticket_id(),
            "user_id": user_id,
            "service_name": service_name,
            "severity": severity,
            "summary": summary,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "expires_at": now_epoch + IDEMPOTENCY_TTL_SECONDS,
        }
        try:
            self.table.put_item(
                Item=item,
                ConditionExpression="attribute_not_exists(idempotency_key)",
                ReturnValuesOnConditionCheckFailure="ALL_OLD",
            )
            return {"status": "created", "ticket": item}
        except ClientError as exc:
            err = exc.response.get("Error", {})
            if err.get("Code") == "ConditionalCheckFailedException":
                existing = exc.response.get("Attributes")
                if not existing:
                    existing = self.table.get_item(
                        Key={"idempotency_key": idempotency_key}
                    ).get("Item", {})
                return {"status": "duplicate_prevented", "ticket": existing}
            raise

    def list_recent(self, limit: int = 20) -> list[dict]:
        resp = self.table.scan(Limit=limit)
        return sorted(
            resp.get("Items", []),
            key=lambda x: x.get("created_at", ""),
            reverse=True,
        )


class SQLiteTicketStore:
    """Zero-cost local adapter enforcing atomic PRIMARY KEY uniqueness + TTL pruning."""

    def __init__(self, db_path: str = "tickets.db"):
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
                CREATE TABLE IF NOT EXISTS tickets (
                    idempotency_key TEXT PRIMARY KEY,
                    ticket_id TEXT UNIQUE NOT NULL,
                    user_id TEXT NOT NULL,
                    service_name TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at INTEGER NOT NULL
                )
                """
            )

    def create_atomic(
        self,
        *,
        idempotency_key: str,
        user_id: str,
        service_name: str,
        severity: str,
        summary: str,
    ) -> dict:
        now_epoch = int(time.time())
        expires_at = now_epoch + IDEMPOTENCY_TTL_SECONDS
        ticket_id = make_ticket_id()
        created_at = datetime.now(timezone.utc).isoformat()

        with self._connect() as conn:
            conn.execute("DELETE FROM tickets WHERE expires_at <= ?", (now_epoch,))
            try:
                conn.execute(
                    """
                    INSERT INTO tickets
                        (idempotency_key, ticket_id, user_id, service_name, severity, summary, created_at, expires_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        idempotency_key,
                        ticket_id,
                        user_id,
                        service_name,
                        severity,
                        summary,
                        created_at,
                        expires_at,
                    ),
                )
                return {
                    "status": "created",
                    "ticket": {
                        "idempotency_key": idempotency_key,
                        "ticket_id": ticket_id,
                        "user_id": user_id,
                        "service_name": service_name,
                        "severity": severity,
                        "summary": summary,
                        "created_at": created_at,
                        "expires_at": expires_at,
                    },
                }
            except sqlite3.IntegrityError:
                row = conn.execute(
                    "SELECT * FROM tickets WHERE idempotency_key = ?",
                    (idempotency_key,),
                ).fetchone()
                return {"status": "duplicate_prevented", "ticket": dict(row) if row else {}}

    def list_recent(self, limit: int = 20) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM tickets ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]


def get_ticket_store():
    if os.getenv("TICKET_BACKEND", "sqlite").lower() == "dynamodb":
        return DynamoDBTicketStore()
    return SQLiteTicketStore()
