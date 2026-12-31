import hashlib
import json
import os
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
import boto3
from boto3.dynamodb.conditions import Attr, Key
from botocore.exceptions import ClientError

IDEMPOTENCY_TTL_SECONDS = int(os.getenv("IDEMPOTENCY_TTL_DAYS", "7")) * 86400
RECENT_TICKETS_GSI = os.getenv("RECENT_TICKETS_GSI", "RecentTicketsIndex")
TICKET_ENTITY_TYPE = "TICKET"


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
    """Production store: conditional atomic PutItem + logical TTL expiry + GSI recent query.

    Table schema:
      - Primary Key: idempotency_key (String)
      - TTL attribute: expires_at (Number, epoch seconds) — asynchronous cleanup only!
      - Global Secondary Index: RecentTicketsIndex
          • Partition key: entity_type (String, constant 'TICKET' for moderate volume)
          • Sort key: created_at (String, ISO-8601 UTC timestamp)

    Note: For >1,000 writes/sec, shard entity_type by date/bucket (e.g. TICKET#YYYY-MM-DD).
    """

    def __init__(
        self,
        table_name: str | None = None,
        region: str | None = None,
        table=None,
    ):
        if table is not None:
            self.table = table
            self.table_name = getattr(table, "name", table_name or "mock-tickets")
        else:
            self.table_name = table_name or os.environ["TICKETS_TABLE_NAME"]
            dynamodb = boto3.resource(
                "dynamodb", region_name=region or os.getenv("AWS_REGION", "us-east-1")
            )
            self.table = dynamodb.Table(self.table_name)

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
            "entity_type": TICKET_ENTITY_TYPE,
            "ticket_id": make_ticket_id(),
            "user_id": user_id,
            "service_name": service_name,
            "severity": severity,
            "summary": summary,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "expires_at": now_epoch + IDEMPOTENCY_TTL_SECONDS,
        }
        # Enforce logical expiry right in the condition because DynamoDB TTL deletion is async!
        # Allows atomic replacement if an old expired item has not yet been swept physically.
        try:
            self.table.put_item(
                Item=item,
                ConditionExpression="attribute_not_exists(idempotency_key) OR expires_at <= :now",
                ExpressionAttributeValues={":now": now_epoch},
                ReturnValuesOnConditionCheckFailure="ALL_OLD",
            )
            return {"status": "created", "ticket": item}
        except ClientError as exc:
            err = exc.response.get("Error", {})
            if err.get("Code") == "ConditionalCheckFailedException":
                existing = exc.response.get("Attributes")
                if not existing:
                    existing = self.table.get_item(
                        Key={"idempotency_key": idempotency_key}, ConsistentRead=True
                    ).get("Item", {})
                return {"status": "duplicate_prevented", "ticket": existing}
            raise

    def list_recent(self, limit: int = 20) -> list[dict]:
        """Globally ordered recent tickets via GSI Query (never table.scan!)."""
        now_epoch = int(time.time())
        items: list[dict] = []
        query_kwargs = {
            "IndexName": RECENT_TICKETS_GSI,
            "KeyConditionExpression": Key("entity_type").eq(TICKET_ENTITY_TYPE),
            "FilterExpression": Attr("expires_at").gt(now_epoch),
            "ScanIndexForward": False,
            "Limit": max(limit * 2, limit),  # headroom for any async TTL-pending items
        }

        while len(items) < limit:
            resp = self.table.query(**query_kwargs)
            items.extend(resp.get("Items", []))
            last_key = resp.get("LastEvaluatedKey")
            if not last_key:
                break
            query_kwargs["ExclusiveStartKey"] = last_key

        return items[:limit]


class SQLiteTicketStore:
    """Zero-cost local adapter enforcing atomic uniqueness, logical TTL expiry & indexed recents."""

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
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_tickets_created_at ON tickets(created_at DESC)"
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
            # Logical expiry replacement happens atomically inside the transaction
            conn.execute(
                "DELETE FROM tickets WHERE idempotency_key = ? AND expires_at <= ?",
                (idempotency_key, now_epoch),
            )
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
        now_epoch = int(time.time())
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM tickets WHERE expires_at > ? ORDER BY created_at DESC LIMIT ?",
                (now_epoch, limit),
            ).fetchall()
        return [dict(r) for r in rows]


def get_ticket_store():
    if os.getenv("TICKET_BACKEND", "sqlite").lower() == "dynamodb":
        return DynamoDBTicketStore()
    return SQLiteTicketStore()
