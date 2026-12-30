import os
from pydantic import ValidationError
from approval import ApprovalManager
from runbook_search import HybridRunbookSearcher
from ticket_store import get_ticket_store, make_idempotency_key
from validators import (
    APPROVED_SERVICES,
    CreateTicketInput,
    RunbookSearchInput,
    ServiceMetricsInput,
)

APPROVALS = ApprovalManager(default_ttl_seconds=120)
TICKET_STORE = get_ticket_store()
RUNBOOK_SEARCHER = HybridRunbookSearcher(
    region=os.getenv("AWS_REGION", "us-east-1"),
    enable_embeddings=os.getenv("ENABLE_EMBEDDINGS", "true").lower() == "true",
    enable_rerank=os.getenv("ENABLE_RERANK", "true").lower() == "true",
)

ACTIVE_INCIDENTS = [
    {
        "incident_id": "INC-1042",
        "service": "payments-api",
        "severity": "P1",
        "summary": "Elevated 502 errors and latency spike after deploy v2.5.0",
    },
    {
        "incident_id": "INC-1043",
        "service": "search-service",
        "severity": "P3",
        "summary": "Slight cache miss increase in us-east-1",
    },
]

SERVICE_METRICS = {
    "payments-api": {
        "status": "degraded",
        "error_rate_pct": 4.8,
        "p95_latency_ms": 1620,
        "cpu_pct": 78,
        "last_deploy": "v2.5.0 (18 minutes ago)",
    },
    "auth-api": {
        "status": "healthy",
        "error_rate_pct": 0.1,
        "p95_latency_ms": 95,
        "cpu_pct": 31,
        "last_deploy": "v1.12.4 (3 days ago)",
    },
    "search-service": {
        "status": "warning",
        "error_rate_pct": 0.9,
        "p95_latency_ms": 480,
        "cpu_pct": 64,
        "last_deploy": "v3.1.0 (6 hours ago)",
    },
}

TOOL_CONFIG = {
    "tools": [
        {
            "toolSpec": {
                "name": "list_active_incidents",
                "description": "List all currently active production incidents. Use first when asked what is broken.",
                "inputSchema": {"json": {"type": "object", "properties": {}}},
            }
        },
        {
            "toolSpec": {
                "name": "get_service_metrics",
                "description": "Fetch live health metrics for one approved microservice.",
                "inputSchema": {
                    "json": {
                        "type": "object",
                        "properties": {
                            "service_name": {
                                "type": "string",
                                "description": f"Approved service name: {', '.join(sorted(APPROVED_SERVICES))}",
                            }
                        },
                        "required": ["service_name"],
                    }
                },
            }
        },
        {
            "toolSpec": {
                "name": "search_runbook",
                "description": "Hybrid BM25 + semantic search with reranking across internal incident runbooks.",
                "inputSchema": {
                    "json": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Symptom, service name, or error keywords",
                            }
                        },
                        "required": ["query"],
                    }
                },
            }
        },
        {
            "toolSpec": {
                "name": "create_ticket",
                "description": "Create an incident ticket. Requires single-use human approval bound to exact arguments.",
                "inputSchema": {
                    "json": {
                        "type": "object",
                        "properties": {
                            "service_name": {"type": "string"},
                            "severity": {"type": "string", "enum": ["P1", "P2", "P3", "P4"]},
                            "summary": {"type": "string"},
                        },
                        "required": ["service_name", "severity", "summary"],
                    }
                },
            }
        },
    ]
}


def execute_tool(
    name: str,
    tool_input: dict,
    *,
    user_id: str,
    session_id: str,
    approval_id: str | None = None,
) -> dict:
    try:
        if name == "list_active_incidents":
            return {"count": len(ACTIVE_INCIDENTS), "incidents": ACTIVE_INCIDENTS}

        if name == "get_service_metrics":
            validated = ServiceMetricsInput.model_validate(tool_input)
            return {"service": validated.service_name, **SERVICE_METRICS[validated.service_name]}

        if name == "search_runbook":
            validated = RunbookSearchInput.model_validate(tool_input)
            return RUNBOOK_SEARCHER.search(validated.query, top_k=2)

        if name == "create_ticket":
            validated = CreateTicketInput.model_validate(tool_input)
            args = validated.model_dump()

            ok, reason = APPROVALS.verify_and_consume(
                approval_id=approval_id,
                user_id=user_id,
                session_id=session_id,
                tool_name="create_ticket",
                args=args,
            )
            if not ok:
                return {
                    "status": "approval_required",
                    "reason": reason,
                    "proposed_action": {"tool_name": "create_ticket", "args": args},
                    "message": (
                        "Ticket creation paused. Exact single-use human approval bound to these "
                        "exact arguments is required before executing create_ticket."
                    ),
                }

            idem_key = make_idempotency_key(user_id=user_id, session_id=session_id, **args)
            return TICKET_STORE.create_atomic(
                idempotency_key=idem_key,
                user_id=user_id,
                **args,
            )

        return {
            "recoverable_error": True,
            "error": f"Unknown tool '{name}'.",
            "hint": "Use only tools declared in TOOL_CONFIG.",
        }
    except ValidationError as exc:
        return {
            "recoverable_error": True,
            "error": "Tool input validation failed.",
            "approved_services": sorted(APPROVED_SERVICES),
            "details": [e["msg"] for e in exc.errors()],
            "hint": "Fix the invalid fields and retry the tool call.",
        }
    except Exception as exc:
        return {
            "recoverable_error": False,
            "terminal_error": True,
            "error": f"Unexpected tool execution failure: {exc}",
        }
