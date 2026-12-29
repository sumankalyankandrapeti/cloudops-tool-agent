import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

TICKETS_FILE = Path("tickets.json")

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

RUNBOOKS = [
    {
        "service": "payments-api",
        "topic": "502 errors and high latency after deploy",
        "steps": (
            "1. Confirm error_rate_pct > 2% and recent deploy within 30 minutes. "
            "2. Check DB connection pool saturation in CloudWatch. "
            "3. Shift ALB traffic back to previous Blue target group (v2.4.9). "
            "4. Open a P1 incident ticket with deploy version and metrics."
        ),
    },
    {
        "service": "search-service",
        "topic": "cache miss increase",
        "steps": (
            "1. Check Redis eviction count and TTL settings. "
            "2. Monitor for 15 minutes; escalate only if error_rate_pct > 2%."
        ),
    },
]


def _load_tickets() -> dict:
    if not TICKETS_FILE.exists():
        return {}
    return json.loads(TICKETS_FILE.read_text(encoding="utf-8"))


def _save_tickets(data: dict) -> None:
    TICKETS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


def list_active_incidents() -> dict:
    return {"count": len(ACTIVE_INCIDENTS), "incidents": ACTIVE_INCIDENTS}


def get_service_metrics(service_name: str) -> dict:
    key = service_name.strip().lower()
    if key not in SERVICE_METRICS:
        # Structured error hint lets the agent recover gracefully on its next step!
        return {
            "error": f"Unknown service '{service_name}'.",
            "valid_services": sorted(SERVICE_METRICS.keys()),
            "hint": "Call get_service_metrics again using one of valid_services.",
        }
    return {"service": key, **SERVICE_METRICS[key]}


def search_runbook(query: str) -> dict:
    tokens = set(query.lower().split())
    matches = []
    for rb in RUNBOOKS:
        haystack = f"{rb['service']} {rb['topic']} {rb['steps']}".lower()
        score = sum(1 for t in tokens if t in haystack)
        if score > 0:
            matches.append((score, rb))
    matches.sort(key=lambda x: x[0], reverse=True)
    if not matches:
        return {"matches": [], "message": "No matching runbook found."}
    return {"matches": [m[1] for m in matches[:2]]}


def create_ticket(service_name: str, severity: str, summary: str, allow_write: bool = False) -> dict:
    # CRITICAL: Authorization comes from server-side app state, NEVER from model args!
    if not allow_write:
        return {
            "status": "blocked_needs_approval",
            "message": (
                "Ticket creation was paused because write approval is disabled. "
                "Present the proposed ticket details to the user and ask them to enable "
                "'Approve write actions (create_ticket)' in the sidebar."
            ),
            "proposed_ticket": {
                "service_name": service_name,
                "severity": severity,
                "summary": summary,
            },
        }

    # Idempotency key prevents duplicate tickets if an agent retries the same action
    raw_key = json.dumps(
        {"service": service_name.lower(), "severity": severity.upper(), "summary": summary.strip().lower()},
        sort_keys=True,
    )
    idem_key = hashlib.sha256(raw_key.encode()).hexdigest()[:12]

    tickets = _load_tickets()
    if idem_key in tickets:
        return {"status": "duplicate_prevented", "ticket": tickets[idem_key]}

    ticket = {
        "ticket_id": f"TKT-{len(tickets) + 101}",
        "idempotency_key": idem_key,
        "service_name": service_name.lower(),
        "severity": severity.upper(),
        "summary": summary.strip(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    tickets[idem_key] = ticket
    _save_tickets(tickets)
    return {"status": "created", "ticket": ticket}


# Tool schemas sent to Bedrock Converse API
TOOL_CONFIG = {
    "tools": [
        {
            "toolSpec": {
                "name": "list_active_incidents",
                "description": "List all currently active production incidents. Use first when the user asks what is broken or ongoing.",
                "inputSchema": {"json": {"type": "object", "properties": {}}},
            }
        },
        {
            "toolSpec": {
                "name": "get_service_metrics",
                "description": "Fetch live health status, error rate, p95 latency, CPU, and last deploy for a single microservice.",
                "inputSchema": {
                    "json": {
                        "type": "object",
                        "properties": {
                            "service_name": {
                                "type": "string",
                                "description": "Exact lowercase microservice name, e.g. payments-api",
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
                "description": "Search internal incident runbooks for recommended troubleshooting and rollback steps.",
                "inputSchema": {
                    "json": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Service name and symptom keywords, e.g. payments-api 502 latency",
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
                "description": "Create an incident ticket. Only call when the user explicitly requests opening a ticket or runbook requires escalation.",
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


def execute_tool(name: str, tool_input: dict, allow_write: bool) -> dict:
    if name == "list_active_incidents":
        return list_active_incidents()
    if name == "get_service_metrics":
        return get_service_metrics(tool_input.get("service_name", ""))
    if name == "search_runbook":
        return search_runbook(tool_input.get("query", ""))
    if name == "create_ticket":
        return create_ticket(
            service_name=tool_input.get("service_name", "unknown"),
            severity=tool_input.get("severity", "P3"),
            summary=tool_input.get("summary", ""),
            allow_write=allow_write,
        )
    return {"error": f"Unknown tool '{name}'."}