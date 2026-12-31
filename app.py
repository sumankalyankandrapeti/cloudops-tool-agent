import os
import uuid
import streamlit as st
from agent import run_agent
from auth import AuthenticationError, authenticate_user
from tools import APPROVALS, TICKET_STORE, execute_tool

st.set_page_config(page_title="CloudOps AI Agent v3 (Production Hardened)", page_icon="🛡️", layout="wide")
st.title("🛡️ CloudOps Incident Helper Agent — v3 Production Hardened")
st.caption(
    "Verified Cognito/OIDC Auth · Persistent Atomic Approvals (DynamoDB/SQLite) · "
    "Logical TTL Expiry · Recent-Tickets GSI · Backoff + StopReason · Hybrid RAG · Pydantic"
)

if "session_id" not in st.session_state:
    st.session_state.session_id = f"sess_{uuid.uuid4().hex[:8]}"
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_prompt" not in st.session_state:
    st.session_state.last_prompt = ""
if "issued_approval" not in st.session_state:
    st.session_state.issued_approval = None

auth_mode = os.getenv("AUTH_MODE", "local_demo").lower()

with st.sidebar:
    st.header("Authentication & Backends")

    bearer_token = None
    if auth_mode in {"cognito", "oidc"}:
        # In production behind ALB/reverse proxy, pass the verified Authorization header
        bearer_token = st.text_input("Cognito / OIDC Bearer Token", type="password")
        st.caption("Identity is derived strictly from the verified JWT (`sub` / `email`).")
    else:
        st.warning(
            "**Local Demo Auth Mode** (`AUTH_MODE=local_demo`). "
            "Identity is fixed server-side (no editable user ID field). "
            "Set `AUTH_MODE=cognito` with `OIDC_ISSUER_URL` & `OIDC_CLIENT_ID` for SSO."
        )

    try:
        current_user = authenticate_user(bearer_token=bearer_token)
    except AuthenticationError as exc:
        st.error(f"Authentication required: {exc}")
        st.stop()

    st.success(f"Signed in as: `{current_user.email}`")
    st.code(
        f"user_id: {current_user.user_id}\n"
        f"provider: {current_user.auth_provider}\n"
        f"session_id: {st.session_state.session_id}\n"
        f"approval_backend: {os.getenv('APPROVAL_BACKEND', 'sqlite')}\n"
        f"ticket_backend: {os.getenv('TICKET_BACKEND', 'sqlite')}"
    )

    model_id = st.selectbox("Bedrock Model", ["amazon.nova-lite-v1:0", "amazon.nova-micro-v1:0"])
    max_steps = st.slider("MAX_STEPS Circuit Breaker", 2, 10, 6)
    if st.button("New Session"):
        st.session_state.session_id = f"sess_{uuid.uuid4().hex[:8]}"
        st.session_state.last_result = None
        st.session_state.issued_approval = None
        st.rerun()

examples = [
    "Investigate the P1 incident on payments-api, search the runbook, and open a P1 ticket.",
    "Check metrics for billing-api.",
    "Search runbooks for elevated latency and cache evictions.",
]
choice = st.selectbox("Quick demo prompt:", ["(custom)"] + examples)
prompt = st.text_area("Ask the agent:", value="" if choice == "(custom)" else choice, height=85)

if st.button("Run Agent", type="primary") and prompt.strip():
    st.session_state.issued_approval = None
    st.session_state.last_prompt = prompt.strip()
    with st.spinner("Running hardened agent loop..."):
        st.session_state.last_result = run_agent(
            user_prompt=prompt.strip(),
            user_id=current_user.user_id,
            session_id=st.session_state.session_id,
            model_id=model_id,
            max_steps=max_steps,
        )

result = st.session_state.last_result
if result:
    col_ans, col_trace = st.columns([1.25, 1])

    with col_ans:
        st.subheader(f"Agent Output  ·  `status={result['status']}`")
        if result["status"] == "completed":
            st.markdown(result["answer"])
        elif result["status"] == "truncated_max_tokens":
            st.warning(result["answer"])
        elif result["status"] in {"terminal_error", "blocked_by_safety"}:
            st.error(result["answer"])
        else:
            st.warning(result["answer"])

        st.caption(
            f"Steps: {result['steps_used']} · Input tokens: {result['input_tokens']} · "
            f"Output tokens: {result['output_tokens']}"
        )

        # Persistent, atomic, single-use, 120s expiring approval card
        pending = result.get("pending_approval")
        if pending:
            st.divider()
            st.warning(
                "⏸️ **Atomic Single-Use Approval Required**\n\n"
                "Stored persistently in the approval backend and transitioned atomically "
                "`PENDING → CONSUMED` for **these exact arguments**, verified "
                f"`user_id` (`{current_user.user_id}`), and `session_id` (`{st.session_state.session_id}`)."
            )
            st.json(pending)

            c1, c2 = st.columns(2)
            with c1:
                if st.button("✅ Approve & Execute This Exact Ticket", type="primary"):
                    approval = APPROVALS.issue(
                        user_id=current_user.user_id,
                        session_id=st.session_state.session_id,
                        tool_name=pending["tool_name"],
                        args=pending["args"],
                    )
                    exec_res = execute_tool(
                        pending["tool_name"],
                        pending["args"],
                        user_id=current_user.user_id,
                        session_id=st.session_state.session_id,
                        approval_id=approval["approval_id"],
                    )
                    st.session_state.issued_approval = exec_res
            with c2:
                if st.button("❌ Reject"):
                    st.session_state.issued_approval = {"status": "rejected_by_human"}

        if st.session_state.issued_approval:
            st.subheader("Approved Execution Result")
            st.json(st.session_state.issued_approval)
            if st.session_state.issued_approval.get("status") == "created":
                st.caption(
                    f"Ticket TTL expires_at=`{st.session_state.issued_approval['ticket']['expires_at']}` "
                    "(logical expiry enforced in PutItem condition, independent of async TTL sweep)."
                )

    with col_trace:
        st.subheader("Live Execution Trace")
        for item in result["trace"]:
            if item["type"] == "tool_call":
                label = (
                    f"Step {item['step']} · 🔧 {item['tool']} "
                    f"({item['tool_ms']} ms · retries={item.get('retries', 0)})"
                )
                with st.expander(label, expanded=True):
                    st.markdown("**Input:**")
                    st.json(item["input"])
                    st.markdown("**Output:**")
                    st.json(item["output"])
            elif item["type"] == "final_answer":
                st.success(f"Step {item['step']} · ✅ {item['stop_reason']} ({item['llm_ms']} ms)")
            elif item["type"] in {"truncated", "blocked"}:
                st.warning(f"Step {item['step']} · ⚠️ {item['stop_reason']} ({item['llm_ms']} ms)")
            else:
                st.error(f"Step {item['step']} · 🛑 {item.get('error_type', item['type'])}")

st.divider()
with st.expander("Recent Tickets (Indexed GSI / SQLite Query)"):
    recent = TICKET_STORE.list_recent(limit=10)
    if recent:
        st.dataframe(recent, use_container_width=True)
    else:
        st.caption("No unexpired tickets stored yet.")
