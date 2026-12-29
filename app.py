import streamlit as st
from agent import run_agent

st.set_page_config(page_title="CloudOps AI Agent", page_icon="🤖", layout="wide")
st.title("🤖 CloudOps Incident Helper Agent (From Scratch)")
st.caption("Bedrock Converse API · Typed Tool Schemas · Max-Step Breaker · Idempotency · Human Approval")

with st.sidebar:
    st.header("Agent Safety Controls")
    model_id = st.selectbox("Model", ["amazon.nova-lite-v1:0", "amazon.nova-micro-v1:0"])
    max_steps = st.slider("MAX_STEPS Circuit Breaker", 2, 10, 6)
    allow_write = st.checkbox("Approve write actions (create_ticket)", value=False)
    st.info("Keep write approval OFF first to see the agent pause and ask for permission!")

st.markdown("**Try these 3 demo prompts:**")
examples = [
    "What active incidents do we have, check metrics and runbook for the P1 service, and explain next steps.",
    "Check metrics for billing-api.",
    "Investigate payments-api and open a P1 ticket if error rate is above 3%.",
]
selected = st.selectbox("Quick example (or type below):", ["(custom)"] + examples)
default_text = "" if selected == "(custom)" else selected
prompt = st.text_area("Ask the agent:", value=default_text, height=90)

if st.button("Run Agent", type="primary") and prompt.strip():
    with st.spinner("Agent reasoning & calling tools..."):
        result = run_agent(
            user_prompt=prompt.strip(),
            model_id=model_id,
            allow_write=allow_write,
            max_steps=max_steps,
        )

    col_ans, col_trace = st.columns([1.2, 1])

    with col_ans:
        st.subheader("Final Answer")
        st.markdown(result["answer"])
        st.caption(
            f"Steps: {result['steps_used']} · Input tokens: {result['input_tokens']} · "
            f"Output tokens: {result['output_tokens']} · Hit limit: {result['stopped_by_limit']}"
        )

    with col_trace:
        st.subheader("Live Execution Trace")
        for item in result["trace"]:
            if item["type"] == "tool_call":
                with st.expander(f"Step {item['step']} · 🔧 {item['tool']} ({item['tool_ms']} ms)", expanded=True):
                    st.markdown("**Input:**")
                    st.json(item["input"])
                    st.markdown("**Output:**")
                    st.json(item["output"])
            else:
                st.success(f"Step {item['step']} · ✅ Final Answer ({item['llm_ms']} ms)")