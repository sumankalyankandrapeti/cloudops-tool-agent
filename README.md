# CloudOps Incident Helper AI Agent (From Scratch)

A framework-free tool-calling AI agent built with **Python**, **Amazon Bedrock Converse API**, and **Streamlit**—featuring a live step-by-step execution trace and 4 production safety guardrails.

## Features
- Pure-Python `tool_use` loop (`agent.py`) with **no agent frameworks**
- 3 read-only diagnostic tools (`list_active_incidents`, `get_service_metrics`, `search_runbook`) + 1 mutating tool (`create_ticket`)
- **MAX_STEPS circuit breaker** against runaway reasoning loops
- **Structured error recovery** (unknown service returns `valid_services` + hint so the agent self-corrects)
- **Server-side human approval lock** (`allow_write` controlled by app UI, never by LLM)
- **SHA-256 idempotency keys** preventing duplicate tickets on retries
- Side-by-side **Streamlit Live Execution Trace** (inputs, outputs, latency & tokens)

## Run Locally
```bash
git clone https://github.com/sumankalyankandrapeti/cloudops-tool-agent.git
cd cloudops-tool-agent
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

![Demo](docs/demo.png)

## Security Notes
Uses mock incident data and local AWS CLI credentials—no secrets or `tickets.json` runtime state are committed.