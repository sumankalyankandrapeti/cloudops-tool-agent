import json
import time
import boto3
from tools import TOOL_CONFIG, execute_tool

SYSTEM_PROMPT = """You are a careful CloudOps Incident Helper AI Agent.
Follow these rules strictly:
1. Never guess metrics or incident status—always call the relevant read-only tool first.
2. When investigating an incident, check metrics AND search the runbook before recommending action.
3. If a tool returns an error with hints (like valid_services), self-correct and retry cleanly.
4. Only call create_ticket when the user asks to create a ticket or the metrics/runbook justify it.
5. Present concise, structured answers citing exact numbers returned by the tools.
"""


def run_agent(
    user_prompt: str,
    model_id: str = "amazon.nova-lite-v1:0",
    region: str = "us-east-1",
    allow_write: bool = False,
    max_steps: int = 6,
) -> dict:
    client = boto3.client("bedrock-runtime", region_name=region)
    messages = [{"role": "user", "content": [{"text": user_prompt}]}]
    trace: list[dict] = []
    total_in = 0
    total_out = 0

    for step in range(1, max_steps + 1):
        t0 = time.perf_counter()
        resp = client.converse(
            modelId=model_id,
            system=[{"text": SYSTEM_PROMPT}],
            messages=messages,
            toolConfig=TOOL_CONFIG,
            inferenceConfig={"maxTokens": 700, "temperature": 0.1},
        )
        llm_ms = round((time.perf_counter() - t0) * 1000, 1)

        usage = resp.get("usage", {})
        total_in += usage.get("inputTokens", 0)
        total_out += usage.get("outputTokens", 0)

        output_msg = resp["output"]["message"]
        stop_reason = resp.get("stopReason", "end_turn")
        messages.append(output_msg)

        # Agent finished reasoning — extract final answer text
        if stop_reason != "tool_use":
            final_text = "\n".join(b["text"] for b in output_msg.get("content", []) if "text" in b)
            trace.append({
                "step": step,
                "type": "final_answer",
                "llm_ms": llm_ms,
                "stop_reason": stop_reason,
            })
            return {
                "answer": final_text,
                "trace": trace,
                "steps_used": step,
                "stopped_by_limit": False,
                "input_tokens": total_in,
                "output_tokens": total_out,
            }

        # Agent wants to call 1 or more tools — execute safely and send results back
        tool_result_blocks = []
        for block in output_msg.get("content", []):
            if "toolUse" not in block:
                continue
            tool_use = block["toolUse"]
            tool_id = tool_use["toolUseId"]
            tool_name = tool_use["name"]
            tool_input = tool_use.get("input", {})

            t_tool = time.perf_counter()
            tool_output = execute_tool(tool_name, tool_input, allow_write=allow_write)
            tool_ms = round((time.perf_counter() - t_tool) * 1000, 1)

            trace.append({
                "step": step,
                "type": "tool_call",
                "tool": tool_name,
                "input": tool_input,
                "output": tool_output,
                "llm_ms": llm_ms,
                "tool_ms": tool_ms,
            })

            tool_result_blocks.append({
                "toolResult": {
                    "toolUseId": tool_id,
                    "content": [{"json": tool_output}],
                }
            })

        messages.append({"role": "user", "content": tool_result_blocks})

    # Safety circuit breaker triggered!
    return {
        "answer": f"Stopped safely after reaching MAX_STEPS={max_steps} without finishing.",
        "trace": trace,
        "steps_used": max_steps,
        "stopped_by_limit": True,
        "input_tokens": total_in,
        "output_tokens": total_out,
    }