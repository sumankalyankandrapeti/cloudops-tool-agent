import random
import time
import boto3
from botocore.exceptions import BotoCoreError, ClientError
from tools import TOOL_CONFIG, execute_tool

RETRYABLE_ERROR_CODES = frozenset({
    "ThrottlingException",
    "ServiceUnavailableException",
    "ModelTimeoutException",
    "InternalServerException",
    "RequestLimitExceeded",
})

FAIL_FAST_CODES = frozenset({
    "ValidationException",
    "AccessDeniedException",
    "UnrecognizedClientException",
    "ResourceNotFoundException",
})

SYSTEM_PROMPT = """You are a careful CloudOps Incident Helper AI Agent.
Follow these rules strictly:
1. Never guess metrics or incident status—always call the relevant read-only tool first.
2. When investigating an incident, check metrics AND search the runbook before proposing actions.
3. If a tool returns a structured validation error with hints (like approved_services), self-correct and retry cleanly.
4. If create_ticket returns 'approval_required', summarize the proposed ticket clearly and ask the user to approve that exact action.
5. Present concise, structured answers citing exact numbers returned by the tools.
"""


class TerminalAgentError(Exception):
    def __init__(self, error_type: str, message: str, code: str = ""):
        super().__init__(message)
        self.error_type = error_type
        self.code = code


def converse_with_retry(
    client,
    kwargs: dict,
    *,
    max_retries: int = 4,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    sleep_fn=time.sleep,
) -> tuple[dict, int]:
    """Retries transient Bedrock errors with exponential backoff + full jitter."""
    for attempt in range(max_retries + 1):
        try:
            return client.converse(**kwargs), attempt
        except ClientError as exc:
            err = exc.response.get("Error", {})
            code = err.get("Code", "UnknownClientError")
            msg = err.get("Message", str(exc))

            if code in FAIL_FAST_CODES:
                category = "access_denied" if "Access" in code or "Client" in code else "validation_error"
                raise TerminalAgentError(category, f"{code}: {msg}", code=code) from exc

            if code in RETRYABLE_ERROR_CODES and attempt < max_retries:
                cap = min(max_delay, base_delay * (2 ** attempt))
                sleep_fn(random.uniform(0, cap))
                continue

            raise TerminalAgentError("bedrock_error", f"{code}: {msg}", code=code) from exc
        except BotoCoreError as exc:
            if attempt < max_retries:
                cap = min(max_delay, base_delay * (2 ** attempt))
                sleep_fn(random.uniform(0, cap))
                continue
            raise TerminalAgentError("network_error", str(exc), code="BotoCoreError") from exc

    raise TerminalAgentError("retry_exhausted", "Exhausted Bedrock retry attempts.")


def run_agent(
    user_prompt: str,
    *,
    user_id: str,
    session_id: str,
    approval_id: str | None = None,
    model_id: str = "amazon.nova-lite-v1:0",
    region: str = "us-east-1",
    max_steps: int = 6,
    client=None,
) -> dict:
    bedrock = client or boto3.client("bedrock-runtime", region_name=region)
    messages = [{"role": "user", "content": [{"text": user_prompt}]}]
    trace: list[dict] = []
    total_in = 0
    total_out = 0
    pending_approval: dict | None = None

    for step in range(1, max_steps + 1):
        t0 = time.perf_counter()
        try:
            resp, retries = converse_with_retry(
                bedrock,
                {
                    "modelId": model_id,
                    "system": [{"text": SYSTEM_PROMPT}],
                    "messages": messages,
                    "toolConfig": TOOL_CONFIG,
                    "inferenceConfig": {"maxTokens": 700, "temperature": 0.1},
                },
            )
        except TerminalAgentError as exc:
            trace.append({
                "step": step,
                "type": "terminal_error",
                "error_type": exc.error_type,
                "code": exc.code,
                "message": str(exc),
            })
            return {
                "status": "terminal_error",
                "error_type": exc.error_type,
                "answer": f"Agent stopped ({exc.error_type}): {exc}",
                "trace": trace,
                "steps_used": step,
                "pending_approval": None,
                "input_tokens": total_in,
                "output_tokens": total_out,
            }

        llm_ms = round((time.perf_counter() - t0) * 1000, 1)
        usage = resp.get("usage", {})
        total_in += usage.get("inputTokens", 0)
        total_out += usage.get("outputTokens", 0)

        output_msg = resp["output"]["message"]
        stop_reason = resp.get("stopReason", "unknown")
        messages.append(output_msg)
        text_out = "\n".join(b["text"] for b in output_msg.get("content", []) if "text" in b)

        # Explicit handling for every Bedrock stopReason
        if stop_reason in {"end_turn", "stop_sequence"}:
            trace.append({
                "step": step,
                "type": "final_answer",
                "stop_reason": stop_reason,
                "llm_ms": llm_ms,
                "retries": retries,
            })
            return {
                "status": "completed",
                "answer": text_out,
                "trace": trace,
                "steps_used": step,
                "pending_approval": pending_approval,
                "input_tokens": total_in,
                "output_tokens": total_out,
            }

        if stop_reason == "max_tokens":
            trace.append({
                "step": step,
                "type": "truncated",
                "stop_reason": stop_reason,
                "llm_ms": llm_ms,
                "retries": retries,
            })
            return {
                "status": "truncated_max_tokens",
                "answer": (
                    f"{text_out}\n\n"
                    "⚠️ *Response truncated because the model hit `max_tokens`. "
                    "Narrow your question or increase `maxTokens`.*"
                ),
                "trace": trace,
                "steps_used": step,
                "pending_approval": pending_approval,
                "input_tokens": total_in,
                "output_tokens": total_out,
            }

        if stop_reason in {"guardrail_intervened", "content_filtered"}:
            trace.append({
                "step": step,
                "type": "blocked",
                "stop_reason": stop_reason,
                "llm_ms": llm_ms,
                "retries": retries,
            })
            return {
                "status": "blocked_by_safety",
                "answer": f"Response halted by safety policy (`{stop_reason}`).",
                "trace": trace,
                "steps_used": step,
                "pending_approval": None,
                "input_tokens": total_in,
                "output_tokens": total_out,
            }

        if stop_reason != "tool_use":
            trace.append({
                "step": step,
                "type": "terminal_error",
                "stop_reason": stop_reason,
                "llm_ms": llm_ms,
            })
            return {
                "status": "terminal_error",
                "error_type": "unexpected_stop_reason",
                "answer": f"Unexpected stopReason from Bedrock: `{stop_reason}`.",
                "trace": trace,
                "steps_used": step,
                "pending_approval": pending_approval,
                "input_tokens": total_in,
                "output_tokens": total_out,
            }

        tool_result_blocks = []
        for block in output_msg.get("content", []):
            if "toolUse" not in block:
                continue
            tool_use = block["toolUse"]
            tool_id = tool_use["toolUseId"]
            tool_name = tool_use["name"]
            tool_input = tool_use.get("input", {})

            t_tool = time.perf_counter()
            tool_output = execute_tool(
                tool_name,
                tool_input,
                user_id=user_id,
                session_id=session_id,
                approval_id=approval_id,
            )
            tool_ms = round((time.perf_counter() - t_tool) * 1000, 1)

            if tool_output.get("status") == "approval_required":
                pending_approval = tool_output.get("proposed_action")

            trace.append({
                "step": step,
                "type": "tool_call",
                "tool": tool_name,
                "input": tool_input,
                "output": tool_output,
                "llm_ms": llm_ms,
                "tool_ms": tool_ms,
                "retries": retries,
            })

            if tool_output.get("terminal_error"):
                return {
                    "status": "terminal_error",
                    "error_type": "tool_execution_error",
                    "answer": f"Tool `{tool_name}` failed permanently: {tool_output.get('error')}",
                    "trace": trace,
                    "steps_used": step,
                    "pending_approval": None,
                    "input_tokens": total_in,
                    "output_tokens": total_out,
                }

            tool_result_blocks.append({
                "toolResult": {
                    "toolUseId": tool_id,
                    "content": [{"json": tool_output}],
                    "status": "error" if tool_output.get("recoverable_error") else "success",
                }
            })

        messages.append({"role": "user", "content": tool_result_blocks})

    return {
        "status": "max_steps_reached",
        "answer": f"Stopped safely after reaching MAX_STEPS={max_steps} without completing.",
        "trace": trace,
        "steps_used": max_steps,
        "pending_approval": pending_approval,
        "input_tokens": total_in,
        "output_tokens": total_out,
    }
