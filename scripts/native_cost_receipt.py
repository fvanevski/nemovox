"""Shared native cost evidence projection; no inference or historical schema adaptation."""


def cost_receipt(value):
    keys=("session_id","client_request_id","response_id","http_request_id",
          "request_sha256","response_sha256","native_log_sha256","native_start_sha256",
          "native_request_id","engine_request_id","max_tokens",
          "thinking_budget_sent","reasoning_effort_sent","stop_reason",
          "prompt_tokens","uncached_prompt_tokens","cached_prompt_tokens","output_tokens",
          "computed_prefill_tokens","model_thinking_tokens","thinking_control_tokens",
          "reported_thinking_tokens","wall_s")
    required=set(keys)-{"reported_thinking_tokens"}
    if not required <= set(value):
        raise ValueError("Incomplete native cost receipt")
    return {k:value.get(k) for k in keys}
