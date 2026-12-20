"""
check_sufficiency(question, evidence) -> {sufficient: bool, missing_information: list[str]}

Per Implementation Specification 5.1:
- Checker reads only question + evidence, never gold labels, never its own
  memory to fill gaps.
- Output must be valid JSON with "sufficient" as a real boolean; if
  sufficient, missing_information MUST be empty; if not, it MUST be a
  non-empty list.
- One bounded retry on malformed JSON; if it still fails, return
  status="error" with the error recorded -- never silently treated as a real
  ABSTAIN or a real sufficiency judgment.
"""

from __future__ import annotations

import json

from . import prompts


class CheckerError(Exception):
    pass


def _extract_json(text: str) -> dict:
    """Best-effort extraction of a JSON object from model output (handles
    accidental markdown fences) without inventing any missing content."""
    text = text.strip()
    if text.startswith("```"):
        # strip a leading/trailing fenced code block if present
        lines = text.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return json.loads(text)


def _validate(parsed: dict) -> dict:
    if "sufficient" not in parsed or not isinstance(parsed["sufficient"], bool):
        raise CheckerError(f"'sufficient' missing or not a bool: {parsed!r}")
    missing = parsed.get("missing_information", [])
    if not isinstance(missing, list) or not all(isinstance(x, str) for x in missing):
        raise CheckerError(f"'missing_information' must be a list[str]: {parsed!r}")
    if parsed["sufficient"] and len(missing) != 0:
        raise CheckerError("sufficient=true but missing_information is non-empty")
    if not parsed["sufficient"] and len(missing) == 0:
        raise CheckerError("sufficient=false but missing_information is empty")
    return {"sufficient": parsed["sufficient"], "missing_information": missing}


def check_sufficiency(
    question: str,
    evidence_chunks: list[dict],
    llm_call_fn,
    max_retries: int = 1,
) -> dict:
    """
    llm_call_fn(system_prompt: str, user_prompt: str) -> str
        A thin adapter around the actual model call (real Anthropic client in
        production, FakeLLM in tests), so this module has no direct API
        dependency and is easy to unit test deterministically.

    Returns:
        {"status": "completed", "sufficient": bool, "missing_information": [...],
         "raw_response": str, "llm_call_count": int}
        or on exhausted retries:
        {"status": "error", "error": str, "llm_call_count": int}
    """
    evidence_block = prompts.format_evidence_block(evidence_chunks)
    user_prompt = prompts.CHECKER_USER_TEMPLATE.format(question=question, evidence_block=evidence_block)

    attempts = 0
    last_error = None
    calls = 0
    while attempts <= max_retries:
        prompt_to_send = user_prompt if attempts == 0 else user_prompt + prompts.CHECKER_RETRY_SUFFIX
        raw = llm_call_fn(prompts.CHECKER_SYSTEM_PROMPT, prompt_to_send)
        calls += 1
        try:
            parsed = _extract_json(raw)
            validated = _validate(parsed)
            return {
                "status": "completed",
                "sufficient": validated["sufficient"],
                "missing_information": validated["missing_information"],
                "raw_response": raw,
                "llm_call_count": calls,
            }
        except (json.JSONDecodeError, CheckerError) as e:
            stop_reason = getattr(llm_call_fn, "last_stop_reason", None)
            if stop_reason == "max_tokens":
                last_error = (
                    f"output truncated at max_tokens (len={len(raw)} chars) before valid JSON "
                    f"completed -- increase max_tokens_checker in the config: {e}"
                )
            elif raw.strip() == "":
                last_error = f"model returned an empty response (stop_reason={stop_reason!r}): {e}"
            else:
                last_error = f"{e} | raw (first 300 chars): {raw[:300]!r}"
            attempts += 1

    return {
        "status": "error",
        "error": f"malformed checker output after {calls} attempt(s): {last_error}",
        "llm_call_count": calls,
    }
