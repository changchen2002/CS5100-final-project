"""
Thin adapter around the Anthropic Messages API.

Kept separate from pipeline.py / checker.py so those modules depend only on
a plain `llm_call_fn(system_prompt, user_prompt) -> str` callable and can be
unit-tested with a FakeLLM with zero API dependency (section 8 of the spec).

Per Implementation Specification section 7: if the model/API does not
support the `temperature` parameter as configured, the ACTUAL parameter used
must be recorded in the run manifest rather than pretending it was set to 0.
This adapter records exactly what it sent.
"""

from __future__ import annotations

import os
import time


class AnthropicLLMClient:
    def __init__(
        self,
        model: str,
        temperature: float,
        max_tokens: int,
        timeout_s: float = 60.0,
        effort: str | None = None,
    ):
        from anthropic import Anthropic

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Export it before running, e.g.:\n"
                "  export ANTHROPIC_API_KEY=sk-ant-...\n"
            )
        self.client = Anthropic(api_key=api_key)
        self.model = model
        self.requested_temperature = temperature
        self.requested_effort = effort  # e.g. "low" -- Claude 4.7+/Haiku 5.5-class models spend
        # "thinking" tokens out of max_tokens by default (adaptive thinking cannot be fully
        # disabled for these models); effort controls how much. Pass None to omit the param
        # entirely for older models that don't recognize it.
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.actual_params_used = {"temperature": temperature, "effort": effort}
        self.total_calls = 0
        self._temperature_supported = None  # None = not yet determined; cached after first call
        self._effort_supported = None
        self.last_stop_reason = None
        self.last_raw_text = None

    def __call__(self, system_prompt: str, user_prompt: str) -> str:
        """Matches the llm_call_fn(system_prompt, user_prompt) -> str signature."""
        self.total_calls += 1
        base_kwargs = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            timeout=self.timeout_s,
        )

        def build_kwargs():
            kw = dict(base_kwargs)
            if self._temperature_supported is not False:
                kw["temperature"] = self.requested_temperature
            if self.requested_effort is not None and self._effort_supported is not False:
                kw["output_config"] = {"effort": self.requested_effort}
            return kw

        resp = None
        for _ in range(3):  # at most: both temperature and effort turn out unsupported, one at a time
            try:
                resp = self.client.messages.create(**build_kwargs())
                if self._temperature_supported is None:
                    self._temperature_supported = True
                if self.requested_effort is not None and self._effort_supported is None:
                    self._effort_supported = True
                break
            except Exception as e:
                msg = str(e).lower()
                changed = False
                if "temperature" in msg and self._temperature_supported is not False:
                    self._temperature_supported = False
                    self.actual_params_used["temperature"] = f"unsupported_by_model_used_default ({e})"
                    changed = True
                if ("output_config" in msg or "effort" in msg) and self._effort_supported is not False:
                    self._effort_supported = False
                    self.actual_params_used["effort"] = f"unsupported_by_model_omitted ({e})"
                    changed = True
                if not changed:
                    raise

        self.last_stop_reason = resp.stop_reason
        text_parts = [block.text for block in resp.content if getattr(block, "type", None) == "text"]
        text = "".join(text_parts)
        self.last_raw_text = text
        return text
