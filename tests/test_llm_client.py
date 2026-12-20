"""
Regression tests for src/llm_client.py's parameter-fallback state machine --
this is exactly where two real bugs were found during the debug run (a
doubled call rate from re-attempting an unsupported `temperature` every
time, and the newer Haiku 5.5-class models rejecting `temperature` while
spending hidden "thinking" tokens out of max_tokens unless `effort` is set).
No real network calls: the Anthropic SDK client is replaced with a fake.
"""

import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-test-not-real")


class FakeTextBlock:
    def __init__(self, text):
        self.type = "text"
        self.text = text


class FakeResponse:
    def __init__(self, text="ok", stop_reason="end_turn"):
        self.content = [FakeTextBlock(text)]
        self.stop_reason = stop_reason


class FakeMessages:
    def __init__(self, reject_kwargs=()):
        self.reject_kwargs = set(reject_kwargs)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        for bad in self.reject_kwargs:
            if bad in kwargs:
                raise TypeError(f"Messages.create() got an unexpected keyword argument '{bad}'")
        return FakeResponse()


class FakeAnthropicClient:
    def __init__(self, messages):
        self.messages = messages


def make_client(monkeypatch, reject_kwargs=()):
    import src.llm_client as llm_client_module

    fake_messages = FakeMessages(reject_kwargs=reject_kwargs)
    fake_anthropic = FakeAnthropicClient(fake_messages)
    monkeypatch.setattr(llm_client_module, "Anthropic", lambda api_key: fake_anthropic, raising=False)

    # llm_client.py does `from anthropic import Anthropic` *inside* __init__,
    # so patch the real module too (covers both import styles safely).
    import anthropic as real_anthropic_module

    monkeypatch.setattr(real_anthropic_module, "Anthropic", lambda api_key: fake_anthropic)

    client = llm_client_module.AnthropicLLMClient(
        model="claude-haiku-5-5", temperature=0, max_tokens=100, effort="low"
    )
    return client, fake_messages


def test_temperature_and_effort_both_supported(monkeypatch):
    client, fake_messages = make_client(monkeypatch, reject_kwargs=())
    out = client("sys", "user")
    assert out == "ok"
    assert fake_messages.calls[0]["temperature"] == 0
    assert fake_messages.calls[0]["output_config"] == {"effort": "low"}


def test_temperature_unsupported_is_cached_after_first_call(monkeypatch):
    client, fake_messages = make_client(monkeypatch, reject_kwargs=("temperature",))
    client("sys", "user1")
    client("sys", "user2")

    # call 1: [attempt with temperature -> fails, retry without -> succeeds] = 2 provider calls
    # call 2: temperature already known unsupported -> straight to 1 provider call
    assert len(fake_messages.calls) == 3
    assert "temperature" not in fake_messages.calls[-1]
    assert "unsupported_by_model_used_default" in client.actual_params_used["temperature"]


def test_effort_unsupported_is_cached_after_first_call(monkeypatch):
    client, fake_messages = make_client(monkeypatch, reject_kwargs=("output_config",))
    client("sys", "user1")
    client("sys", "user2")

    assert len(fake_messages.calls) == 3
    assert "output_config" not in fake_messages.calls[-1]
    assert "unsupported_by_model_omitted" in client.actual_params_used["effort"]


def test_stop_reason_and_raw_text_are_recorded_for_diagnostics(monkeypatch):
    import src.llm_client as llm_client_module

    fake_messages = FakeMessages()
    fake_messages.create = lambda **kw: FakeResponse(text="", stop_reason="max_tokens")
    fake_anthropic = FakeAnthropicClient(fake_messages)
    import anthropic as real_anthropic_module

    monkeypatch.setattr(real_anthropic_module, "Anthropic", lambda api_key: fake_anthropic)
    client = llm_client_module.AnthropicLLMClient(model="claude-haiku-5-5", temperature=0, max_tokens=100)

    out = client("sys", "user")
    assert out == ""
    assert client.last_stop_reason == "max_tokens"
