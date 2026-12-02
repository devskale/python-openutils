"""Tests for statuscode-first error classification, OpenAI client caching, and deep-merged request_kwargs."""
from __future__ import annotations

import types
from unittest import mock

import httpx
import openai

import llminvoke
from llminvoke import call_llm, stream_llm
from llminvoke.config import ModelRef, ResolvedConfig, RetryPolicy, classify_error


def _httpx_response(status: int, url: str = "https://gw.invalid/v1/chat/completions") -> httpx.Response:
    return httpx.Response(status_code=status, request=httpx.Request("POST", url))


def test_classify_error_prefers_status_code_over_message_substrings():
    """A 503 with '401' or 'invalid' in its body must classify as server_error, not auth/bad_request."""
    err_503 = openai.InternalServerError(
        "upstream returned invalid token 401 in debug payload",
        response=_httpx_response(503),
        body=None,
    )
    assert classify_error(err_503) == "server_error"

    err_429 = openai.RateLimitError(
        "invalid quota window; internal 500",
        response=_httpx_response(429),
        body=None,
    )
    assert classify_error(err_429) == "rate_limited"


def test_classify_error_distinguishes_timeout_from_connection_error():
    req = httpx.Request("POST", "https://gw.invalid/v1/chat/completions")
    assert classify_error(openai.APITimeoutError(request=req)) == "timeout"
    assert classify_error(openai.APIConnectionError(request=req)) == "network_error"


def test_classify_error_handles_bad_request_and_context_window():
    err_ctx = openai.BadRequestError(
        "This model's maximum context length is 32768 tokens (context_length_exceeded)",
        response=_httpx_response(400),
        body=None,
    )
    assert classify_error(err_ctx) == "context_window_exceeded"

    err_bad = openai.BadRequestError(
        "unsupported parameter foo",
        response=_httpx_response(400),
        body=None,
    )
    assert classify_error(err_bad) == "bad_request"


def test_classify_error_reads_httpx_status_error():
    resp = _httpx_response(401)
    exc = httpx.HTTPStatusError("err", request=resp.request, response=resp)
    assert classify_error(exc) == "auth_error"


def test_get_openai_client_caches_real_class_per_endpoint_and_bearer():
    llminvoke._openai_clients.clear()
    c1 = llminvoke._get_openai_client("https://gw-a.invalid/v1", "k1")
    c2 = llminvoke._get_openai_client("https://gw-a.invalid/v1", "k1")
    c3 = llminvoke._get_openai_client("https://gw-a.invalid/v1", "k2")
    c4 = llminvoke._get_openai_client("https://gw-b.invalid/v1", "k1")
    assert c1 is c2
    assert c1 is not c3
    assert c1 is not c4
    llminvoke._openai_clients.clear()


def test_get_openai_client_does_not_cache_mocks():
    fake1 = object()
    fake2 = object()
    with mock.patch("openai.OpenAI", return_value=fake1):
        assert llminvoke._get_openai_client("https://gw.invalid/v1", "k") is fake1
    with mock.patch("openai.OpenAI", return_value=fake2):
        assert llminvoke._get_openai_client("https://gw.invalid/v1", "k") is fake2


def test_request_kwargs_deep_merged_for_call_and_stream(monkeypatch):
    cfg = ResolvedConfig(
        primary=ModelRef.parse("tu@glm-5.3-744b-experimental"),
        retry=RetryPolicy(attempts=1, base_delay=0.0, max_delay=0.0),
        request_kwargs={"chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "low"}},
    )
    seen_invoke: list[dict] = []

    def fake_invoke(**kw):
        seen_invoke.append(kw)
        return types.SimpleNamespace(
            message=types.SimpleNamespace(content="ok"),
            thinking=None,
            usage=None,
        )

    monkeypatch.setattr(llminvoke, "invoke_llm", fake_invoke)
    assert call_llm("hi", config=cfg, chat_template_kwargs={"top_k": 20}) == "ok"
    assert seen_invoke[0]["chat_template_kwargs"] == {
        "enable_thinking": False,
        "reasoning_effort": "low",
        "top_k": 20,
    }

    seen_stream: list[dict] = []

    def fake_start(ref, c, msgs, kw):
        seen_stream.append(kw)
        chunk = types.SimpleNamespace(
            message=types.SimpleNamespace(content="ok", reasoning_content=None, tool_calls_delta=None),
            thinking=None,
            finish_reason="stop",
            usage=None,
        )
        return iter([]), chunk

    monkeypatch.setattr(llminvoke, "_start_stream", fake_start)
    out = list(stream_llm("hi", config=cfg, chat_template_kwargs={"enable_thinking": True}))
    assert out == ["ok"]
    assert seen_stream[0]["chat_template_kwargs"] == {
        "enable_thinking": True,
        "reasoning_effort": "low",
    }
