"""Retry-After erreicht die Retry-Schleife (RFC 9110 §10.2.3).

Config-getrieben: Fälle in tests/fixtures/retry_after.json, Erwartungen in
tests/gold/retry_after.json. Zwei Fragen: Was liest _extract_retry_after() aus
einem Fehler, und was gibt der echte Transport (_systemone_post) nach einem
HTTP-Fehler an den Aufrufer weiter? Vor dem 30.11.2026 ging der Header dort
verloren — decide() wartete nie nach Vorgabe des Servers.
"""
import json
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path

import pytest

import llminvoke as li
from llminvoke.config import DecisionPolicy, _extract_retry_after, classify_error

_HERE = Path(__file__).resolve().parent
_FIX = json.loads((_HERE / "fixtures" / "retry_after.json").read_text(encoding="utf-8"))
_GOLD = json.loads((_HERE / "gold" / "retry_after.json").read_text(encoding="utf-8"))


def _headers(raw: dict, kind: str = "message"):
    if kind == "dict":
        return dict(raw)
    msg = Message()
    for name, value in raw.items():
        msg[name] = value
    return msg


def _error(spec: dict) -> BaseException:
    exc = RuntimeError(spec.get("message", "HTTP 429: too many requests"))
    if "attr" in spec:
        exc.retry_after = spec["attr"]
    if "headers" in spec:
        exc.headers = _headers(spec["headers"], spec.get("headers_kind", "message"))
    if "cause_attr" in spec or "cause_headers" in spec:
        cause = OSError("upstream")
        if "cause_attr" in spec:
            cause.retry_after = spec["cause_attr"]
        if "cause_headers" in spec:
            cause.headers = _headers(spec["cause_headers"])
        exc.__cause__ = cause
    return exc


@pytest.mark.parametrize("case", _FIX["extrakt"], ids=[c["id"] for c in _FIX["extrakt"]])
def test_retry_after_aus_fehler(case: dict) -> None:
    assert _extract_retry_after(_error(case)) == _GOLD[case["id"]]["retry_after"]


@pytest.mark.parametrize("case", _FIX["transport"], ids=[c["id"] for c in _FIX["transport"]])
def test_transport_reicht_retry_after_durch(case: dict, monkeypatch) -> None:
    def refuse(req, timeout=45.0):
        reason = "Too Many Requests" if case["status"] == 429 else "Service Unavailable"
        raise urllib.error.HTTPError(req.full_url, case["status"], reason, _headers(case["headers"]), None)

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    monkeypatch.setattr(li, "_decision_policy", lambda: DecisionPolicy(min_interval=0.0, jitter=0.0))

    with pytest.raises(RuntimeError) as info:
        li._systemone_post("http://gateway.invalid/systemone", None, {})

    gold = _GOLD["transport"][case["id"]]
    assert getattr(info.value, "retry_after", None) == gold["retry_after"]
    assert classify_error(info.value) == gold["error_type"]
    assert type(info.value.__cause__).__name__ == gold["cause"]
