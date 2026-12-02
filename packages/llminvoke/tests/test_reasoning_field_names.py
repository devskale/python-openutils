"""Das Denken liegt je nach vLLM-Stand an drei Feldern.

``message.reasoning_content`` (bisher), ``message.reasoning`` (vLLM hat es umbenannt —
„update your client code. Otherwise, your client code could silently read nothing“, vLLM-Doku
„Reasoning Outputs“), ``thinking`` (uniinfer-Vertrag der Provider). Die beiden SDK-Adapter —
mit und ohne Strom — lesen alle drei: sonst verstummt die Denk-Anzeige beim nächsten
Upstream-Wechsel still. Hermetisch: OpenAI-Client gefälscht, kein Netz.
"""

from __future__ import annotations

from types import SimpleNamespace as NS
from unittest import mock

import llminvoke
from llminvoke import (
    ChatMessage,
    _chunk_events,
    _invoke_via_openai_sdk,
    _stream_via_openai_sdk,
)


def _client(stream_chunks, response):
    def create(**kw):
        return iter(stream_chunks) if kw.get("stream") else response

    return NS(chat=NS(completions=NS(create=create)))


def test_strom_liesst_reasoning_als_neuen_feldnamen():
    """vLLM-Strom: delta nur mit ``reasoning`` (kein reasoning_content, kein thinking)."""
    chunks = [
        NS(choices=[NS(delta=NS(content=None, reasoning="Ich denk "))], usage=None),
        NS(choices=[NS(delta=NS(content="42"), finish_reason="stop")], usage=None),
    ]
    with mock.patch("openai.OpenAI", return_value=_client(chunks, None)):
        out = _stream_via_openai_sdk(
            base_url="http://gw",
            bearer="t",
            provider="tu",
            model="m",
            messages=[ChatMessage(role="user", content="x")],
            temperature=0.1,
            max_tokens=8,
            request_kwargs={},
        )
        ereignisse = [ev for chunk in out for ev in _chunk_events(chunk)]
    assert ereignisse == [
        ("reasoning", "Ich denk "),
        ("content", "42"),
        ("finish", "stop"),
    ]


def test_strom_behaelt_die_bisherigen_feldnamen():
    chunks = [
        NS(
            choices=[
                NS(delta=NS(content=None, reasoning_content="alt ", reasoning="neu"))
            ],
            usage=None,
        ),
        NS(choices=[NS(delta=NS(content=None, thinking="Vertrag "))], usage=None),
    ]
    with mock.patch("openai.OpenAI", return_value=_client(chunks, None)):
        out = _stream_via_openai_sdk(
            base_url="http://gw",
            bearer="t",
            provider="tu",
            model="m",
            messages=[ChatMessage(role="user", content="x")],
            temperature=0.1,
            max_tokens=8,
            request_kwargs={},
        )
        ereignisse = [ev for chunk in out for ev in _chunk_events(chunk)]
    assert ereignisse == [("reasoning", "alt "), ("reasoning", "Vertrag ")], (
        "erster gewinnt"
    )


def test_ohne_strom_liesst_reasoning_als_neuen_feldnamen():
    response = NS(
        choices=[
            NS(
                message=NS(role="assistant", content="42", reasoning="Ich denk"),
                finish_reason="stop",
            )
        ],
        model="m",
        usage=None,
        model_dump=dict,
    )
    with mock.patch("openai.OpenAI", return_value=_client([], response)):
        resp = _invoke_via_openai_sdk(
            base_url="http://gw",
            bearer="t",
            provider="tu",
            model="m",
            messages=[ChatMessage(role="user", content="x")],
            temperature=0.1,
            max_tokens=8,
            request_kwargs={},
        )
    assert resp.thinking == "Ich denk"
    assert resp.message.content == "42"


def test_ohne_strom_behaelt_reasoning_content():
    response = NS(
        choices=[
            NS(
                message=NS(role="assistant", content="42", reasoning_content="alt"),
                finish_reason="stop",
            )
        ],
        model="m",
        usage=None,
        model_dump=dict,
    )
    with mock.patch("openai.OpenAI", return_value=_client([], response)):
        resp = llminvoke._invoke_via_openai_sdk(
            base_url="http://gw",
            bearer="t",
            provider="tu",
            model="m",
            messages=[ChatMessage(role="user", content="x")],
            temperature=0.1,
            max_tokens=8,
            request_kwargs={},
        )
    assert resp.thinking == "alt"


def test_direkter_chunk_liest_message_reasoning():
    """Direktpfad ohne SDK-Adapter: _chunk_has_payload und _chunk_events lesen message.reasoning."""
    chunk = NS(message=NS(content=None, reasoning="direkt"), thinking=None, finish_reason=None, usage=None)
    assert llminvoke._chunk_has_payload(chunk) is True
    assert list(_chunk_events(chunk)) == [("reasoning", "direkt")]
