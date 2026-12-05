"""Leak-repair rolling tail must not overtake the final chunk's content.

Incident 2026-12-05 (klark0 Prüfbericht via uniinfer hab@qwen3.6-35b): the relay
held the last 64 chars (GlmLeakInterceptor tail) and, on the upstream chunk that
carried BOTH content and finish_reason, yielded that tail BEFORE the chunk's own
content — "Ernte-Modus" arrived as "Ete-Modus … rn". Fixture = real stream deltas
(probe against uniinfer.skale.dev); expectation = the text the model wrote."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from uniinfer.core import ChatCompletionResponse, ChatMessage
from uniinfer.proxy_services.streaming import astream_response_generator

FALL = json.loads((Path(__file__).parent / "fixtures_stream_tail_order.json").read_text(encoding="utf-8"))


def _raw(content=None, finish=None):
    return ChatCompletionResponse(message=ChatMessage(role="assistant", content=content), provider="hab",
                                  model="hab/test", usage={}, raw_response={}, finish_reason=finish)


class _Target:
    provider_model = "hab/test"

    def __init__(self, chunks, schluss):
        self.chunks, self.schluss = chunks, schluss

    def astream_complete(self, messages, **kw):
        async def gen():
            for c in self.chunks:
                yield _raw(c)
            yield _raw(self.schluss, finish="stop")  # content + finish in ONE chunk
        return gen().__aiter__()


def _text(events):
    out = ""
    for ev in events:
        if not ev.startswith("data: ") or ev.strip() == "data: [DONE]":
            continue
        try:
            j = json.loads(ev[6:])
        except ValueError:
            continue
        for ch in j.get("choices") or []:
            out += (ch.get("delta") or {}).get("content") or ""
    return out


def _lauf(chunks, schluss):
    async def run():
        return [e async for e in astream_response_generator(
            target=_Target(chunks, schluss), messages=[{"role": "user", "content": "x"}], temp=0.0, max_tok=64)]
    return _text(asyncio.run(run()))


def test_schluss_chunk_mit_inhalt_bleibt_in_reihenfolge():
    assert _lauf(FALL["chunks"], FALL["schluss"]) == FALL["soll"]


def test_gegenprobe_historische_verdrehung_waere_rot():
    # Die beobachtete Alt-Ausgabe (Tail vor Kopf) ergibt nicht den Soll-Text.
    kopf = "".join(FALL["chunks"])
    assert kopf + "".join(FALL["beobachtet_alt"]) != FALL["soll"]


def test_schluss_chunk_ohne_inhalt_unveraendert():
    soll = FALL["soll"]
    assert _lauf([soll[:30], soll[30:]], None) == soll
