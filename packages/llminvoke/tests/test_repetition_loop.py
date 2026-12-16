"""Endlosschleifen: das Gateway meldet ``code: repetition_loop``, die Antwort wird nie verwendet.

Vorfall 2026-12-16: Das Modell schrieb mitten im JSON endlos Leerzeichen; jeder Lauf hing bis zum
Ausgabelimit und hielt einen Platz am Modellserver. Hermetisch: der OpenAI-Client ist gefälscht, der
Fehler ist der echte des SDK.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import httpx
import llminvoke
import openai
import pytest
from llminvoke import RepetitionLoop, call_llm, iter_llm_events
from llminvoke.config import REPETITION_LOOP, ModelRef, ResolvedConfig, RetryPolicy, resolve_repetition_policy

MSGS = [{"role": "user", "content": "x"}]
GUT = '{"a":1}'


def _cfg(*modelle, versuche=2):
    refs = [ModelRef.parse(m) for m in modelle or ("p1@m1",)]
    return ResolvedConfig(primary=refs[0], backups=refs[1:], temperature=0.0, base_url="http://gw",
                          retry=RetryPolicy(attempts=versuche, base_delay=0.0, max_delay=0.0))


def _schleife(status=502):
    body = {"message": "Muster wiederholt", "type": REPETITION_LOOP, "code": REPETITION_LOOP}
    anfrage = httpx.Request("POST", "http://gw")
    if status is None:  # Fehler-Stück mitten im Strom
        return openai.APIError("Muster wiederholt", anfrage, body=body)
    return openai.InternalServerError("Muster wiederholt", response=httpx.Response(status, request=anfrage), body=body)


@pytest.fixture
def server(monkeypatch):
    """Gefälschtes Gateway: ``antworten`` gibt je Anfrage Text oder Fehler vor."""
    s = NS(antworten=[], anfragen=[])

    def strom(text):
        yield NS(choices=[NS(delta=NS(content='{"a":'), finish_reason=None)], usage=None)
        if isinstance(text, Exception):
            raise text

    def create(**kw):
        s.anfragen.append(kw)
        a = s.antworten[len(s.anfragen) - 1]
        if kw.get("stream"):
            return strom(a)
        if isinstance(a, Exception):
            raise a
        return NS(choices=[NS(message=NS(role="assistant", content=a), finish_reason="stop")], usage=None, model="m",
                  model_dump=dict)

    monkeypatch.setattr(llminvoke, "_get_openai_client", lambda *_: NS(chat=NS(completions=NS(create=create))))
    return s


def test_wiederholung_mit_hoeherer_temperatur(server):
    server.antworten = [_schleife(), GUT]
    assert call_llm(config=_cfg(), messages=MSGS) == GUT
    assert [a["temperature"] for a in server.anfragen] == [0.0, resolve_repetition_policy().retry_temperature]


def test_zweite_schleife_wechselt_zum_ersatz(server):
    server.antworten = [_schleife(), _schleife(), GUT]
    assert call_llm(config=_cfg("p1@m1", "p2@m2", versuche=5), messages=MSGS) == GUT
    assert [a["model"] for a in server.anfragen] == ["p1@m1", "p1@m1", "p2@m2"]


def test_strom_meldet_die_schleife_statt_still_zu_enden(server):
    server.antworten = [_schleife(None)]
    with pytest.raises(RepetitionLoop):
        list(iter_llm_events(config=_cfg(), messages=MSGS))


def test_json_hinweis_nur_mit_vertrag_und_ohne_die_nachrichten_zu_aendern(server):
    server.antworten = [GUT, GUT]
    hinweis = resolve_repetition_policy().json_hint
    call_llm(config=_cfg(), messages=MSGS, response_format={"type": "json_object"})
    call_llm(config=_cfg(), messages=MSGS)
    mit, ohne = (a["messages"][-1]["content"] for a in server.anfragen)
    assert hinweis and mit.endswith(hinweis)
    assert ohne == MSGS[0]["content"] == "x"
