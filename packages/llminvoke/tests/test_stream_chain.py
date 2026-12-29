"""Ein Strom-Kern für ``stream_llm`` und ``iter_llm_events``.

Bis 2026-12-02 hatten beide je eine eigene Kettenschleife über dem geteilten
``_start_stream``. Nur ``iter_llm_events`` mergte die Task-Parameter (Kommentar dort
von August), ``stream_llm`` nicht — Grund Nummer eins der TU-Hänger (Proxy-Log: echter
Auftrag ohne ``chat_template_kwargs``). Und der Text-Filter in ``stream_llm`` ließ
``finish`` als Text durch (``"".join(...)`` ergab „…stop``").

Diese Tests nageln den Kern fest: beide Fronten sehen dieselbe Kette, dieselben
Parameter, dieselben Ereignisse — und die Text-Front lässt nur Inhalt und Denken in den
Text. Hermetisch: ``_start_stream`` gefälscht, kein Netz.
"""

from __future__ import annotations

import types

import llminvoke
from llminvoke import StreamPiece, iter_llm_events, stream_llm
from llminvoke.config import ModelRef, ResolvedConfig, RetryPolicy


class Chunk:
    def __init__(
        self, content=None, reasoning=None, finish=None, tool_frags=None, usage=None
    ):
        self.message = types.SimpleNamespace(
            content=content, reasoning_content=reasoning, tool_calls_delta=tool_frags
        )
        self.thinking = None
        self.finish_reason = finish
        self.usage = usage


def cfg(**kwargs) -> ResolvedConfig:
    base = {
        "primary": ModelRef.parse("p1@m1"),
        "backups": [ModelRef.parse("p2@m2")],
        "retry": RetryPolicy(attempts=1, base_delay=0.0, max_delay=0.0),
    }
    return ResolvedConfig(**{**base, **kwargs})


MSGS = [{"role": "user", "content": "x"}]

# first + Rest: Denken, Inhalt, Werkzeug-Fragmente, Ende, Verbrauch
STROM = [
    Chunk(reasoning="Ich denk "),
    Chunk(content="Hallo"),
    Chunk(content=" Welt"),
    Chunk(
        tool_frags=[
            {
                "index": 0,
                "id": "c1",
                "type": "function",
                "function": {"name": "such", "arguments": '{"q"'},
            }
        ]
    ),
    Chunk(tool_frags=[{"index": 0, "function": {"name": "", "arguments": ": 1}"}}]),
    Chunk(finish="stop"),
    Chunk(usage={"prompt_tokens": 3, "completion_tokens": 5}),
]
TOOL_CALL = [
    {
        "id": "c1",
        "type": "function",
        "function": {"name": "such", "arguments": '{"q": 1}'},
    }
]


def planen(monkeypatch, plan: dict) -> list:
    """``plan[model]`` → ``(chunks, first)`` | Aufruf, der ``(strom, first)`` liefert | Exception.

    Ein Strom lässt sich nur einmal lesen: Listen je Aufruf frisch iterieren, Aufrufe je
    Aufruf neu erzeugen — so können beide Fronten denselben Plan nehmen.
    """
    gesehen: list = []

    def fake_start(ref, c, msgs, kw):
        gesehen.append((ref.model, dict(kw)))
        was = plan[ref.model]
        if isinstance(was, Exception):
            raise was
        rest, first = was() if callable(was) else (iter(was[0]), was[1])
        return rest, first

    monkeypatch.setattr(llminvoke, "_start_stream", fake_start)
    return gesehen


def alarme(monkeypatch) -> list:
    gesehen: list = []
    monkeypatch.setattr(
        llminvoke,
        "emit_alarm",
        lambda level, provider, model, cls, msg, **kw: gesehen.append((model, msg)),
    )
    return gesehen


# ── Charakterisierung: was heute gilt und bleiben muss ─────────────────────────


def test_iter_llm_events_ereignisfolge_bis_zum_werkzeug_aufruf(monkeypatch):
    planen(monkeypatch, {"m1": (STROM[1:], STROM[0])})
    assert list(iter_llm_events(config=cfg(), messages=MSGS)) == [
        ("reasoning", "Ich denk "),
        ("content", "Hallo"),
        ("content", " Welt"),
        ("finish", "stop"),
        ("usage", {"prompt_tokens": 3, "completion_tokens": 5, "modell": "p1@m1"}),
        ("tool_calls", TOOL_CALL),
    ]


def test_stream_llm_text_ist_nur_inhalt_als_einfacher_str(monkeypatch):
    planen(monkeypatch, {"m1": (STROM[1:], STROM[0])})
    out = list(stream_llm(config=cfg(), messages=MSGS))
    assert out == ["Hallo", " Welt"]
    assert all(type(p) is str for p in out)


def test_glied_vor_erstem_token_gescheitert_dann_backup_bei_beiden(monkeypatch):
    gesehen = planen(
        monkeypatch,
        {
            "m1": RuntimeError("empty_response: p1@m1 lieferte 0 Tokens"),
            "m2": ([Chunk(content="Backup")], Chunk(content="B ")),
        },
    )
    alarms = alarme(monkeypatch)
    assert list(stream_llm(config=cfg(), messages=MSGS)) == ["B ", "Backup"]
    assert list(iter_llm_events(config=cfg(), messages=MSGS)) == [
        ("content", "B "),
        ("content", "Backup"),
    ]
    assert [m for m, _ in alarms] == ["m1", "m1"]
    assert [m for m, _ in gesehen] == ["m1", "m2", "m1", "m2"]


def test_alle_glieder_vor_erstem_token_gescheitert_endet_still(monkeypatch):
    """Q20: vor dem ersten Token wird ausgewichen; bleibt nichts, endet der Strom ohne Ausnahme
    (Alarme sind raus). Das gilt für beide Fronten gleich."""
    planen(
        monkeypatch,
        {
            "m1": RuntimeError("empty_response: m1"),
            "m2": RuntimeError("empty_response: m2"),
        },
    )
    alarms = alarme(monkeypatch)
    assert list(stream_llm(config=cfg(), messages=MSGS)) == []
    assert list(iter_llm_events(config=cfg(), messages=MSGS)) == []
    assert [m for m, _ in alarms] == ["m1", "m2", "m1", "m2"]


def test_mitten_im_strom_alarm_ohne_ausnahme_kein_backup(monkeypatch):
    def rest():
        yield Chunk(content="a")
        raise RuntimeError("TU stream stalled after 2 chunks")

    gesehen = planen(monkeypatch, {"m1": lambda: (rest(), Chunk(content="erster "))})
    alarms = alarme(monkeypatch)
    assert list(stream_llm(config=cfg(), messages=MSGS)) == ["erster ", "a"]
    assert list(iter_llm_events(config=cfg(), messages=MSGS)) == [
        ("content", "erster "),
        ("content", "a"),
    ]
    assert [m for m, _ in gesehen] == ["m1", "m1"], (
        "nach dem ersten Token kein Backup (Q20)"
    )
    assert alarms == [
        ("m1", "TU stream stalled after 2 chunks (mid-stream)"),
        ("m1", "TU stream stalled after 2 chunks (mid-stream)"),
    ]


# ── Die zwei Fehler: rot vor dem Umbau ─────────────────────────────────────────


def test_task_parameter_kommen_bei_beiden_fronten_an(monkeypatch):
    """Der Katalog-Schalter steht im Request, egal welche Front; bei gleichem Schlüssel gewinnt der Aufruf."""
    c = cfg(
        request_kwargs={"chat_template_kwargs": {"enable_thinking": False}, "top_k": 3}
    )
    gesehen = planen(monkeypatch, {"m1": (STROM[1:2], STROM[0])})
    list(stream_llm(config=c, messages=MSGS, top_k=7))
    list(iter_llm_events(config=c, messages=MSGS, top_k=7))
    erwartet = {"chat_template_kwargs": {"enable_thinking": False}, "top_k": 7}
    assert [kw for _, kw in gesehen] == [erwartet, erwartet]


def test_stream_llm_mit_denken_laesst_finish_und_werkzeug_aus_dem_text(monkeypatch):
    """Vorher: ``"".join(stream_llm(..., include_reasoning=True))`` ergab „Hallo Weltstop``, und die
    Werkzeug-Fragmente kamen als Zeichenkette ihrer Liste. Vertrag: kind ∈ {reasoning, content}."""
    planen(monkeypatch, {"m1": (STROM[1:], STROM[0])})
    out = list(stream_llm(config=cfg(), messages=MSGS, include_reasoning=True))
    assert [(p.kind, str(p)) for p in out] == [
        ("reasoning", "Ich denk "),
        ("content", "Hallo"),
        ("content", " Welt"),
    ]
    assert all(isinstance(p, StreamPiece) for p in out)
    assert "".join(out) == "Ich denk Hallo Welt"

from llminvoke.config import ALARM, HINWEIS


def _stufen(mp) -> list[tuple[str, str]]:
    """Alarm-Stufen je Modell (Owner 2026-12-18: Ersatz übernimmt → Hinweis, nur ohne Ersatz Alarm)."""
    gesehen: list[tuple[str, str]] = []
    mp.setattr(llminvoke, "emit_alarm", lambda stufe, provider, model, *a, **k: gesehen.append((model, stufe)))
    return gesehen


def test_stream_ersatz_uebernimmt_ist_hinweis_sonst_alarm(monkeypatch):
    planen(monkeypatch, {"m1": RuntimeError("timeout: m1"), "m2": ([Chunk(content="B")], Chunk(content="A"))})
    stufen = _stufen(monkeypatch)
    assert list(stream_llm(config=cfg(), messages=MSGS)) == ["A", "B"]
    assert stufen == [("m1", HINWEIS)]
    planen(monkeypatch, {"m1": RuntimeError("timeout: m1"), "m2": RuntimeError("timeout: m2")})
    stufen.clear()
    llminvoke._ausgefallen.clear()
    assert list(stream_llm(config=cfg(), messages=MSGS)) == []
    assert stufen == [("m1", HINWEIS), ("m2", ALARM)]
