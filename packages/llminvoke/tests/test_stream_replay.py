"""stream_llm(replay_on_error=True): Abbruch NACH dem ersten Token (Stall) verwirft den Puffer
und das nächste Glied beginnt von vorn; ohne Replay gilt Q20 (Teil-Antwort, kein Backup);
alle Glieder mitten drin gescheitert → LLMChainExhausted (nie stille Teil-Antwort).

Motivation 2026-12-01: der TU-Provider meldet „stream stalled after N chunks“, wenn ein
Modell mitten in einer langen Antwort versiegkt — strukturierte Extraktion bekam vorher
eine abgeschnittene Antwort und damit kaputtes JSON.
"""
from __future__ import annotations

import pytest

import llminvoke
from llminvoke import LLMChainExhausted, stream_llm
from llminvoke.config import ModelRef, ResolvedConfig, RetryPolicy


class Chunk:
    def __init__(self, content: str) -> None:
        self.message = type("M", (), {"content": content})()


def cfg(primary="p1@m1", backups=("p2@m2",)) -> ResolvedConfig:
    return ResolvedConfig(
        primary=ModelRef.parse(primary),
        backups=[ModelRef.parse(b) for b in backups],
        retry=RetryPolicy(attempts=1, base_delay=0.0, max_delay=0.0),
    )


def stall_stream(model: str, chunks_before_stall: int, complete: bool):
    """(stream, first) wie _start_stream: `complete` → läuft durch, sonst Exception nach N Chunks."""
    def gen():
        for i in range(chunks_before_stall):
            yield Chunk(f"{model}-{i} ")
        if not complete:
            raise RuntimeError(f"TU stream stalled after {chunks_before_stall} chunks on {model}")
    first = Chunk(f"{model}-first ")
    return gen(), first


@pytest.fixture
def alarms(monkeypatch):
    seen: list[tuple] = []
    monkeypatch.setattr(llminvoke, "emit_alarm", lambda level, provider, model, cls, msg, **kw: seen.append((model, msg)))
    return seen


def test_replay_verwirft_stall_und_naechstes_glied_laeuft_von_vorn(monkeypatch, alarms):
    plan = {"m1": stall_stream("m1", 2, complete=False), "m2": stall_stream("m2", 2, complete=True)}
    monkeypatch.setattr(llminvoke, "_start_stream", lambda ref, c, msgs, kw: plan[ref.model])

    out = list(stream_llm(config=cfg(), messages=[{"role": "user", "content": "x"}], replay_on_error=True))

    assert "".join(out) == "m2-first m2-0 m2-1 ", "nur das Glied, das fehlerfrei durchlief"
    assert any("mid-stream, Replay" in msg for _, msg in alarms), "der Stall ist ein Alarm"


def test_ohne_replay_gilt_q20_teilantwort_ohne_backup(monkeypatch, alarms):
    plan = {"m1": stall_stream("m1", 2, complete=False), "m2": stall_stream("m2", 2, complete=True)}
    monkeypatch.setattr(llminvoke, "_start_stream", lambda ref, c, msgs, kw: plan[ref.model])

    out = list(stream_llm(config=cfg(), messages=[{"role": "user", "content": "x"}]))

    assert "".join(out) == "m1-first m1-0 m1-1 ", "bisheriges Verhalten: Teil-Antwort, kein Backup"
    assert any("mid-stream" in msg and "Replay" not in msg for _, msg in alarms)


def test_replay_alle_glieder_stallen_laut_fehl(monkeypatch, alarms):
    plan = {"m1": stall_stream("m1", 1, complete=False), "m2": stall_stream("m2", 1, complete=False)}
    monkeypatch.setattr(llminvoke, "_start_stream", lambda ref, c, msgs, kw: plan[ref.model])

    with pytest.raises(LLMChainExhausted, match="stream interrupted after the first token"):
        list(stream_llm(config=cfg(), messages=[{"role": "user", "content": "x"}], replay_on_error=True))


def test_replay_erstes_glIED_ok_kein_zweites(monkeypatch, alarms):
    plan = {"m1": stall_stream("m1", 2, complete=True)}
    calls: list[str] = []
    monkeypatch.setattr(llminvoke, "_start_stream", lambda ref, c, msgs, kw: (calls.append(ref.model), plan[ref.model])[1])

    out = list(stream_llm(config=cfg(), messages=[{"role": "user", "content": "x"}], replay_on_error=True))

    assert "".join(out) == "m1-first m1-0 m1-1 "
    assert calls == ["m1"], "ohne Fehler kein Rückgriff auf das Backup"


def test_replay_alle_glieder_vor_erstem_token_gescheitert_meldet_kein_mid_stream(monkeypatch, alarms):
    def fail(ref, c, msgs, kw):
        raise RuntimeError(f"401 unauthorized on {ref.model}")

    monkeypatch.setattr(llminvoke, "_start_stream", fail)

    with pytest.raises(LLMChainExhausted, match="every model failed before the first token") as exc_info:
        list(stream_llm(config=cfg(), messages=[{"role": "user", "content": "x"}], replay_on_error=True))
    assert "after the first token" not in str(exc_info.value)


def test_replay_gemischte_fehler_vor_und_nach_erstem_token(monkeypatch, alarms):
    def start(ref, c, msgs, kw):
        if ref.model == "m1":
            return stall_stream("m1", 1, complete=False)
        raise RuntimeError("empty_response: m2")

    monkeypatch.setattr(llminvoke, "_start_stream", start)

    with pytest.raises(LLMChainExhausted, match="before first token or interrupted mid-stream"):
        list(stream_llm(config=cfg(), messages=[{"role": "user", "content": "x"}], replay_on_error=True))
