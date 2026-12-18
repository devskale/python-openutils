"""llminvoke retry/backup/error-classification tests (mock-based, no LLM).

Validates the retry loop in ``call_llm`` → ``_try_model``:
  - transient errors (429/5xx/timeout/network) retry with backoff
  - permanent errors (auth/context/not_found/bad_request) skip retry, walk to backup
  - empty response is a failure (retried, then backup)
  - Retry-After is honored
  - primary exhaustion walks the backup chain; all-fail returns ""

The LLM seam (``invoke_llm``) + ``extract_response_text`` + ``time.sleep`` are
monkeypatched — no network, no real model, no real delay.
"""
from __future__ import annotations

import pytest

import llminvoke
from llminvoke import LLMChainExhausted, call_llm
from llminvoke.config import ModelRef, ResolvedConfig, RetryPolicy


class FakeResp:
    """Stand-in for a uniinfer response; extract_response_text is mocked to read .text."""
    def __init__(self, text: str) -> None:
        self.text = text


def make_invoke(behaviors: dict):
    """Build a fake invoke_llm keyed by model name.

    ``behaviors`` maps model → list of actions (consumed in order, last repeats):
      ("ok", text) | ("raise", message) | ("empty",)
    """
    calls: list[str] = []
    idx: dict[str, int] = {}

    def _invoke(*, model, provider, messages, **kw):
        calls.append(model)
        actions = behaviors.get(model) or behaviors.get("*", [])
        i = idx.get(model, 0)
        idx[model] = i + 1
        action = actions[min(i, len(actions) - 1)] if actions else ("ok", "")
        if action[0] == "raise":
            raise Exception(action[1])
        return FakeResp("" if action[0] == "empty" else action[1])

    return _invoke, calls


def cfg(primary="p1@m1", backups=(), attempts=3, base_delay=0.0, max_delay=30.0) -> ResolvedConfig:
    return ResolvedConfig(
        primary=ModelRef.parse(primary),
        backups=[ModelRef.parse(b) for b in backups],
        retry=RetryPolicy(attempts=attempts, base_delay=base_delay, max_delay=max_delay),
    )


@pytest.fixture
def patched(monkeypatch):
    """Mock extract_response_text + time.sleep; return (monkeypatch, sleeps)."""
    monkeypatch.setattr(llminvoke, "_ausgefallen", {})
    monkeypatch.setattr(llminvoke, "extract_response_text", lambda r: r.text)
    sleeps: list[float] = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))
    return monkeypatch, sleeps


# ── transient errors retry, then succeed ──────────────────────────────

def test_429_rate_limit_retries_then_succeeds(patched):
    mp, sleeps = patched
    inv, calls = make_invoke({"m1": [("raise", "429 too many requests"), ("ok", "done")]})
    mp.setattr(llminvoke, "invoke_llm", inv)
    assert call_llm("x", config=cfg()) == "done"
    assert calls == ["m1", "m1"]          # retried once
    assert len(sleeps) == 1               # backoff before the retry


def test_500_server_error_retries_then_succeeds(patched):
    mp, sleeps = patched
    inv, calls = make_invoke({"m1": [("raise", "500 internal server error"), ("ok", "done")]})
    mp.setattr(llminvoke, "invoke_llm", inv)
    assert call_llm("x", config=cfg()) == "done"
    assert calls == ["m1", "m1"]


def test_timeout_retries_then_succeeds(patched):
    mp, _ = patched
    inv, calls = make_invoke({"m1": [("raise", "connection timed out"), ("ok", "done")]})
    mp.setattr(llminvoke, "invoke_llm", inv)
    assert call_llm("x", config=cfg()) == "done"
    assert calls == ["m1", "m1"]


def test_network_error_retries_then_succeeds(patched):
    mp, _ = patched
    inv, calls = make_invoke({"m1": [("raise", "connection refused"), ("ok", "done")]})
    mp.setattr(llminvoke, "invoke_llm", inv)
    assert call_llm("x", config=cfg()) == "done"
    assert calls == ["m1", "m1"]


# ── permanent errors: no retry, walk to backup immediately ────────────

def test_auth_error_no_retry_walks_to_backup(patched):
    mp, sleeps = patched
    inv, calls = make_invoke({"m1": [("raise", "401 unauthorized")], "m2": [("ok", "backup")]})
    mp.setattr(llminvoke, "invoke_llm", inv)
    assert call_llm("x", config=cfg(backups=("p2@m2",))) == "backup"
    assert calls == ["m1", "m2"]          # m1 once (no retry), then backup
    assert sleeps == []                   # no backoff — permanent → immediate backup


def test_bad_request_no_retry_walks_to_backup(patched):
    mp, sleeps = patched
    inv, calls = make_invoke({"m1": [("raise", "400 bad request")], "m2": [("ok", "backup")]})
    mp.setattr(llminvoke, "invoke_llm", inv)
    assert call_llm("x", config=cfg(backups=("p2@m2",))) == "backup"
    assert calls == ["m1", "m2"]


def test_not_found_no_retry_walks_to_backup(patched):
    mp, sleeps = patched
    inv, calls = make_invoke({"m1": [("raise", "404 model not found")], "m2": [("ok", "backup")]})
    mp.setattr(llminvoke, "invoke_llm", inv)
    assert call_llm("x", config=cfg(backups=("p2@m2",))) == "backup"
    assert calls == ["m1", "m2"]


def test_context_exceeded_no_retry_walks_to_backup(patched):
    mp, sleeps = patched
    inv, calls = make_invoke({"m1": [("raise", "context window exceeded")], "m2": [("ok", "backup")]})
    mp.setattr(llminvoke, "invoke_llm", inv)
    assert call_llm("x", config=cfg(backups=("p2@m2",))) == "backup"
    assert calls == ["m1", "m2"]


# ── backup chain walking ──────────────────────────────────────────────

def test_primary_exhausted_walks_to_backup(patched):
    mp, _ = patched
    # leere Antwort ist kein Modell-Ausfall: sie wird auf demselben Modell wiederholt, dann das Ersatzmodell
    inv, calls = make_invoke({"m1": [("empty",)] * 3, "m2": [("ok", "backup")]})
    mp.setattr(llminvoke, "invoke_llm", inv)
    assert call_llm("x", config=cfg(backups=("p2@m2",), attempts=3)) == "backup"
    assert calls == ["m1", "m1", "m1", "m2"]   # 3 retries on primary, then backup


def test_all_models_fail_returns_empty(patched):
    mp, _ = patched
    inv, _calls = make_invoke({"m1": [("raise", "500")] * 3, "m2": [("raise", "500")] * 3})
    mp.setattr(llminvoke, "invoke_llm", inv)
    assert call_llm("x", config=cfg(backups=("p2@m2",), attempts=3)) == ""


def test_empty_response_retried_then_backup(patched):
    mp, _ = patched
    inv, calls = make_invoke({"m1": [("empty",)] * 3, "m2": [("ok", "backup")]})
    mp.setattr(llminvoke, "invoke_llm", inv)
    assert call_llm("x", config=cfg(backups=("p2@m2",), attempts=3)) == "backup"
    assert calls == ["m1", "m1", "m1", "m2"]   # empty = failure → retried → backup


# ── Retry-After honored ───────────────────────────────────────────────

def test_retry_after_honored(patched):
    mp, sleeps = patched
    inv, _calls = make_invoke({"m1": [("raise", "429 too many requests retry-after: 5"), ("ok", "done")]})
    mp.setattr(llminvoke, "invoke_llm", inv)
    assert call_llm("x", config=cfg(max_delay=30.0)) == "done"
    assert sleeps == [5.0]                # honored Retry-After, not the backoff default


# ── fo-t7: raise_on_empty (silent '' → loud Failure) ──────────────────

def test_raise_on_empty_raises_when_chain_exhausted(patched):
    """All models return empty → call_llm(raise_on_empty=True) raises
    LLMChainExhausted (fo-t7), instead of the silent ''."""
    mp, _sleeps = patched
    inv, _calls = make_invoke({"m1": [("empty",)], "m2": [("empty",)]})
    mp.setattr(llminvoke, "invoke_llm", inv)
    with pytest.raises(LLMChainExhausted):
        call_llm("x", config=cfg(primary="p1@m1", backups=("p2@m2",)), raise_on_empty=True)


def test_raise_on_empty_raises_when_chain_errors(patched):
    """All models error (not just empty) → also raises with raise_on_empty."""
    mp, _sleeps = patched
    inv, _calls = make_invoke({"m1": [("raise", "boom")]})
    mp.setattr(llminvoke, "invoke_llm", inv)
    with pytest.raises(LLMChainExhausted):
        call_llm("x", config=cfg(), raise_on_empty=True)


def test_default_still_returns_empty_string(patched):
    """Without raise_on_empty, a failed chain still returns '' (backward compat)."""
    mp, _sleeps = patched
    inv, _calls = make_invoke({"m1": [("empty",)]})
    mp.setattr(llminvoke, "invoke_llm", inv)
    assert call_llm("x", config=cfg()) == ""


def test_raise_on_empty_not_triggered_on_success(patched):
    """A normal response never raises, even with raise_on_empty=True."""
    mp, _sleeps = patched
    inv, _calls = make_invoke({"m1": [("ok", "hello")]})
    mp.setattr(llminvoke, "invoke_llm", inv)
    assert call_llm("x", config=cfg(), raise_on_empty=True) == "hello"


# ---------------------------------------------------------------------------
# dict-messages coercion — gateway path nullified content on raw dicts
# (Vorfall TU-smoke 2026-09-05: getattr(dict,'content') → None → upstream
# 400 "messages[0].user.content: Field required" auf allen Nicht-vllm-Routen)
# ---------------------------------------------------------------------------


def test_build_messages_coerces_dicts():
    from llminvoke import ChatMessage, _build_messages

    msgs = _build_messages(
        None,
        [{"role": "user", "content": "hallo"}],
        None,
    )
    assert len(msgs) == 1
    assert isinstance(msgs[0], ChatMessage)
    assert msgs[0].role == "user"
    assert msgs[0].content == "hallo"


def test_build_messages_keeps_chatmessage_objects():
    from llminvoke import ChatMessage, _build_messages

    orig = [ChatMessage(role="user", content="x")]
    out = _build_messages(None, orig, None)
    assert out[0] is orig[0] and out == orig


def test_build_messages_prompt_and_system_still_work():
    from llminvoke import ChatMessage, _build_messages

    msgs = _build_messages("frage", None, "sys")
    assert [(m.role, m.content) for m in msgs] == [("system", "sys"), ("user", "frage")]


# ── Ausfall: sofort zum Ersatzmodell, und das tote Modell wird gemerkt ────────

def test_server_fehler_wechselt_sofort_zum_ersatzmodell(patched):
    mp, sleeps = patched
    inv, calls = make_invoke({"m1": [("raise", "Error code: 500")], "m2": [("ok", "ersatz")]})
    mp.setattr(llminvoke, "invoke_llm", inv)
    c = cfg(backups=("p2@m2",))
    assert call_llm("x", config=c) == "ersatz"
    assert calls == ["m1", "m2"]          # kein zweiter Versuch auf dem toten Modell
    assert sleeps == []                   # und keine Wartezeit davor
    calls.clear()
    assert call_llm("x", config=c) == "ersatz"
    assert calls == ["m2"]                # der nächste Aufruf überspringt es


def test_ausfall_ohne_ersatzmodell_wiederholt_wie_bisher(patched):
    mp, _ = patched
    inv, calls = make_invoke({"m1": [("raise", "Error code: 500"), ("ok", "da")]})
    mp.setattr(llminvoke, "invoke_llm", inv)
    assert call_llm("x", config=cfg()) == "da"
    assert calls == ["m1", "m1"]


def test_pause_laeuft_ab(patched):
    mp, _ = patched
    inv, calls = make_invoke({"m1": [("raise", "Error code: 500"), ("ok", "wieder da")], "m2": [("ok", "ersatz")]})
    mp.setattr(llminvoke, "invoke_llm", inv)
    c = cfg(backups=("p2@m2",))
    call_llm("x", config=c)
    llminvoke._ausgefallen.update({k: 0.0 for k in llminvoke._ausgefallen})   # Pause vorbei
    assert call_llm("x", config=c) == "wieder da"


def _neuer_prozess():
    llminvoke._ausgefallen.clear()


def test_zwei_ausfaelle_markieren_das_modell_fuer_die_ganze_box(patched, monkeypatch):
    mp, _ = patched
    alarme = []
    mp.setattr(llminvoke, "emit_alarm", lambda *a, **k: alarme.append(a[4]))
    inv, calls = make_invoke({"m1": [("raise", "Error code: 500")], "m2": [("ok", "ersatz")]})
    mp.setattr(llminvoke, "invoke_llm", inv)
    c = cfg(backups=("p2@m2",))
    for _ in range(2):                    # jeder Worker-Job ist ein eigener Prozess
        _neuer_prozess()
        call_llm("x", config=c)
    assert calls == ["m1", "m2"] * 2
    assert "übersprungen" not in alarme[0] and "vorübergehend ausgefallen" in alarme[1]
    _neuer_prozess()
    calls.clear()
    assert call_llm("x", config=c) == "ersatz" and calls == ["m2"]
    (name, eintrag), = llminvoke.model_outages().items()
    assert name.endswith("@m1") and eintrag["kind"] == "server_error"


def test_pause_der_box_waechst_und_erfolg_hebt_sie_auf(patched):
    mp, _ = patched
    policy = llminvoke.resolve_outage_policy()
    uhr = [1_000_000.0]
    mp.setattr(llminvoke.time, "time", lambda: uhr[0])
    ref = cfg().chain[0]
    name = f"{ref.provider}@{ref.model}"
    for _ in range(policy.after - 1):
        assert llminvoke._merke_ausfall(ref, "timeout") == ""
    for pause in (*policy.pauses, policy.pauses[-1]):
        assert llminvoke._merke_ausfall(ref, "timeout")
        assert llminvoke.model_outages()[name]["until"] == uhr[0] + pause
        llminvoke._merke_ausfall(ref, "timeout")     # parallel: verlängert nicht
        assert llminvoke.model_outages()[name]["until"] == uhr[0] + pause
        uhr[0] += pause + 1
        assert not llminvoke.model_outages()
    llminvoke._merke_erfolg(ref)
    assert llminvoke._merke_ausfall(ref, "timeout") == ""   # Zählung beginnt neu
    uhr[0] += policy.pauses[-1] + 1
    assert llminvoke._merke_ausfall(ref, "timeout") == ""   # alter Einzelausfall zählt nicht mehr
    assert llminvoke._merke_ausfall(ref, "rate_limited") == ""

from llminvoke.config import ALARM, HINWEIS


def _stufen(mp) -> list[tuple[str, str]]:
    """Alarm-Stufen je Modell (Owner 2026-12-18: Ersatz übernimmt → Hinweis, nur ohne Ersatz Alarm)."""
    gesehen: list[tuple[str, str]] = []
    mp.setattr(llminvoke, "emit_alarm", lambda stufe, provider, model, *a, **k: gesehen.append((model, stufe)))
    return gesehen


def test_call_llm_ersatz_uebernimmt_ist_hinweis(patched):
    mp, _ = patched
    stufen = _stufen(mp)
    inv, _ = make_invoke({"m1": [("raise", "Error code: 500")], "m2": [("ok", "ersatz")]})
    mp.setattr(llminvoke, "invoke_llm", inv)
    assert llminvoke.call_llm("x", config=cfg(backups=("p2@m2",))) == "ersatz"
    assert stufen == [("m1", HINWEIS)]

def test_call_llm_letztes_glied_aus_ist_alarm(patched):
    mp, _ = patched
    stufen = _stufen(mp)
    inv, _ = make_invoke({"m1": [("raise", "Error code: 500")], "m2": [("raise", "Error code: 500")]})
    mp.setattr(llminvoke, "invoke_llm", inv)
    try:
        llminvoke.call_llm("x", config=cfg(backups=("p2@m2",)))
    except llminvoke.LLMChainExhausted:
        pass
    assert stufen[0] == ("m1", HINWEIS) and stufen[-1] == ("m2", ALARM)
