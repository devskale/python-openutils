"""decide() bei 429: Backoff des Aufrufs und gemeinsamer Cooldown spielen zusammen.

Config-getrieben: Fälle in tests/fixtures/decide_429.json, Erwartungen in
tests/gold/decide_429.json. Der Transport ist gemockt, ruft aber den echten Takt
(mit dem Warte-Budget des Aufrufs) — und geschlafen wird nur auf der simulierten
Uhr (takt_uhr.py): Geprüft wird, was der Aufruf warten würde (sein Backoff nach
der RetryPolicy), welchen Cooldown er für alle setzt (DecisionPolicy), und ob
sein Warte-Budget reicht.
"""
import json
from pathlib import Path

import pytest

import llminvoke
from llminvoke import LLMChainExhausted, decide
from llminvoke.config import DecisionPolicy

from .takt_uhr import TOL, SimClock

_HERE = Path(__file__).resolve().parent
_FIX = json.loads((_HERE / "fixtures" / "decide_429.json").read_text(encoding="utf-8"))
_CASES = _FIX["cases"]
_GOLD = json.loads((_HERE / "gold" / "decide_429.json").read_text(encoding="utf-8"))

_ANSWERS = {"q": {"type": "choice", "choice": "a", "probabilities": {"a": 0.9}}}


def _fake_post(outcomes: list[str]):
    """Transport nach Drehbuch, inklusive echtem Takt wie die echte Funktion ihn ruft.
    Ist die Liste aufgebraucht, wiederholt sich der letzte Eintrag."""

    def post(url, bearer, payload, timeout=45.0, deadline=None):
        llminvoke._paced("systemone", deadline=deadline)
        step = outcomes.pop(0) if len(outcomes) > 1 else outcomes[0]
        if step == "ok":
            return {"answers": _ANSWERS}
        exc = RuntimeError("HTTP 429: too many requests" if step.startswith("429") else "empty_response: keine answers")
        if " ra=" in step:
            exc.retry_after = float(step.split("ra=", 1)[1])  # type: ignore[attr-defined]
        raise exc

    return post


@pytest.mark.parametrize("case", _CASES, ids=[c["id"] for c in _CASES])
def test_decide_bei_429(case: dict, monkeypatch) -> None:
    clock = SimClock()
    sleeps: list[float] = []
    cooldowns: list[float] = []
    clock.record(sleeps)
    policy = DecisionPolicy(**{"jitter": 0.0, **case.get("policy", {})})
    note = llminvoke._pace_note_rate_limit

    def noted(retry_after=None):
        dauer = note(retry_after=retry_after)
        cooldowns.append(dauer)
        return dauer

    monkeypatch.setattr(llminvoke, "time", clock)
    monkeypatch.setattr(llminvoke, "_decision_policy", lambda: policy)
    monkeypatch.setattr(llminvoke, "_systemone_post", _fake_post(list(case["post"])))
    monkeypatch.setattr(llminvoke, "_pace_note_rate_limit", noted)
    kwargs = {"max_attempts": case["max_attempts"]} if "max_attempts" in case else {}

    def call():
        return decide(state="x", questions={"q": {}}, model="hab@LiquidAI/d1-2B", **kwargs)

    gold = _GOLD[case["id"]]
    if gold["outcome"] == "answers":
        assert call() == _ANSWERS
    else:
        with pytest.raises(LLMChainExhausted):
            call()
    assert sleeps == pytest.approx(gold["sleeps"], abs=TOL), f"Backoff: {sleeps}"
    assert cooldowns == pytest.approx(gold["cooldowns"], abs=TOL), f"Cooldown: {cooldowns}"
