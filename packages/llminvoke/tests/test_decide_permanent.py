"""decide() bei permanenten Fehlern: ein Versuch, kein Backoff.

Config-getrieben: Fälle in tests/fixtures/decide_permanent.json, Erwartungen in
tests/gold/decide_permanent.json. Der Transport ist gemockt, ruft aber den echten
Takt (mit dem Warte-Budget des Aufrufs) — und geschlafen wird nur auf der
simulierten Uhr (takt_uhr.py). Gleiche Bauart wie test_decide_429.py.
"""
import json
from pathlib import Path

import pytest

import llminvoke
from llminvoke import LLMChainExhausted, decide
from llminvoke.config import DecisionPolicy

from .takt_uhr import TOL, SimClock

_HERE = Path(__file__).resolve().parent
_FIX = json.loads((_HERE / "fixtures" / "decide_permanent.json").read_text(encoding="utf-8"))
_CASES = _FIX["cases"]
_GOLD = json.loads((_HERE / "gold" / "decide_permanent.json").read_text(encoding="utf-8"))

_ANSWERS = {"q": {"type": "choice", "choice": "a", "probabilities": {"a": 0.9}}}
_REASON = {"404": "Not Found", "401": "Unauthorized", "400": "Bad Request", "503": "Service Unavailable"}


def _fake_post(outcomes: list[str], served: list[str]):
    """Transport nach Drehbuch, inklusive echtem Takt wie die echte Funktion ihn ruft.
    Ist die Liste aufgebraucht, wiederholt sich der letzte Eintrag."""

    def post(url, bearer, payload, timeout=45.0, deadline=None):
        llminvoke._paced("systemone", deadline=deadline)
        step = outcomes.pop(0) if len(outcomes) > 1 else outcomes[0]
        served.append(step)
        if step == "ok":
            return {"answers": _ANSWERS}
        raise RuntimeError(f'HTTP {step}: {{"detail":"{_REASON[step]}"}}')

    return post


@pytest.mark.parametrize("case", _CASES, ids=[c["id"] for c in _CASES])
def test_decide_bei_permanentem_fehler(case: dict, monkeypatch) -> None:
    clock = SimClock()
    sleeps: list[float] = []
    cooldowns: list[float] = []
    served: list[str] = []
    clock.record(sleeps)
    policy = DecisionPolicy(jitter=0.0)
    note = llminvoke._pace_note_rate_limit

    def noted(retry_after=None):
        dauer = note(retry_after=retry_after)
        cooldowns.append(dauer)
        return dauer

    monkeypatch.setattr(llminvoke, "time", clock)
    monkeypatch.setattr(llminvoke, "_decision_policy", lambda: policy)
    monkeypatch.setattr(llminvoke, "_systemone_post", _fake_post(list(case["post"]), served))
    monkeypatch.setattr(llminvoke, "_pace_note_rate_limit", noted)

    def call():
        return decide(state="x", questions={"q": {}}, model="hab@LiquidAI/d1-2B")

    gold = _GOLD[case["id"]]
    if gold["outcome"] == "answers":
        assert call() == _ANSWERS
    else:
        with pytest.raises(LLMChainExhausted):
            call()
    assert len(served) == gold["posts"], f"Transport-Versuche: {served}"
    assert sleeps == pytest.approx(gold["sleeps"], abs=TOL), f"Backoff: {sleeps}"
    assert cooldowns == pytest.approx(gold["cooldowns"], abs=TOL), f"Cooldown: {cooldowns}"
