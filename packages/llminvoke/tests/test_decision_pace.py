"""Decision-Takt (klark0-systemone-retry-storm, 2026-11-21).

Vorfall: tu-robotni-Worker-Batch-Parallelität feuerte >4 req/s /v1/systemone
gegen ein 240/min-Gateway-Bucket (hab-Chat proxy-weit erdrückt). Der Takt:
Mindestabstand zwischen Decisions (Prozess und Box) und ein gemeinsamer,
progressiver Cooldown nach 429. Den Backoff des einzelnen Aufrufs regelt die
RetryPolicy (tests/test_decide_429.py).

Config-getrieben: Szenarien in tests/fixtures/decision_pace.json, Erwartungen in
tests/gold/decision_pace.json — dieses Modul ist nur die Engine (Uhr: takt_uhr.py).

Der Zeitplan läuft unter simulierter Uhr. Der alte Echtzeit-Test maß die
Rückkehr-Zeitstempel und kippte unter Last (30.11.2026: 6 von 12 Läufe rot,
Abstände 0.000–0.002 s statt ≥ 0.050 s). Die Werte waren echt: Zwei Threads
kehrten gleichzeitig zurück, weil Prozess- und Box-Slot getrennt vergeben wurden.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

import llminvoke as li
from llminvoke.config import DecisionPolicy

from .takt_uhr import START, TOL, ScriptedRandom, SimClock

_HERE = Path(__file__).resolve().parent
_FIX = json.loads((_HERE / "fixtures" / "decision_pace.json").read_text(encoding="utf-8"))
_CASES = _FIX["cases"]
_GOLD = json.loads((_HERE / "gold" / "decision_pace.json").read_text(encoding="utf-8"))


def _gleich(ist: list, soll: list, label: str) -> None:
    assert len(ist) == len(soll), f"{label}: {ist} statt {soll}"
    if soll and isinstance(soll[0], dict):
        for got, want in zip(ist, soll):
            assert got == pytest.approx(want, abs=TOL), f"{label}: {ist} statt {soll}"
    elif soll:
        assert ist == pytest.approx(soll, abs=TOL), f"{label}: {ist} statt {soll}"


@pytest.mark.parametrize("case", _CASES, ids=[c["id"] for c in _CASES])
def test_decision_takt_zeitplan(case: dict, monkeypatch, tmp_path) -> None:
    """Takt und Cooldown als logischer Zeitplan — parallel, nacheinander, mit und ohne Box-Datei."""
    clock = SimClock()
    monkeypatch.setattr(li, "time", clock)
    monkeypatch.setattr(li, "random", ScriptedRandom(case["jitter"]))
    monkeypatch.setattr(li, "_decision_policy", lambda: DecisionPolicy(**case.get("policy", {})))
    # Box-Datei: geschrieben wird nach tmp_path; „fehlend/" gibt es nicht → OSError → Fail-open
    pace_dir = tmp_path if case.get("pace_file", True) else tmp_path / "fehlend"
    monkeypatch.setenv("LLMINVOKE_DECISION_PACE_FILE", str(pace_dir / "pace.json"))

    got = {"cooldowns": [], "calls": [], "abgelehnt": []}
    for step in case["steps"]:
        kind, _, arg = step.partition(" ")
        if kind == "429":
            retry_after = float(arg.split("=", 1)[1]) if arg else None
            got["cooldowns"].append(li._pace_note_rate_limit(retry_after=retry_after))
        elif kind == "call":
            budget = float(arg.split("=", 1)[1]) if arg else None
            deadline = clock.now + budget if budget is not None else None
            got["calls"] += [hit - START for hit in clock.run(lambda: li._paced("systemone", deadline=deadline), 1)]
            got["abgelehnt"] += [
                {"wartet": exc.wait, "budget": budget} for exc in clock.errors[len(got["abgelehnt"]):]
            ]
        elif kind == "threads":
            got["calls"] += [hit - START for hit in clock.run(lambda: li._paced("systemone"), int(arg))]
        elif kind == "wait":
            clock.wait(float(arg))
        else:
            raise AssertionError(f"unbekannter Schritt im Fall {case['id']}: {step}")

    gold = _GOLD[case["id"]]
    _gleich(got["cooldowns"], gold["cooldowns"], "Cooldown-Dauern")
    _gleich(got["calls"], gold["calls"], "Zeitplan")
    _gleich(got["abgelehnt"], gold.get("abgelehnt", []), "abgelehnte Wartezeit")
    gaps = [b - a for a, b in zip(got["calls"], got["calls"][1:])]
    assert all(g >= gold.get("min_gap", 0.0) - TOL for g in gaps), f"Abstände unter dem Minimum: {gaps}"


@pytest.mark.parametrize("case", _FIX["pfad"], ids=[c["id"] for c in _FIX["pfad"]])
def test_box_datei_nur_mit_vorgabe_unter_pytest(case: dict, monkeypatch) -> None:
    """Kein Test darf ohne ausdrückliche Vorgabe den echten Takt der Maschine schreiben."""
    monkeypatch.delenv("LLMINVOKE_DECISION_PACE_FILE", raising=False)
    for name, value in case["env"].items():
        monkeypatch.setenv(name, value)
    if case["pytest"]:
        monkeypatch.setenv("PYTEST_CURRENT_TEST", "tests/test_decision_pace.py::pfad")
    else:
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)

    assert li._pace_file_path() == _GOLD["pfad"][case["id"]]
    if _GOLD["pfad"][case["id"]] is None:
        assert li._box_read_write(dict, li._pace_file_path()) is None, "ohne Box-Datei darf nichts geschrieben werden"


def test_pace_box_global_across_processes(monkeypatch, tmp_path):
    """Subprozesse teilen den Takt über die Datei (Vorfall: 251/min trotz
    Prozess-Takt — pdf2md-Jobs sind je eigene Prozesse)."""
    pace_file = tmp_path / "pace.json"
    monkeypatch.setenv("LLMINVOKE_DECISION_PACE_FILE", str(pace_file))
    code = (
        "import time, llminvoke as li; from llminvoke.config import DecisionPolicy; "
        "li._decision_policy = lambda: DecisionPolicy(min_interval=0.12, jitter=0.0); "
        "li._decision_pace_state.update(last=0.0, cooldown_until=0.0, strikes=0); "
        "li._paced(); print(time.time())"
    )
    procs = [subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True) for _ in range(3)]
    stamps = []
    for p in procs:
        out, _ = p.communicate(timeout=15)
        stamps.append(float(out.strip()))
    stamps.sort()
    assert stamps[-1] - stamps[0] >= 0.12 - 0.04, f"Prozesse liefen ungetaktet: {stamps}"
