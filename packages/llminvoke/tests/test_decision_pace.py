"""Decision-Takt (klark0-systemone-retry-storm, 2026-11-21).

Vorfall: tu-robotni-Worker-Batch-Parallelität feuerte >4 req/s /v1/systemone
gegen ein 240/min-Gateway-Bucket (hab-Chat proxy-weit erdrückt). Der Takt:
Mindestabstand zwischen Decisions (Prozess und Box) und ein gemeinsamer,
progressiver Cooldown nach 429. Den Backoff des einzelnen Aufrufs regelt die
RetryPolicy (tests/test_decide_429.py).

Config-getrieben: Szenarien in tests/fixtures/decision_pace.json, Erwartungen in
tests/gold/decision_pace.json — dieses Modul ist nur die Engine.

Der Zeitplan läuft unter simulierter Uhr. Der alte Echtzeit-Test maß die
Rückkehr-Zeitstempel und kippte unter Last (30.11.2026: 6 von 12 Läufe rot,
Abstände 0.000–0.002 s statt ≥ 0.050 s). Die Werte waren echt: Zwei Threads
kehrten gleichzeitig zurück, weil Prozess- und Box-Slot getrennt vergeben wurden.
Gleiche Bauart wie bei etablierten Takt-Reglern: Die Uhr wird von außen gegeben —
llminvoke bekommt eine, deren sleep() parkt, bis der Test die Zeit vorstellt.
"""
import json
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import llminvoke as li
from llminvoke.config import DecisionPolicy

_HERE = Path(__file__).resolve().parent
_FIX = json.loads((_HERE / "fixtures" / "decision_pace.json").read_text(encoding="utf-8"))
_CASES = _FIX["cases"]
_GOLD = json.loads((_HERE / "gold" / "decision_pace.json").read_text(encoding="utf-8"))
_START = 1_000_000.0      # monotonic wie eine Uptime: last=0.0 liegt in der Vergangenheit
_WALL = 1_800_000_000.0   # Startwert der simulierten Wanduhr (die Box-Datei rechnet mit time.time())
_TOL = 1e-4               # s: die Wanduhr liegt bei 1.8e9, dort sind 0.1 ms unter der Auflösung
_PARK_TIMEOUT = 10.0      # s Echtzeit: Fangnetz gegen Hängen, keine Zeitannahme


class _SimClock:
    """Simulierte Uhr, nur für llminvoke sichtbar (monkeypatch li.time).

    sleep(d) parkt den Thread: Die simulierte Zeit steht still, bis run() sie
    vorstellt. run() stellt erst vor, wenn jeder Worker entweder geparkt oder
    schon zurückgekehrt ist — der Zeitplan hängt damit nicht vom Scheduler.
    """

    def __init__(self) -> None:
        self.now = _START
        self.wall = _WALL
        self.hits: list[float] = []  # Rückkehr-Zeitpunkte in simulierter Zeit
        self._cv = threading.Condition()  # echte Synchronisation des Tests, keine Zeitannahme
        self._sleepers: list[tuple[float, threading.Event]] = []
        self._parked = 0

    def monotonic(self) -> float:
        return self.now

    def time(self) -> float:
        return self.wall

    def sleep(self, seconds: float) -> None:
        if seconds <= 0:
            return
        event = threading.Event()
        with self._cv:
            self._sleepers.append((self.now + seconds, event))
            self._parked += 1
            self._cv.notify_all()
        event.wait(_PARK_TIMEOUT)

    def __getattr__(self, name: str):  # alles andere (perf_counter, strftime …) bleibt echt
        return getattr(time, name)

    def run(self, body, workers: int) -> list[float]:
        """`workers` Threads mit `body` starten, Zeit vorstellen bis alle zurückgekehrt sind."""
        threads = [threading.Thread(target=self._worker, args=(body,)) for _ in range(workers)]
        first_hit = len(self.hits)
        for t in threads:
            t.start()
        with self._cv:
            self._settle(first_hit, workers)
            while self._sleepers:
                self._advance(min(wake for wake, _ in self._sleepers))
                self._settle(first_hit, workers)
        for t in threads:
            t.join(_PARK_TIMEOUT)
        assert not any(t.is_alive() for t in threads), "Worker nicht zurückgekehrt — Deadlock im Takt?"
        return sorted(self.hits[first_hit:])

    def wait(self, seconds: float) -> None:
        """Zeit vergehen lassen, ohne dass jemand ruft."""
        with self._cv:
            self._advance(self.now + seconds)

    def _worker(self, body) -> None:
        body()
        with self._cv:
            self.hits.append(self.now)
            self._cv.notify_all()

    def _settle(self, first_hit: int, workers: int) -> None:  # Aufrufer hält _cv
        arrived = lambda: len(self.hits) - first_hit + self._parked  # noqa: E731
        assert self._cv.wait_for(lambda: arrived() >= workers, _PARK_TIMEOUT), (
            f"nur {arrived()} von {workers} Workern geparkt oder zurück"
        )

    def _advance(self, target: float) -> None:  # Aufrufer hält _cv
        self.wall += target - self.now
        self.now = target
        due = [event for wake, event in self._sleepers if wake <= target]
        self._sleepers = [(wake, event) for wake, event in self._sleepers if wake > target]
        self._parked -= len(due)
        for event in due:
            event.set()


class _ScriptedRandom:
    """random für llminvoke: uniform() zieht den nächsten Jitter aus dem Drehbuch (Config)."""

    def __init__(self, draws: list[float]) -> None:
        self._draws = list(draws)
        self._lock = threading.Lock()

    def uniform(self, a: float, b: float) -> float:
        with self._lock:
            assert self._draws, "mehr Jitter-Ziehungen als im Drehbuch"
            return self._draws.pop(0)

    def __getattr__(self, name: str):
        return getattr(random, name)


def _gleich(ist: list[float], soll: list[float], label: str) -> None:
    assert len(ist) == len(soll), f"{label}: {ist} statt {soll}"
    if soll:
        assert ist == pytest.approx(soll, abs=_TOL), f"{label}: {ist} statt {soll}"


@pytest.mark.parametrize("case", _CASES, ids=[c["id"] for c in _CASES])
def test_decision_takt_zeitplan(case: dict, monkeypatch, tmp_path) -> None:
    """Takt und Cooldown als logischer Zeitplan — parallel, nacheinander, mit und ohne Box-Datei."""
    clock = _SimClock()
    monkeypatch.setattr(li, "time", clock)
    monkeypatch.setattr(li, "random", _ScriptedRandom(case["jitter"]))
    monkeypatch.setattr(li, "_decision_policy", lambda: DecisionPolicy(**case.get("policy", {})))
    # Box-Datei: geschrieben wird nach tmp_path; „fehlend/" gibt es nicht → OSError → Fail-open
    pace_dir = tmp_path if case.get("pace_file", True) else tmp_path / "fehlend"
    monkeypatch.setenv("LLMINVOKE_DECISION_PACE_FILE", str(pace_dir / "pace.json"))

    got = {"cooldowns": [], "calls": []}
    for step in case["steps"]:
        kind, _, arg = step.partition(" ")
        if kind == "429":
            retry_after = float(arg.split("=", 1)[1]) if arg else None
            got["cooldowns"].append(li._pace_note_rate_limit(retry_after=retry_after))
        elif kind == "call":
            got["calls"] += [hit - _START for hit in clock.run(li._paced, 1)]
        elif kind == "threads":
            got["calls"] += [hit - _START for hit in clock.run(li._paced, int(arg))]
        elif kind == "wait":
            clock.wait(float(arg))
        else:
            raise AssertionError(f"unbekannter Schritt im Fall {case['id']}: {step}")

    gold = _GOLD[case["id"]]
    _gleich(got["cooldowns"], gold["cooldowns"], "Cooldown-Dauern")
    _gleich(got["calls"], gold["calls"], "Zeitplan")
    gaps = [b - a for a, b in zip(got["calls"], got["calls"][1:])]
    assert all(g >= gold.get("min_gap", 0.0) - _TOL for g in gaps), f"Abstände unter dem Minimum: {gaps}"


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
        assert li._box_read_write(dict) is None, "ohne Box-Datei darf nichts geschrieben werden"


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
