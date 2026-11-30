"""Simulierte Uhr für den Decision-Takt — die Engine der Takt-Tests.

llminvoke bekommt die Uhr per monkeypatch (li.time). Gleiche Bauart wie bei
etablierten Takt-Reglern: Die Uhr wird von außen gegeben, nichts wartet echt.
Zwei Modi:

* parken (run) — parallele Worker; sleep() parkt den Thread, die Zeit steht
  still, bis der Test sie vorstellt (tests/test_decision_pace.py).
* aufzeichnen (record) — sleep() wird nur notiert, die Zeit springt sofort
  weiter (tests/test_decide_429.py).
"""

from __future__ import annotations

import random
import threading
import time

START = 1_000_000.0      # monotonic wie eine Uptime: last=0.0 liegt in der Vergangenheit
WALL = 1_800_000_000.0   # Startwert der simulierten Wanduhr (die Box-Datei rechnet mit time.time())
TOL = 1e-4               # s: die Wanduhr liegt bei 1.8e9, dort sind 0.1 ms unter der Auflösung
PARK_TIMEOUT = 10.0      # s Echtzeit: Fangnetz gegen Hängen, keine Zeitannahme


class SimClock:
    """Simulierte Uhr, nur für llminvoke sichtbar (monkeypatch li.time).

    run() stellt die Zeit erst vor, wenn jeder Worker entweder geparkt oder
    zurückgekehrt ist — der Zeitplan hängt damit nicht vom Scheduler. Wirft ein
    Worker, landet die Ausnahme in ``errors`` (kein 10-s-Timeout, kein Hänger).
    """

    def __init__(self) -> None:
        self.now = START
        self.wall = WALL
        self.hits: list[float] = []  # Rückkehr-Zeitpunkte in simulierter Zeit
        self.errors: list[BaseException] = []  # Ausnahmen der Worker
        self._cv = threading.Condition()  # echte Synchronisation des Tests, keine Zeitannahme
        self._sleepers: list[tuple[float, threading.Event]] = []
        self._parked = 0

    def monotonic(self) -> float:
        return self.now

    def time(self) -> float:
        return self.wall

    def sleep(self, seconds: float) -> None:
        """Parken-Modus: die Zeit steht still, bis run() sie vorstellt."""
        if seconds <= 0:
            return
        event = threading.Event()
        with self._cv:
            self._sleepers.append((self.now + seconds, event))
            self._parked += 1
            self._cv.notify_all()
        event.wait(PARK_TIMEOUT)

    def record(self, sleeps: list[float]) -> None:
        """Aufzeichnen-Modus: sleep() wird notiert, die Zeit springt sofort weiter."""
        def sleep(seconds: float) -> None:
            sleeps.append(seconds)
            self.wait(seconds)

        self.sleep = sleep  # Instanzattribut — es steht vor der Methode

    def __getattr__(self, name: str):  # alles andere (perf_counter, strftime …) bleibt echt
        return getattr(time, name)

    def run(self, body, workers: int) -> list[float]:
        """`workers` Threads mit `body` starten, Zeit vorstellen bis alle zurückgekehrt sind."""
        threads = [threading.Thread(target=self._worker, args=(body,)) for _ in range(workers)]
        first_hit, first_error = len(self.hits), len(self.errors)
        for t in threads:
            t.start()
        with self._cv:
            self._settle(first_hit, first_error, workers)
            while self._sleepers:
                self._advance(min(wake for wake, _ in self._sleepers))
                self._settle(first_hit, first_error, workers)
        for t in threads:
            t.join(PARK_TIMEOUT)
        assert not any(t.is_alive() for t in threads), "Worker nicht zurückgekehrt — Deadlock im Takt?"
        return sorted(self.hits[first_hit:])

    def wait(self, seconds: float) -> None:
        """Zeit vergehen lassen, ohne dass jemand ruft."""
        with self._cv:
            self._advance(self.now + seconds)

    def _worker(self, body) -> None:
        try:
            body()
        except BaseException as exc:  # der Test wertet aus — kein geparkter Zombie-Thread
            with self._cv:
                self.errors.append(exc)
                self._cv.notify_all()
            return
        with self._cv:
            self.hits.append(self.now)
            self._cv.notify_all()

    def _settle(self, first_hit: int, first_error: int, workers: int) -> None:  # Aufrufer hält _cv
        arrived = lambda: len(self.hits) - first_hit + len(self.errors) - first_error + self._parked  # noqa: E731
        assert self._cv.wait_for(lambda: arrived() >= workers, PARK_TIMEOUT), (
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


class ScriptedRandom:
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
