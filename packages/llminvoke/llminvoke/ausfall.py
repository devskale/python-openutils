"""Ausfall des KI-Dienstes: ein Fehlertyp für alle Pakete, und das Warten, bis der Dienst wieder da ist.

Vertrag (Owner 2026-12-14): Antwortet der KI-Dienst nicht (5xx, 429, Zeitlimit, Verbindung, leere Antwort nach allen
Wiederholungen), ist das ein technischer Mangel, nie ein Ergebnis. ``KiAusfall`` erbt mit Absicht von ``BaseException``
(wie ``asyncio.CancelledError``): Ein ``except Exception`` zwischen Aufruf und Ergebnis baut daraus keine Ersatzantwort.

Aufteilung:

- hier: was ein Ausfall ist (``als_ausfall``), die Grenze um den Aufruf (``ausfall_grenze``) und das Warten
  (``mit_ausdauer``), denn nur llminvoke kennt Kette, Sperren und Probe;
- beim Aufrufer: die Arbeitseinheit, an der ein Lauf anhält, und der Stand, von dem er fortsetzt.

Eine schlechte Antwort (Endlosschleife, falsches Format) ist kein Ausfall: Dagegen hilft kein Warten.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from typing import Any, TypeVar

from .config import PERMANENT_ERRORS, RepetitionLoop, ResolvedConfig, classify_error, resolve_outage_policy

T = TypeVar("T")

# Bibliotheken auf dem Weg zum Dienst: ihre Fehler sind Dienstfehler, alles andere ist ein Programmfehler.
_WEG_ZUM_DIENST = ("openai", "httpx", "httpx2", "httpcore", "uniinfer", "llminvoke")


class KiAusfall(BaseException):
    """Der KI-Dienst hat nicht geantwortet. ``voruebergehend``: ein späterer Lauf kann gelingen."""

    ursache = "ki-dienst"

    def __init__(self, meldung: str = "", *, voruebergehend: bool = True):
        super().__init__(meldung)
        self.voruebergehend = voruebergehend


def als_ausfall(fehler: BaseException) -> KiAusfall | None:
    """*fehler* als ``KiAusfall``, oder None, wenn er nicht vom Weg zum KI-Dienst stammt."""
    if isinstance(fehler, KiAusfall):
        return fehler
    herkunft, name = type(fehler).__module__.split(".")[0], type(fehler).__name__
    if not (herkunft in _WEG_ZUM_DIENST or isinstance(fehler, (TimeoutError, ConnectionError))
            or (herkunft == "urllib" and name in ("URLError", "HTTPError"))):
        return None
    dauerhaft = getattr(fehler, "dauerhaft", None)  # LLMChainExhausted weiß es von jedem Glied
    if dauerhaft is None:
        dauerhaft = classify_error(fehler) in PERMANENT_ERRORS
    arten = ", ".join(dict.fromkeys(getattr(fehler, "arten", ())))
    return KiAusfall(f"{name}: {str(fehler)[:300]}" + (f" ({arten})" if arten else ""), voruebergehend=not dauerhaft)


@contextmanager
def ausfall_grenze() -> Iterator[None]:
    """Um jeden Aufruf des KI-Dienstes: Dienstfehler werden ``KiAusfall``, alles andere bleibt."""
    try:
        yield
    except Exception as fehler:  # noqa: BLE001 — hier wird eingeteilt, nicht geschluckt
        ausfall = als_ausfall(fehler)
        if ausfall is None:
            raise
        raise ausfall from fehler


def mit_grenze(ereignisse: Iterable[T]) -> Iterator[T]:
    """Wie ``ausfall_grenze`` für einen Strom (``iter_llm_events``): Fehler mitten im Strom zählen mit."""
    with ausfall_grenze():
        yield from ereignisse


def _gesperrt(cfg: ResolvedConfig) -> bool:
    """Überspringt diese Box gerade jedes Modell der Kette? Liest nur den Box-Merker und kostet keine Anfrage."""
    from . import model_outages

    aus = model_outages()
    return all(f"{r.provider}@{r.model}" in aus for r in cfg.chain)


def mit_ausdauer(aufruf: Callable[[], T], cfg: ResolvedConfig, *,
                 melden: Callable[[str], Any] = lambda _text: None) -> T:
    """``aufruf()`` ausführen und einen vorübergehenden Ausfall aussitzen, höchstens ``default.outage.wait.max`` Sekunden.

    Für Läufe im Hintergrund, die lieber später fertig werden als mit Lücken. Solange die Box alle Modelle der Kette
    sperrt, geht keine Anfrage hinaus: Die Probe hebt die Sperre auf, sobald eines wieder antwortet, sonst läuft sie ab.
    Ohne Sperre (429, leere Antwort, erster Ausfall) wachsen die Pausen. Danach, oder bei einem dauerhaften Fehler,
    geht der ``KiAusfall`` an den Aufrufer. Programmfehler und schlechte Antworten gehen sofort durch.
    """
    policy = resolve_outage_policy()
    ende, pause = time.monotonic() + policy.wait_max, policy.wait_step
    while True:
        try:
            with ausfall_grenze():
                try:
                    return aufruf()
                except RepetitionLoop as schleife:  # der Dienst antwortet, nur schlecht
                    schlecht = schleife
            raise schlecht
        except KiAusfall as ausfall:
            if not ausfall.voruebergehend or time.monotonic() + pause > ende:
                raise
            melden(f"KI-Dienst antwortet nicht, warte ({ausfall})")
        time.sleep(pause)
        while _gesperrt(cfg) and time.monotonic() + policy.wait_step <= ende:
            time.sleep(policy.wait_step)
        pause = min(pause * 2, policy.wait_max)
