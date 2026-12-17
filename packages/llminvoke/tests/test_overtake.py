"""Stille Anfragen überholen: Die zweite, gleiche Anfrage darf gewinnen, ohne dass Fehler oder offene Ströme untergehen."""

import random
import threading
import time

import pytest

import llminvoke
from llminvoke.config import ModelRef, OvertakePolicy, resolve_overtake_policy

AFTER = 0.05


@pytest.fixture
def ref(monkeypatch):
    ref = ModelRef.parse(f"p{random.randint(1, 999)}@m{random.randint(1, 999)}")
    monkeypatch.setattr(llminvoke, "resolve_overtake_policy", lambda: OvertakePolicy(providers=(ref.provider,), after=AFTER, max_open=3))
    return ref


class Strom:
    def __init__(self):
        self.zu = threading.Event()

    def close(self):
        self.zu.set()


def _anfragen(*verhalten):
    """Je Anfrage ``(Wartezeit, Fehler oder None)``; gibt die Funktion und die geöffneten Ströme zurück."""
    stroeme, naechste, schloss = [Strom() for _ in verhalten], iter(range(len(verhalten))), threading.Lock()

    def oeffnen():
        with schloss:
            nr = next(naechste)
        warten, fehler = verhalten[nr]
        time.sleep(warten)
        if fehler:
            raise fehler
        return stroeme[nr], nr

    return oeffnen, stroeme


def test_schnelle_antwort_bleibt_bei_einer_anfrage(ref):
    oeffnen, stroeme = _anfragen((0, None))
    assert llminvoke._overtake(oeffnen, ref) == (stroeme[0], 0)


def test_zweite_ueberholt_und_die_erste_wird_geschlossen(ref):
    oeffnen, stroeme = _anfragen((AFTER * 6, None), (0, None))
    assert llminvoke._overtake(oeffnen, ref) == (stroeme[1], 1)
    assert stroeme[0].zu.wait(AFTER * 20) and not stroeme[1].zu.is_set()


def test_erste_darf_trotzdem_gewinnen(ref):
    oeffnen, stroeme = _anfragen((AFTER * 2, None), (AFTER * 8, None), (AFTER * 8, None))
    assert llminvoke._overtake(oeffnen, ref)[1] == 0
    assert stroeme[1].zu.wait(AFTER * 20)


def test_fehler_zaehlt_erst_wenn_keine_andere_mehr_laeuft(ref):
    oeffnen, stroeme = _anfragen((AFTER * 4, None), (0, ValueError("x")))
    assert llminvoke._overtake(oeffnen, ref) == (stroeme[0], 0)
    fehler = ValueError("y")
    with pytest.raises(ValueError, match="y"):
        llminvoke._overtake(_anfragen((0, fehler))[0], ref)


def test_anbieter_ohne_eintrag_bekommt_keine_zweite_anfrage(ref):
    oeffnen, stroeme = _anfragen((AFTER * 3, None))
    assert llminvoke._overtake(oeffnen, ModelRef.parse(f"anderer@{ref.model}")) == (stroeme[0], 0)


def test_katalog_ist_gueltig():
    policy = resolve_overtake_policy()
    assert policy.providers and policy.after > 0 and policy.max_open >= 2
