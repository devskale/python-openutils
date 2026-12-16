"""Testweite Isolation des Decision-Takts.

Jeder Test bekommt einen eigenen Takt-Zustand (Prozess) und eine eigene Box-Datei:
Sonst schreibt ein 429-Test seinen Cooldown in die echte /tmp-Datei und bremst
jede echte Decide auf der Maschine.
"""

import pytest

import llminvoke as li


@pytest.fixture(autouse=True)
def _eigener_decision_takt(monkeypatch, tmp_path):
    monkeypatch.setenv("LLMINVOKE_DECISION_PACE_FILE", str(tmp_path / "pace.json"))
    li._decision_pace_state.update(last=0.0, cooldown_until=0.0, strikes=0)


import pytest as _pytest


@_pytest.fixture(autouse=True)
def _kein_gemerkter_ausfall(monkeypatch, tmp_path):
    """Jeder Test beginnt ohne gemerkte Modell-Ausfälle (sonst überspringt er Glieder des Vortests)."""
    import llminvoke
    monkeypatch.setattr(llminvoke, "_ausgefallen", {})
    monkeypatch.setenv("LLMINVOKE_OUTAGE_FILE", str(tmp_path / "ausfall.json"))
