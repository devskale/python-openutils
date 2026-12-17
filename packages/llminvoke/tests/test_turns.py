"""Schrittbudget der Agenten: Nachschlag auf Wunsch des Modells, Obergrenze, Endloslauf."""

from __future__ import annotations

import random

import pytest
from llminvoke import TurnBudget, TurnLimit, TurnLoop
from llminvoke.config import TurnPolicy, resolve_turn_policy


@pytest.fixture(params=range(5))
def policy(request):
    z = random.Random(request.param)
    start = z.randint(1, 10)
    return TurnPolicy(start=start, ceiling=start + z.randint(5, 30), repeats=z.randint(2, 5), ask="{used} von {left}", hint="schon gehabt")


def _bis_zur_rueckfrage(budget):
    while (frage := budget.begin()) is None:
        pass
    return frage


def test_nach_den_freien_schritten_kommt_die_rueckfrage(policy):
    budget = TurnBudget(policy)
    frage = _bis_zur_rueckfrage(budget)
    assert budget.used == policy.start + 1
    assert frage == f"{policy.start} von {policy.ceiling - policy.start - 1}"


def test_nachschlag_wie_gewuenscht(policy):
    budget = TurnBudget(policy)
    _bis_zur_rueckfrage(budget)
    wunsch = random.randint(1, policy.ceiling - budget.used)
    assert budget.extend(wunsch) == wunsch
    assert [budget.begin() for _ in range(wunsch)] == [None] * wunsch
    assert budget.begin() is not None if budget.used < policy.ceiling else True


@pytest.mark.parametrize("wunsch", [10**6, "viele", None])
def test_obergrenze_haelt_auch_bei_masslosem_wunsch(policy, wunsch):
    budget = TurnBudget(policy)
    with pytest.raises(TurnLimit):
        while True:
            if budget.begin() is not None:
                budget.extend(wunsch)
    assert budget.used == policy.ceiling


def test_gleicher_aufruf_mit_gleichem_ergebnis_ist_endloslauf(policy):
    budget = TurnBudget(policy)
    aufruf = {"tool": "lies", "args": {"zeile": random.randint(1, 99)}}
    assert budget.observe(aufruf, "x") == ""
    for _ in range(policy.repeats - 2):
        budget.observe({"tool": "anderes"}, random.random())  # dazwischen zählt nicht zurück
        assert budget.observe(aufruf, "x") == policy.hint
    with pytest.raises(TurnLoop):
        budget.observe(aufruf, "x")


def test_neues_ergebnis_ist_fortschritt(policy):
    budget = TurnBudget(policy)
    assert {budget.observe({"tool": "status"}, i) for i in range(policy.repeats * 3)} == {""}


def test_katalog_traegt_regeln_und_texte():
    p = resolve_turn_policy()
    assert p.ask.format(used=1, left=2) and p.hint
