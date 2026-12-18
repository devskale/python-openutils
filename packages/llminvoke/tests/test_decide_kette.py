"""decide() mit Ersatzmodell und Ausfall-Erkennung — wie call_llm.

Owner 2026-12-18: „ein Ersatz-Backup brauchen wir immer für alle Modelle“ und „eine
vernünftige Offline-Erkennung und Behandlung“. Anlass: die dgx war aus, das einzige
Entscheidungsmodell hab@d1-2B ohne Ersatz, jede Entscheidung scheiterte.

Modelle kommen aus dem ausgelieferten Katalog, nicht aus dem Test. Der Transport ist gemockt.
"""

import pytest

import llminvoke
from llminvoke import LLMChainExhausted, decide, model_outages
from llminvoke.config import _load_registry, get_model_info, resolve_model

_ANSWERS = {"q": {"type": "choice", "choice": "a", "probabilities": {"a": 0.9}}}


def _aufgaben():
    """(Paket, Aufgabe) für jedes Paket und jede Aufgabe des Katalogs; Aufgabe None = Paketebene."""
    for paket, pc in (_load_registry().get("packages") or {}).items():
        yield paket, None
        for aufgabe in (pc.get("tasks") or {}):
            yield paket, aufgabe


def _entscheidungsaufgaben():
    return [(p, t) for p, t in _aufgaben()
            if get_model_info(str(resolve_model(package=p, task=t).primary)).get("surface") == "systemone"]


@pytest.fixture(autouse=True)
def _nur_katalog(monkeypatch):
    monkeypatch.delenv("KONTEXT_MODELS_YML", raising=False)
    monkeypatch.setattr(llminvoke.config, "_load_overlay", lambda: {})


@pytest.fixture
def entscheidung():
    aufgaben = _entscheidungsaufgaben()
    assert aufgaben, "Katalog ohne Entscheidungsaufgabe"
    paket, aufgabe = aufgaben[0]
    return paket, aufgabe, [str(r) for r in resolve_model(package=paket, task=aufgabe).chain]


def _transport(drehbuch: dict[str, list[str]], gesehen: list[str]):
    """Je Modell eine Folge von Ausgängen ("ok" oder HTTP-Code); der letzte wiederholt sich."""

    def post(url, bearer, payload, timeout=45.0, deadline=None):
        modell = payload["model"]
        gesehen.append(modell)
        folge = drehbuch[modell]
        schritt = folge.pop(0) if len(folge) > 1 else folge[0]
        if schritt == "ok":
            return {"answers": _ANSWERS}
        raise RuntimeError(f'HTTP {schritt}: {{"detail":"x"}}')

    return post


def test_jede_kette_des_katalogs_hat_ersatz():
    ohne = [(p, t, [str(r) for r in c.chain]) for p, t in _aufgaben()
            if len((c := resolve_model(package=p, task=t)).chain) < 2]
    assert not ohne, f"Ketten ohne Ersatzmodell: {ohne}"


def test_entscheidungsketten_nur_aus_entscheidungsmodellen():
    for paket, aufgabe in _entscheidungsaufgaben():
        kette = resolve_model(package=paket, task=aufgabe).chain
        chat = [str(r) for r in kette if get_model_info(str(r)).get("surface") != "systemone"]
        assert not chat, f"{paket}.{aufgabe}: Chat-Modelle in der Entscheidungskette {chat}"


@pytest.mark.parametrize("ausfall", ["503", "502", "500"])
def test_ausgefallenes_erstmodell_wechselt_sofort_zum_ersatz(monkeypatch, entscheidung, ausfall):
    paket, aufgabe, kette = entscheidung
    gesehen: list[str] = []
    monkeypatch.setattr(llminvoke, "_systemone_post", _transport({kette[0]: [ausfall], kette[1]: ["ok"]}, gesehen))
    monkeypatch.setattr(llminvoke.time, "sleep", lambda s: pytest.fail(f"wartete {s} s trotz Ersatz"))
    assert decide("Text", {"q": {}}, package=paket, task=aufgabe) == _ANSWERS
    assert gesehen == kette[:2]


def test_permanenter_fehler_geht_zum_ersatz(monkeypatch, entscheidung):
    paket, aufgabe, kette = entscheidung
    gesehen: list[str] = []
    monkeypatch.setattr(llminvoke, "_systemone_post", _transport({kette[0]: ["404"], kette[1]: ["ok"]}, gesehen))
    assert decide("Text", {"q": {}}, package=paket, task=aufgabe) == _ANSWERS
    assert gesehen == kette[:2]


def test_box_ueberspringt_das_ausgefallene_modell(monkeypatch, entscheidung):
    """Nach den Ausfällen in Folge (default.outage.after) fragt die Box das Modell nicht mehr."""
    paket, aufgabe, kette = entscheidung
    gesehen: list[str] = []
    monkeypatch.setattr(llminvoke, "_systemone_post", _transport({kette[0]: ["503"], kette[1]: ["ok"]}, gesehen))
    after = llminvoke.resolve_outage_policy().after
    for _ in range(after):  # jeder Worker-Job ist ein eigener Prozess
        llminvoke._ausgefallen.clear()
        decide("Text", {"q": {}}, package=paket, task=aufgabe)
    assert kette[0] in model_outages()
    llminvoke._ausgefallen.clear()  # neuer Prozess: nur noch der Box-Merker zählt
    gesehen.clear()
    decide("Text", {"q": {}}, package=paket, task=aufgabe)
    assert gesehen == [kette[1]]


def test_erfolg_hebt_den_ausfall_auf(monkeypatch, entscheidung):
    paket, aufgabe, kette = entscheidung
    gesehen: list[str] = []
    drehbuch = {kette[0]: ["503"], kette[1]: ["ok"]}
    monkeypatch.setattr(llminvoke, "_systemone_post", _transport(drehbuch, gesehen))
    decide("Text", {"q": {}}, package=paket, task=aufgabe)
    llminvoke._ausgefallen.clear()
    drehbuch[kette[0]] = ["ok"]
    decide("Text", {"q": {}}, package=paket, task=aufgabe)
    assert kette[0] not in model_outages()


def test_ganze_kette_aus_nennt_alle_glieder(monkeypatch, entscheidung):
    paket, aufgabe, kette = entscheidung
    gesehen: list[str] = []
    monkeypatch.setattr(llminvoke, "_systemone_post", _transport({m: ["503"] for m in kette}, gesehen))
    monkeypatch.setattr(llminvoke.time, "sleep", lambda s: None)
    with pytest.raises(LLMChainExhausted) as exc:
        decide("Text", {"q": {}}, package=paket, task=aufgabe)
    assert all(m in str(exc.value) for m in kette)


def test_ausdrueckliches_modell_behaelt_den_ersatz(monkeypatch, entscheidung):
    paket, aufgabe, kette = entscheidung
    gesehen: list[str] = []
    monkeypatch.setattr(llminvoke, "_systemone_post", _transport({kette[0]: ["503"], kette[1]: ["ok"]}, gesehen))
    decide("Text", {"q": {}}, model=kette[0], package=paket, task=aufgabe)
    assert gesehen == kette[:2]

from llminvoke.config import ALARM, HINWEIS


def _stufen(mp) -> list[tuple[str, str]]:
    """Alarm-Stufen je Modell (Owner 2026-12-18: Ersatz übernimmt → Hinweis, nur ohne Ersatz Alarm)."""
    gesehen: list[tuple[str, str]] = []
    mp.setattr(llminvoke, "emit_alarm", lambda stufe, provider, model, *a, **k: gesehen.append((model, stufe)))
    return gesehen


def test_decide_ersatz_uebernimmt_ist_hinweis(monkeypatch, entscheidung):
    paket, aufgabe, kette = entscheidung
    stufen = _stufen(monkeypatch)
    monkeypatch.setattr(llminvoke, "_systemone_post", _transport({kette[0]: ["503"], kette[1]: ["ok"]}, []))
    llminvoke._ausgefallen.clear()
    decide("s", {"q": {"type": "choice"}}, package=paket, task=aufgabe)
    assert [s for _, s in stufen] == [HINWEIS]

def test_decide_ganze_kette_aus_endet_mit_alarm(monkeypatch, entscheidung):
    paket, aufgabe, kette = entscheidung
    stufen = _stufen(monkeypatch)
    monkeypatch.setattr(llminvoke, "_systemone_post", _transport({m: ["503"] for m in kette}, []))
    monkeypatch.setattr(llminvoke.time, "sleep", lambda s: None)
    llminvoke._ausgefallen.clear()
    try:
        decide("s", {"q": {"type": "choice"}}, package=paket, task=aufgabe)
    except llminvoke.LLMChainExhausted:
        pass
    assert [s for _, s in stufen][-1] == ALARM and {s for _, s in stufen[:-1]} <= {HINWEIS}
