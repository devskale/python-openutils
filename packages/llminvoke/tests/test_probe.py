"""Aktive Offline-Probe (ADR 0024): jedes Modell der Box prüfen, den Box-Merker setzen.

Transport gemockt; Modelle und Texte kommen aus dem Katalog.
"""

import json

import pytest

from llminvoke import model_outages
from llminvoke import probe as probe_mod
from llminvoke.config import (
    _load_registry,
    get_model_info,
    reload_config,
    resolve_model,
    rollen,
)


@pytest.fixture(autouse=True)
def _nur_katalog(monkeypatch):
    for k in ("KONTEXT_MODELS_YML", "KONTEXT_ROLLEN_YML", "KONTEXT_DATA_DIR"):
        monkeypatch.delenv(k, raising=False)
    reload_config()
    yield
    reload_config()


class _Choices:
    def __init__(self):
        self.choices = [object()]


def _transport(monkeypatch, tot: set[str]):
    """Chat und System-One gemockt; Modelle in ``tot`` laufen in einen Timeout."""
    gesehen = {"chat": [], "systemone": []}

    class _Completions:
        def create(self, *, model, messages, max_tokens):
            name = next(m for m in alle if m == model or m.endswith("@" + model))
            gesehen["chat"].append(name)
            if name in tot:
                raise TimeoutError("Request timed out.")
            return _Choices()

    class _Client:
        chat = type("C", (), {"completions": _Completions()})()

        def with_options(self, **_):
            return self

    def _post(url, bearer, payload, timeout=45.0, **_):
        gesehen["systemone"].append(payload["model"])
        if payload["model"] in tot:
            raise TimeoutError("timed out")
        return {"answers": {"probe": {"choice": "yes"}}}

    alle = [z.modell for z in probe_mod.ziele()]
    monkeypatch.setattr(probe_mod, "_get_openai_client", lambda base_url, bearer: _Client())
    monkeypatch.setattr(probe_mod, "_systemone_post", _post)
    return gesehen


def _katalog_modelle():
    reg = _load_registry()
    out = {str(r) for r in resolve_model().chain}
    for p, pc in (reg.get("packages") or {}).items():
        for t in [None, *(pc.get("tasks") or {})]:
            out |= {str(r) for r in resolve_model(package=p, task=t).chain}
    for kette in rollen().values():
        out |= set(kette)
    return out


def test_ziele_sind_alle_modelle_der_box():
    assert {z.modell for z in probe_mod.ziele()} == _katalog_modelle()


def test_jede_oberflaeche_bekommt_ihren_aufruf(monkeypatch):
    gesehen = _transport(monkeypatch, tot=set())
    befunde = probe_mod.probe()
    assert all(b.ok for b in befunde)
    for m in gesehen["systemone"]:
        assert get_model_info(m).get("surface") == "systemone"
    for m in gesehen["chat"]:
        assert get_model_info(m).get("surface", "chat") != "systemone"
    assert set(gesehen["chat"]) | set(gesehen["systemone"]) == _katalog_modelle()


def test_ausfall_sperrt_sofort_und_erfolg_hebt_auf(monkeypatch):
    erstes = rollen()[(_load_registry().get("default") or {})["rolle"]][0]
    _transport(monkeypatch, tot={erstes})
    probe_mod.probe()
    assert erstes in model_outages(), "ein Probe-Ausfall sperrt das Modell für die ganze Box, ohne zweiten Ausfall"
    _transport(monkeypatch, tot=set())
    probe_mod.probe()
    assert erstes not in model_outages()


def test_ausfall_eines_entscheidungsmodells(monkeypatch):
    systemone = next(m for k in rollen().values() for m in k if get_model_info(m).get("surface") == "systemone")
    _transport(monkeypatch, tot={systemone})
    befunde = {b.modell: b for b in probe_mod.probe()}
    assert not befunde[systemone].ok and befunde[systemone].art == "timeout"
    assert systemone in model_outages()


def test_json_ausgabe(monkeypatch, capsys):
    _transport(monkeypatch, tot=set())
    assert probe_mod.main(["--json"]) == 0
    daten = json.loads(capsys.readouterr().out)
    assert {b["modell"] for b in daten["befunde"]} == _katalog_modelle()
    assert daten["gesperrt"] == {}


def test_dauerausfall_sperre_haelt_bis_zur_naechsten_probe_und_alarmiert_einmal(monkeypatch):
    """Probe-Takt länger als die erste Pause darf keine Lücke lassen (GLM 2026-12-18): jede Probe verlängert."""
    import llminvoke as li
    from llminvoke.config import resolve_outage_policy

    erstes = rollen()[(_load_registry().get("default") or {})["rolle"]][0]
    alarme = []
    monkeypatch.setattr(probe_mod, "emit_alarm", lambda *a, **k: alarme.append(a))
    uhr = [li.time.time()]
    monkeypatch.setattr(li.time, "time", lambda: uhr[0])
    takt = resolve_outage_policy().pauses[0] * 0.9  # knapp unter der ersten Pause
    _transport(monkeypatch, tot={erstes})
    for _ in range(4):
        probe_mod.probe()
        uhr[0] += takt
        assert erstes in model_outages(), "Sperre lief zwischen zwei Proben ab"
    assert [a for a in alarme if erstes.endswith(a[2])] == [alarme[0]], "nur die neue Sperre alarmiert"


# ── Stufen, Verlauf, Zeitdiagramm (Owner 2026-12-18) ──────────────────────────────────────────

@pytest.fixture
def verlauf_datei(tmp_path, monkeypatch):
    pfad = tmp_path / "verlauf.jsonl"
    monkeypatch.setenv("LLMINVOKE_PROBE_VERLAUF", str(pfad))
    return pfad


def _stufen(monkeypatch) -> list[tuple[str, str, str]]:
    gesehen = []
    monkeypatch.setattr(probe_mod, "emit_alarm", lambda stufe, provider, model, art, msg, **k: gesehen.append((stufe, model, msg)))
    return gesehen


def test_neue_sperre_mit_ersatz_ist_nur_hinweis(monkeypatch, verlauf_datei):
    from llminvoke.config import ALARM, HINWEIS

    erstes = rollen()[(_load_registry().get("default") or {})["rolle"]][0]
    stufen = _stufen(monkeypatch)
    _transport(monkeypatch, tot={erstes})
    probe_mod.probe()
    assert [s for s, *_ in stufen] == [HINWEIS], "Ersatz übernimmt — der Nutzer muss es nicht wissen"
    assert ALARM not in [s for s, *_ in stufen]


def test_ganze_kette_aus_alarmiert_einmal(monkeypatch, verlauf_datei):
    from llminvoke.config import ALARM

    kette = rollen()[(_load_registry().get("default") or {})["rolle"]]
    stufen = _stufen(monkeypatch)
    _transport(monkeypatch, tot=set(kette))
    probe_mod.probe()
    probe_mod.probe()
    alarme = [m for s, _, m in stufen if s == ALARM and " → ".join(kette) in m]
    assert len(alarme) == 1, "nur die neu ganz ausgefallene Kette alarmiert, nicht jede Runde"


def test_verlauf_haelt_jede_runde_und_vergisst_altes(monkeypatch, verlauf_datei):
    import llminvoke.config as conf

    _transport(monkeypatch, tot=set())
    probe_mod.probe()
    probe_mod.probe()
    runden = probe_mod.verlauf()
    assert len(runden) == 2 and set(runden[-1]["befunde"]) == _katalog_modelle()
    behalten = conf.resolve_probe_policy().verlauf_stunden * 3600
    uhr = probe_mod.time.time() + behalten + 1
    monkeypatch.setattr(probe_mod.time, "time", lambda: uhr)
    probe_mod.probe()
    assert len(probe_mod.verlauf()) == 1, "Runden älter als verlauf_stunden fallen heraus"


def test_zeitdiagramm_zeigt_aus_seit_und_je_modell_eine_zeile():
    jetzt = 10_000_000.0
    modelle = sorted(_katalog_modelle())[:2]
    an, aus = modelle
    runden = [{"ts": jetzt - 3600 + i * 600, "befunde": {an: "ok", aus: "ok" if i < 3 else "timeout"}}
              for i in range(6)]
    zeilen = probe_mod.zeitdiagramm(runden, stunden=1, spalten=6, jetzt=jetzt)
    zeile = {m: next(z for z in zeilen if m in z) for m in modelle}
    z = probe_mod.ZEICHEN
    assert z["ok"] * 6 in zeile[an] and "aus seit" not in zeile[an]
    assert z["ok"] * 3 + z["aus"] * 3 in zeile[aus] and "aus seit" in zeile[aus]
    assert probe_mod.aus_seit(runden, aus) == runden[3]["ts"]


def test_zeitdiagramm_fuellt_bis_zur_naechsten_runde_und_kennzeichnet_offenen_beginn():
    """Spalten schmaler als der Probe-Takt zeigen den letzten Befund, nicht „keine Probe“ (grill 2026-12-18)."""
    jetzt = 10_000_000.0
    an, aus = sorted(_katalog_modelle())[:2]
    runden = [{"ts": jetzt - 3600 + i * 600, "befunde": {an: "ok", aus: "timeout"}} for i in range(6)]
    zeilen = probe_mod.zeitdiagramm(runden, stunden=1, spalten=60, jetzt=jetzt)  # 1 min je Zeichen, Takt 10 min
    z = probe_mod.ZEICHEN
    zeile_an = next(x for x in zeilen if an in x)
    assert z["leer"] not in zeile_an.split(an, 1)[1], "zwischen zwei Runden gilt der letzte Befund"
    assert "aus seit ≤ " in next(x for x in zeilen if aus in x), "Ausfall schon bei Verlaufsbeginn: offener Beginn"
