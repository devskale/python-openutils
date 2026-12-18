"""Modellrollen (ADR 0024): ein Ort für den Modellwechsel.

Rollentabelle Katalog ← Flottendatei (rollen.yml neben dem echten Pfad des Box-Overlays oder
KONTEXT_ROLLEN_YML) ← Box-Overlay. Aufgaben nennen ``rolle:``; ein späteres ``model`` gewinnt,
behält aber den Ersatz der Rolle. Modellnamen der Tests sind erzeugt, die echten kommen aus dem Katalog.
"""

import os

import pytest
import yaml
from llminvoke import config as cfgmod
from llminvoke.config import _load_registry, get_model_info, resolve_model, rollen


def _schreibe(pfad, daten):
    pfad.write_text(yaml.safe_dump(daten, allow_unicode=True), encoding="utf-8")
    return pfad


@pytest.fixture(autouse=True)
def _frisch(monkeypatch):
    for k in ("KONTEXT_MODELS_YML", "KONTEXT_ROLLEN_YML", "KONTEXT_DATA_DIR",
              "LLMINVOKE_PIN_PROVIDER", "LLMINVOKE_PIN_MODEL"):
        monkeypatch.delenv(k, raising=False)
    cfgmod.reload_config()
    yield
    cfgmod.reload_config()


@pytest.fixture
def box(tmp_path, monkeypatch):
    """Box wie auf den Maschinen: Overlay als Link auf configs/box-models/<box>.yml, Flottendatei daneben."""
    configs = tmp_path / "configs" / "box-models"
    configs.mkdir(parents=True)
    ziel = _schreibe(configs / "box.yml", {"default": {"base_url": "http://gateway.invalid/v1"}})
    link = tmp_path / "models.yml"
    link.symlink_to(ziel)
    monkeypatch.setenv("KONTEXT_MODELS_YML", str(link))
    return configs


def _kette(**kw):
    return [str(r) for r in resolve_model(**kw).chain]


def _katalog_rolle_der_standardkette():
    return (_load_registry().get("default") or {}).get("rolle")


def _aufgabe_mit_eigenem_modell():
    """Eine Katalog-Aufgabe bzw. ein Paket mit eigenem model (ohne Rolle) — bleibt vom Rollenwechsel unberührt."""
    for p, pc in (_load_registry().get("packages") or {}).items():
        if "model" in pc and "rolle" not in pc:
            return p, None
        for t, tc in (pc.get("tasks") or {}).items():
            if isinstance(tc, dict) and "model" in tc and "rolle" not in tc:
                return p, t
    pytest.skip("Katalog ohne eigenes model")


def _aufgabe_mit_rolle(ausser: str | None = None):
    for p, pc in (_load_registry().get("packages") or {}).items():
        for t, tc in (pc.get("tasks") or {}).items():
            if isinstance(tc, dict) and tc.get("rolle") and tc["rolle"] != ausser:
                return p, t, tc["rolle"]
    pytest.skip("Katalog ohne Aufgabe mit Rolle")


# ── Katalog ────────────────────────────────────────────────────────────

def test_standard_kommt_aus_der_rolle():
    rolle = _katalog_rolle_der_standardkette()
    assert rolle, "Katalog-Standard nennt keine Rolle (ADR 0024)"
    assert _kette() == rollen()[rolle]
    assert resolve_model().rolle == rolle


def test_jede_rolle_hat_ersatz():
    kurz = {n: k for n, k in rollen().items() if len(k) < 2}
    assert not kurz, f"Rollen ohne Ersatz: {kurz}"


def test_jedes_modell_einer_rolle_steht_im_katalog():
    fehlt = {n: [m for m in k if not get_model_info(m)] for n, k in rollen().items()}
    assert not {n: f for n, f in fehlt.items() if f}, fehlt


def test_rolle_mischt_keine_oberflaechen():
    """Eine Kette spricht eine Oberfläche: Entscheidungen (systemone) und Chat nicht gemischt."""
    for name, kette in rollen().items():
        arten = {get_model_info(m).get("surface", "chat") for m in kette}
        assert len(arten) == 1, f"Rolle {name} mischt {arten}"


# ── Flottendatei und Overlay ───────────────────────────────────────────

def test_flottendatei_neben_dem_overlay_schaltet_die_rolle(box):
    rolle = _katalog_rolle_der_standardkette()
    neu = ["probe@flotte-a", "probe@flotte-b"]
    _schreibe(box / "rollen.yml", {"rollen": {rolle: neu}})
    assert _kette() == neu


def test_flottendatei_laesst_eigenes_modell_unberuehrt(box):
    p, t = _aufgabe_mit_eigenem_modell()
    vorher = _kette(package=p, task=t)
    _schreibe(box / "rollen.yml", {"rollen": {n: ["probe@x", "probe@y"] for n in rollen()}})
    assert _kette(package=p, task=t)[0] == vorher[0]


def test_flottendatei_wirkt_ohne_neustart(box):
    rolle = _katalog_rolle_der_standardkette()
    datei = _schreibe(box / "rollen.yml", {"rollen": {rolle: ["probe@eins", "probe@zwei"]}})
    assert _kette()[0] == "probe@eins"
    _schreibe(datei, {"rollen": {rolle: ["probe@drei", "probe@vier"]}})
    os.utime(datei, (os.stat(datei).st_atime, os.stat(datei).st_mtime + 5))
    assert _kette()[0] == "probe@drei"


def test_ausdrueckliche_flottendatei(tmp_path, monkeypatch):
    rolle = _katalog_rolle_der_standardkette()
    datei = _schreibe(tmp_path / "irgendwo.yml", {"rollen": {rolle: ["probe@env", "probe@env2"]}})
    monkeypatch.setenv("KONTEXT_ROLLEN_YML", str(datei))
    assert _kette()[0] == "probe@env"


def test_overlay_schlaegt_flotte(box):
    rolle = _katalog_rolle_der_standardkette()
    _schreibe(box / "rollen.yml", {"rollen": {rolle: ["probe@flotte", "probe@flotte2"]}})
    _schreibe(box / "box.yml", {"default": {"base_url": "http://gateway.invalid/v1"},
                                "rollen": {rolle: ["probe@box", "probe@box2"]}})
    assert _kette()[0] == "probe@box"


def test_overlay_aufgabe_mit_rolle_schlaegt_katalog_modell(box):
    p, t = _aufgabe_mit_eigenem_modell()
    rolle = _katalog_rolle_der_standardkette()
    eintrag = {"rolle": rolle} if t is None else {"tasks": {t: {"rolle": rolle}}}
    _schreibe(box / "box.yml", {"packages": {p: eintrag}})
    assert _kette(package=p, task=t) == rollen()[rolle]


def test_overlay_blankett_weicht_der_rolle_einer_aufgabe(box):
    p, t, rolle = _aufgabe_mit_rolle()
    _schreibe(box / "box.yml", {"default": {"model": "probe@blankett"}})
    assert _kette(package=p, task=t) == rollen()[rolle]


def test_spaeteres_modell_behaelt_den_ersatz_der_rolle(box):
    rolle = _katalog_rolle_der_standardkette()
    _schreibe(box / "box.yml", {"default": {"model": "probe@eigen"}})
    assert _kette() == ["probe@eigen", *[m for m in rollen()[rolle] if m != "probe@eigen"]]


def test_unbekannte_rolle_ist_laut(box):
    _schreibe(box / "box.yml", {"default": {"rolle": "gibt-es-nicht"}})
    with pytest.raises(ValueError, match="gibt-es-nicht"):
        resolve_model()
