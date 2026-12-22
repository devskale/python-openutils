"""Sampling je Modellkarte: die Empfehlung des Herstellers je Denk-Modus (2026-12-19).

SOTA: das Modell bringt seine Werte mit (``generation_config.json``, vLLM ``--generation-config auto``), Gateways setzen
nichts dazu, der Aufruf überschreibt nur bewusst. ``generation_config.json`` kennt nur einen Satz — Qwen empfiehlt aber
je Modus andere (mit Denken 1.0/0.95, ohne 0.7/0.8, nie Greedy). Darum trägt die Modellkarte ``sampling`` je Modus, die
Aufgabe nennt nur ihre Absicht (``stil: praezise``), und jedes Kettenglied bekommt das Profil SEINES Modells.
Hermetisch, kein Netz.
"""

from __future__ import annotations

import dataclasses
import re
import types

import pytest

import llminvoke
from llminvoke import config
from llminvoke.config import (
    DENKEN,
    OHNE_DENKEN,
    SAMPLING_FELDER,
    ModelRef,
    ResolvedConfig,
)

Q, G, M = ModelRef("hab", "q"), ModelRef("tu", "g"), ModelRef("x", "ohne-karte")
KARTEN = {"models": {
    "hab@q": {"supports_thinking": True, "thinking_knobs": {"switch": "enable_thinking", "efforts": ["low"]},
              "sampling": {"denken": {"temperature": 1.0, "top_p": 0.95}, "denken_praezise": {"temperature": 0.6},
                           "ohne_denken": {"temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5}}},
    "tu@g": {"supports_thinking": True, "thinking_knobs": {"switch": None, "efforts": ["low", "high"]},
             "sampling": {"denken": {"temperature": 1.0, "top_p": 0.95}}},
}}
AUS = {"chat_template_kwargs": {"enable_thinking": False}}


@pytest.fixture
def karten(monkeypatch):
    monkeypatch.setattr(config, "_load_registry", lambda: KARTEN)


def _cfg(**kw) -> ResolvedConfig:
    return ResolvedConfig(primary=Q, temperature=0.33, **kw)


def test_profil_je_modus_und_stil(karten):
    assert config.sampling_profil(Q, DENKEN, "praezise") == {"temperature": 0.6}
    assert config.sampling_profil(Q, OHNE_DENKEN, "praezise")["temperature"] == 0.7  # kein präzises → allgemeines
    assert config.sampling_profil(M, DENKEN) is None


def test_denk_modus(karten):
    assert config.denk_modus(Q, None, AUS) == OHNE_DENKEN
    assert config.denk_modus(Q, "off", {}) == OHNE_DENKEN
    assert config.denk_modus(G, "off", {}) == DENKEN  # GLM hat keinen Ausschalter
    assert config.denk_modus(Q, None, {}) == DENKEN  # Server-Standard: denkt, wer kann
    assert config.denk_modus(M, None, {}) == OHNE_DENKEN


def test_ohne_absicht_gilt_der_server_standard_der_karte(monkeypatch):
    """Qwen 4 (2026-12-22): kann denken, tut es ohne Angabe aber nicht — sonst liefe es mit dem Denk-Profil."""
    karte = {**KARTEN["models"]["hab@q"], "thinking_default": False}  # YAML liest „off“ als False
    monkeypatch.setattr(config, "_load_registry", lambda: {"models": {"hab@q": karte}})
    assert config.denk_modus(Q, None, {}) == OHNE_DENKEN
    assert config.denk_modus(Q, "medium", {}) == DENKEN
    assert config.denk_modus(Q, None, {"chat_template_kwargs": {"enable_thinking": True}}) == DENKEN
    assert llminvoke._glied_sampling(Q, _cfg(), {})[0] == 0.7


def test_glied_bekommt_das_profil_seiner_karte(karten):
    t, kw = llminvoke._glied_sampling(Q, _cfg(), AUS)
    assert t == 0.7 and kw["extra_body"] == {"top_p": 0.8, "presence_penalty": 1.5} and kw["chat_template_kwargs"]
    t, kw = llminvoke._glied_sampling(Q, _cfg(stil="praezise"), {})
    assert t == 0.6 and "extra_body" not in kw
    assert llminvoke._glied_sampling(M, _cfg(), AUS) == (0.33, AUS)  # ohne Karte: Temperatur der Aufgabe


def test_ausdrueckliches_des_aufrufs_geht_vor(karten):
    t, kw = llminvoke._glied_sampling(Q, _cfg(temperatur_fest=True), {**AUS, "extra_body": {"top_p": 0.5}})
    assert t == 0.33 and kw["extra_body"] == {"top_p": 0.5, "presence_penalty": 1.5}


def test_override_im_aufruf_markiert_die_temperatur_als_fest(karten):
    kw = {k: None for k in ("package", "client", "task", "model", "provider", "max_tokens", "max_attempts", "env_prefix")}
    assert llminvoke._resolve_call_config(config=_cfg(), temperature=0.1, **kw).temperatur_fest
    assert not llminvoke._resolve_call_config(config=_cfg(), temperature=None, **kw).temperatur_fest


def test_direkter_weg_reicht_das_profil_als_extra_durch():
    assert llminvoke._direkt({"extra_body": {"top_k": 20}, "tools": []}) == {"extra": {"top_k": 20}, "tools": []}


def test_kette_schickt_je_glied_sein_profil(karten, monkeypatch):
    """Ein Ersatzmodell bekommt seine eigenen Werte, nicht die des Primärmodells."""
    gesehen = []

    def strom(**kw):
        gesehen.append((kw["model"], kw["temperature"]))
        if kw["model"] == Q.model:
            raise RuntimeError("kein gesundes Deployment")  # fällt vor dem ersten Token aus → nächstes Glied
        return iter([types.SimpleNamespace(  # bereits adaptierte Chunks (Duck-Typ-Vertrag)
            message=types.SimpleNamespace(content="ok", reasoning_content=None), thinking=None, usage=None)])

    monkeypatch.setattr(llminvoke, "_stream_via_openai_sdk", strom)
    cfg = dataclasses.replace(_cfg(backups=[G], request_kwargs={}, thinking="off"), base_url="https://gw/v1",
                              bearer="t", retry=config.RetryPolicy(attempts=1))
    assert "".join(llminvoke.stream_llm(config=cfg, prompt="x")) == "ok"
    assert gesehen == [(Q.model, 0.7), (G.model, 1.0)]  # Qwen aus = ohne Denken, GLM denkt trotzdem


# ── Katalog-Form (Gate): Profile nur mit bekannten Feldern, keine Greedy-Temperatur in Aufgaben ────────────

_PROFIL = re.compile(rf"^({DENKEN}|{OHNE_DENKEN})(_[a-z]+)?$")


def test_katalog_profile_tragen_nur_bekannte_felder():
    for name, karte in (config._load_registry().get("models") or {}).items():
        for profil, werte in (karte.get("sampling") or {}).items():
            assert _PROFIL.match(profil), (name, profil)
            assert set(werte) <= set(SAMPLING_FELDER), (name, profil)


def _temperaturen(knoten, pfad=""):
    if isinstance(knoten, dict):
        for k, v in knoten.items():
            if k == "temperature" and isinstance(v, (int, float)) and "sampling" not in pfad:
                yield pfad, v
            else:
                yield from _temperaturen(v, f"{pfad}/{k}")


def test_keine_aufgabe_setzt_eine_zahl_unter_dem_hersteller():
    """Niedrige Temperaturen in Aufgaben waren Greedy für Qwen (Endlosschleifen); die Absicht heißt ``stil``."""
    zu_kalt = [(p, t) for p, t in _temperaturen(config._load_registry()) if t < 0.5 and "/models/" not in p]
    assert not zu_kalt, zu_kalt


def test_gate_faengt_die_historische_verstossform():
    alt = {"packages": {"agentos": {"tasks": {"stepPasRoute": {"temperature": 0}}}}}
    assert [t for _, t in _temperaturen(alt)] == [0]


def _stile(knoten, pfad=""):
    """Jeder ``stil``, den eine Ebene des Katalogs nennt (default, Paket, Aufgabe), mit seinem Pfad."""
    if isinstance(knoten, dict):
        for k, v in knoten.items():
            if k == "stil" and isinstance(v, str):
                yield pfad, v
            elif k != "models":
                yield from _stile(v, f"{pfad}/{k}")


def _profil_stile(registry) -> set[str]:
    return {m.group(2)[1:] for karte in (registry.get("models") or {}).values()
            for profil in (karte.get("sampling") or {}) if (m := _PROFIL.match(profil)) and m.group(2)}


def test_jeder_stil_einer_aufgabe_hat_ein_profil_auf_einer_karte():
    """Ein Stil ohne Profil auf irgendeiner Karte fällt still auf das allgemeine Profil zurück — ein Tippfehler
    (`kreatv`) oder ein vergessenes Profil wirkt dann nie, und niemand merkt es."""
    reg = config._load_registry()
    bekannt = _profil_stile(reg)
    ohne = [(p, s) for p, s in _stile(reg) if s not in bekannt]
    assert not ohne, ohne


def test_stil_gate_faengt_einen_stil_ohne_profil():
    reg = {"models": {"x@m": {"sampling": {"ohne_denken_praezise": {"temperature": 0.3}}}},
           "packages": {"p": {"tasks": {"a": {"stil": "praezise"}, "b": {"stil": "kreatv"}}}}}
    assert [s for _, s in _stile(reg) if s not in _profil_stile(reg)] == ["kreatv"]
