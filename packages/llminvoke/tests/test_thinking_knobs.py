"""Denken: die Aufgabe nennt die Absicht, das Modell kennt seinen Schalter.

Gemessen 2026-12-03 am TU-Gateway (denk-schalter-sonde, 66 Aufrufe, Owner: „minimales
Denken bei den Modellen verwenden“):

  Qwen3        `chat_template_kwargs.enable_thinking: false`  schaltet aus
  DeepSeek-V4  `chat_template_kwargs.thinking: false`         schaltet aus (0 Denk-Tokens);
               ohne Schalter denkt es weiter, auch auf Stufe low (über 1.000 Tokens)
  GLM-5.3      kein Ausschalter (`thinking` ignoriert); nur die Stufe wirkt:
               low < high < max. `enable_thinking: false` ließ es in 4 von 5 Aufrufen
               lang denken — so stand es bis 2.12. im Katalog.

Hermetisch, kein Netz: Matrix, Katalog-Form, Auflösung und die Draht-Ebene je Kettenglied.
"""

from __future__ import annotations

import copy
import dataclasses
import types

import pytest

from llminvoke import config
from llminvoke.config import DENK_STUFEN, ModelRef, ResolvedConfig, RetryPolicy, thinking_kwargs

GLM = {"switch": None, "efforts": ["low", "high", "max"]}
DEEPSEEK = {"switch": "thinking", "efforts": ["low", "high", "max"]}
QWEN = {"switch": "enable_thinking", "efforts": ["low", "medium", "xhigh"]}


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    for k in ("KONTEXT_MODELS_YML", "KONTEXT_DATA_DIR", "LLMINVOKE_PIN_PROVIDER", "LLMINVOKE_PIN_MODEL"):
        monkeypatch.delenv(k, raising=False)
    config.reload_config()
    yield
    config.reload_config()


# ── Matrix: Absicht × Modell ────────────────────────────────────────────

@pytest.mark.parametrize("intent, knobs, erwartet", [
    # kein Modell-Wissen → bisheriges Mapping (ein Schalter für alle)
    ("off", None, {"chat_template_kwargs": {"enable_thinking": False}}),
    ("none", None, {"chat_template_kwargs": {"enable_thinking": False}}),
    ("low", None, {"reasoning_effort": "low"}),
    ("on", None, {}),
    (None, None, {}),
    # DeepSeek-V4: Schalter `thinking`
    ("off", DEEPSEEK, {"chat_template_kwargs": {"thinking": False}}),
    ("minimal", DEEPSEEK, {"chat_template_kwargs": {"reasoning_effort": "low", "thinking": True}}),
    ("low", DEEPSEEK, {"chat_template_kwargs": {"reasoning_effort": "low", "thinking": True}}),
    ("medium", DEEPSEEK, {"chat_template_kwargs": {"reasoning_effort": "high", "thinking": True}}),  # unbekannt → nächsthöhere
    ("high", DEEPSEEK, {"chat_template_kwargs": {"reasoning_effort": "high", "thinking": True}}),
    ("xhigh", DEEPSEEK, {"chat_template_kwargs": {"reasoning_effort": "max", "thinking": True}}),   # drüber → höchste
    ("on", DEEPSEEK, {}),
    # GLM-5.3: kein Schalter — aus = niedrigste Stufe
    ("off", GLM, {"chat_template_kwargs": {"reasoning_effort": "low"}}),
    ("none", GLM, {"chat_template_kwargs": {"reasoning_effort": "low"}}),
    ("minimal", GLM, {"chat_template_kwargs": {"reasoning_effort": "low"}}),
    ("low", GLM, {"chat_template_kwargs": {"reasoning_effort": "low"}}),
    ("medium", GLM, {"chat_template_kwargs": {"reasoning_effort": "high"}}),
    ("high", GLM, {"chat_template_kwargs": {"reasoning_effort": "high"}}),
    ("max", GLM, {"chat_template_kwargs": {"reasoning_effort": "max"}}),
    ("on", GLM, {}),
    # Qwen3: Schalter `enable_thinking`, Stufen laut TU
    ("off", QWEN, {"chat_template_kwargs": {"enable_thinking": False}}),
    ("minimal", QWEN, {"chat_template_kwargs": {"reasoning_effort": "low", "enable_thinking": True}}),
    ("medium", QWEN, {"chat_template_kwargs": {"reasoning_effort": "medium", "enable_thinking": True}}),
    ("high", QWEN, {"chat_template_kwargs": {"reasoning_effort": "xhigh", "enable_thinking": True}}),
    # nur Schalter, keine Stufen bekannt
    ("off", {"switch": "thinking", "efforts": []}, {"chat_template_kwargs": {"thinking": False}}),
    ("low", {"switch": "thinking", "efforts": []}, {"chat_template_kwargs": {"thinking": True}}),
])
def test_matrix_absicht_mal_modell(intent, knobs, erwartet):
    assert thinking_kwargs(intent, knobs) == erwartet


def test_stufen_sind_aufsteigend_und_lueckenlos_geordnet():
    assert DENK_STUFEN == tuple(sorted(DENK_STUFEN, key=DENK_STUFEN.index))
    assert DENK_STUFEN[0] == "minimal" and DENK_STUFEN[-1] == "max"


@pytest.mark.parametrize("roh, erwartet", [(None, None), (False, "off"), (True, "on"), ("OFF", "off"),
                                           (" Low ", "low"), (0.1, "0.1")])
def test_absicht_normalisieren_yaml_off_ist_bool(roh, erwartet):
    assert config.normalize_thinking(roh) == erwartet


# ── Katalog: die drei Modelle tragen ihre Schalter, keine Aufgabe widerspricht ihnen ──

def test_katalog_traegt_die_gemessenen_schalter():
    reg = config._load_registry()["models"]
    assert reg["tu@glm-5.3-744b-experimental"]["thinking_knobs"] == GLM
    assert reg["tu@deepseek-v4-vision-exp-284b"]["thinking_knobs"] == DEEPSEEK
    assert reg["tu@qwen-3.8-27b"]["thinking_knobs"] == QWEN


def test_katalog_ohne_verstoss_enable_thinking_an_fremden_schalter():
    """Gate: keine Aufgabe schickt `enable_thinking` an ein Modell mit anderem Schalter."""
    assert config.catalog_thinking_violations() == []


def test_gate_faengt_die_historische_verstossform():
    """Selbsttest des Gates: die Katalog-Zeile vom 2.12.2026 (GLM + enable_thinking false)."""
    reg = copy.deepcopy(config._load_registry())
    reg["packages"]["strukt2meta"]["tasks"]["kriterien"]["request_kwargs"] = {
        "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "low"}}
    funde = config.catalog_thinking_violations(reg)
    assert len(funde) == 1 and funde[0].startswith("strukt2meta.kriterien: tu@glm-5.3-744b-experimental")
    # die übrigen Aufgaben (Qwen ohne Schalter-Wissen, Schalter passt) bleiben legitim
    reg2 = copy.deepcopy(config._load_registry())
    reg2["packages"]["agentos"]["tasks"]["stepRoute"]["model"] = "tu@qwen-3.6-35b"
    reg2["packages"]["agentos"]["tasks"]["stepRoute"]["request_kwargs"] = {"chat_template_kwargs": {"enable_thinking": False}}
    assert config.catalog_thinking_violations(reg2) == []


def test_thinking_knobs_fuer_unbekanntes_modell_ist_none():
    assert config.thinking_knobs_for(ModelRef(provider="tu", model="gibt-es-nicht")) is None


# ── Auflösung: Absicht bleibt stehen, wenn das Primärmodell seinen Schalter kennt ──

def test_kriterien_absicht_bleibt_fuer_je_glied_stehen():
    r = config.resolve_model(package="strukt2meta", task="kriterien")
    assert r.primary == ModelRef(provider="tu", model="glm-5.3-744b-experimental")
    assert r.thinking == "off"
    assert r.request_kwargs == {}          # kein Schalter mehr, der für alle Glieder gilt


def test_modell_uebersteuert_bekommt_seinen_eigenen_schalter():
    """`--model tu@qwen-3.8-27b` (Bench, Team-Setting): die Absicht bleibt, der Schalter wechselt mit."""
    import llminvoke
    r = dataclasses.replace(config.resolve_model(package="strukt2meta", task="kriterien"),
                            primary=ModelRef(provider="tu", model="qwen-3.8-27b"))
    assert llminvoke._glied_kwargs(r.primary, r, {}) == {"chat_template_kwargs": {"enable_thinking": False}}


def test_modell_ohne_schalter_wissen_behaelt_das_legacy_mapping():
    r = config.resolve_model(env_prefix=None)  # Default-Modell der Box, kein thinking gesetzt
    assert r.thinking is None and r.request_kwargs == {}
    cfg = types.SimpleNamespace(thinking=None)
    import llminvoke
    assert llminvoke._glied_kwargs(ModelRef(provider="tu", model="x"), cfg, {"a": 1}) == {"a": 1}


def test_ausdrueckliche_argumente_des_aufrufs_gewinnen():
    import llminvoke
    cfg = types.SimpleNamespace(thinking="off")
    explicit = {"chat_template_kwargs": {"reasoning_effort": "high"}}
    assert llminvoke._glied_kwargs(ModelRef(provider="tu", model="glm-5.3-744b-experimental"), cfg, explicit) == explicit


def test_overlay_kann_die_absicht_pro_aufgabe_setzen(monkeypatch, tmp_path):
    import yaml
    p = tmp_path / "models.yml"
    p.write_text(yaml.safe_dump({"packages": {"pdf2md": {"tasks": {"decision": {"thinking": "off"}}}}}))
    monkeypatch.setenv("KONTEXT_MODELS_YML", str(p))
    config.reload_config()
    r = config.resolve_model(package="pdf2md", task="decision")
    # Primärmodell ohne Schalter-Wissen → Legacy in request_kwargs gefaltet (wie bisher)
    assert r.thinking is None
    assert r.request_kwargs.get("chat_template_kwargs") == {"enable_thinking": False}


# ── Draht-Ebene: jedes Kettenglied bekommt seinen Schalter ─────────────

def _glieder_urlaub(monkeypatch):
    """Fake-Gateway: zeichnet die request_kwargs je Glied auf; GLM fällt vor dem ersten Token aus."""
    import llminvoke
    gesehen = []

    def fake(*, provider, model, **kw):
        gesehen.append((model, kw["request_kwargs"]))
        if model.startswith("glm"):
            raise RuntimeError("kein gesundes Deployment")
        return iter([types.SimpleNamespace(  # bereits adaptierte Chunks (Duck-Typ-Vertrag)
            message=types.SimpleNamespace(content="ok", reasoning_content=None), thinking=None, usage=None)])

    monkeypatch.setattr(llminvoke, "_stream_via_openai_sdk", fake)
    return gesehen


def test_kette_schickt_je_glied_seinen_schalter(monkeypatch):
    import llminvoke
    gesehen = _glieder_urlaub(monkeypatch)
    cfg = dataclasses.replace(config.resolve_model(package="strukt2meta", task="kriterien"),
                              base_url="https://gateway/v1", bearer="tok",
                              retry=RetryPolicy(attempts=1))
    text = "".join(llminvoke.stream_llm(config=cfg, prompt="x"))
    assert text == "ok"
    # AAB-Kette (Owner 2026-12-03): GLM → DeepSeek → Qwen 3.8
    assert [m for m, _ in gesehen] == ["glm-5.3-744b-experimental", "deepseek-v4-vision-exp-284b"]
    assert gesehen[0][1]["chat_template_kwargs"] == {"reasoning_effort": "low"}      # GLM: Stufe, kein Schalter
    assert gesehen[1][1]["chat_template_kwargs"] == {"thinking": False}              # DeepSeek-Backup: sein Schalter
