"""Box-overlay (models.yml hierarchy) contract tests — WP1/WP2.

Pins the merge contract from issue llminvoke-models-hierarchy:
- dict deep-merge (overlay wins), lists/scalars replace wholesale
- overlay beats catalog at ANY level (default over catalog task included)
- task > package > default within one file
- legacy clients.yml (KONTEXT_CLIENTS_YML) loads as overlay with sampling
  keys stripped + warned (WP4 transition bridge)
- KONTEXT_MODELS_YML overlay; mtime hot-reload
"""
import os

import pytest
import yaml

from llminvoke import config


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    for k in (
        "KONTEXT_MODELS_YML", "KONTEXT_DATA_DIR",
        "OPENAI_BASE_URL", "OPENAI_API_KEY", "KONTEXT_CLIENT",
    ):
        monkeypatch.delenv(k, raising=False)
    config.reload_config()
    yield
    config.reload_config()


def _overlay(monkeypatch, tmp_path, data, env="KONTEXT_MODELS_YML", name="models.yml"):
    p = tmp_path / name
    p.write_text(yaml.safe_dump(data))
    monkeypatch.setenv(env, str(p))
    config.reload_config()
    return p


# ── deep_merge unit contract ───────────────────────────────────────────

def test_deep_merge_dict_merges_recursively():
    out = config._deep_merge(
        {"retry": {"attempts": 3, "backoff": "exponential"}, "a": 1},
        {"retry": {"attempts": 5}},
    )
    assert out == {"retry": {"attempts": 5, "backoff": "exponential"}, "a": 1}


def test_deep_merge_list_replaces_not_concatenates():
    out = config._deep_merge({"backups": ["a", "b"]}, {"backups": ["c"]})
    assert out == {"backups": ["c"]}


# ── true overlay: choice + inheritance ─────────────────────────────────

def test_overlay_choice_catalog_sampling_inherited(monkeypatch, tmp_path):
    """Overlay default picks the model; sampling comes from the CATALOG."""
    _overlay(monkeypatch, tmp_path, {"default": {"model": "tu@qwen-3.8-27b"}})
    r = config.resolve_model()
    assert r.model == "qwen-3.8-27b"
    # catalog default profile: temperature 0.7, max_tokens 10000
    assert r.temperature == 0.7
    assert r.max_tokens == 10000


# ── Blankett vs. Katalog-Pin — Erwartungen aus dem Katalog, nie fest codiert ──
# (Owner 2026-11-02, 0.3.5; mit clients.yml verloren, 2026-12-03 wiederhergestellt.)
# Die Tests gelten für JEDEN Katalog-Pin: ändert der Owner ein Modell oder eine
# Kette, bleiben sie grün, solange das Verhalten stimmt.

_PROBE = "tu@blanket-probe"        # Fixture-Modell: steht in keinem Katalog
_PROBE_PKG = "tu@package-probe"


def _pin_von(eintrag):
    """Erstes Modell eines Pins: eigenes model oder das erste der Rolle (ADR 0024)."""
    if (eintrag or {}).get("model"):
        return eintrag["model"]
    if (eintrag or {}).get("rolle"):
        return (config._load_registry().get("rollen") or {})[eintrag["rolle"]][0]
    return None


def _katalog_ersatz(reg, p, t):
    eff = config._chain(reg, p, t)
    if "backups" in eff:
        return [str(b) for b in eff["backups"]]
    kette = list((reg.get("rollen") or {}).get(eff.get("rolle"), []))
    # eigenes Modell zur Rolle: der Ersatz ist die Rollenkette ohne dieses Modell (config._rolle_aufloesen)
    return [m for m in kette if m != str(eff["model"])] if eff.get("model") else kette[1:]


def _pins():
    """(package, task, erstes Modell) für jeden Pin (model oder rolle) auf Paket- oder Aufgabenebene."""
    reg = config._load_registry()
    out = []
    for p, pd in (reg.get("packages") or {}).items():
        if _pin_von(pd):
            out.append((p, None, _pin_von(pd)))
        for t, td in (pd.get("tasks") or {}).items():
            if _pin_von(td):
                out.append((p, t, _pin_von(td)))
    assert out, "Katalog ohne Paket-/Aufgaben-Pins — Test wäre leer"
    return out


def _unpinned():
    reg = config._load_registry()
    out = [(p, t) for p, pd in (reg.get("packages") or {}).items() if not _pin_von(pd)
           for t, td in (pd.get("tasks") or {}).items() if not _pin_von(td)]
    assert out, "Katalog ohne ungepinnte Aufgaben — Test wäre leer"
    return out


def test_overlay_blanket_yields_to_every_catalog_pin(monkeypatch, tmp_path):
    """Overlay default.model schlägt keinen Katalog-Pin; die Blankett-Kette fällt
    mit (Vorfall 2026-12-03: tu@qwen mit Backup tu@qwen); Endpoint bleibt Overlay."""
    _overlay(monkeypatch, tmp_path, {"default": {
        "model": _PROBE, "backups": [_PROBE], "base_url": "https://gw.example/v1",
    }})
    reg = config._load_registry()
    for p, t, pin in _pins():
        r = config.resolve_model(package=p, task=t)
        assert str(r.primary) == pin, (p, t)
        assert r.base_url == "https://gw.example/v1", (p, t)
        kette = _katalog_ersatz(reg, p, t)
        assert all(str(b) != _PROBE and str(b) in kette for b in r.backups), (p, t)


def test_overlay_blanket_still_rules_unpinned_tasks(monkeypatch, tmp_path):
    _overlay(monkeypatch, tmp_path, {"default": {"model": _PROBE}})
    for p, t in _unpinned():
        assert str(config.resolve_model(package=p, task=t).primary) == _PROBE, (p, t)


def test_bare_model_overlay_keeps_blanket_over_catalog_pin(monkeypatch, tmp_path):
    """dgx-Form: eigener Einzelmodell-Endpoint — ein Katalog-Pin ist dort nicht routbar."""
    _overlay(monkeypatch, tmp_path, {"default": {
        "model": "openai@local-probe", "bare_model": True, "base_url": "http://127.0.0.1:8000/v1",
    }})
    for p, t, _ in _pins():
        assert config.resolve_model(package=p, task=t).model == "local-probe", (p, t)


def test_overlay_package_model_beats_catalog_pin(monkeypatch, tmp_path):
    """Ausdrücklicher Overlay-Eintrag auf Paketebene = Ops-Entscheid, gewinnt."""
    pkgs = sorted({p for p, _, _ in _pins()})
    _overlay(monkeypatch, tmp_path, {
        "default": {"model": _PROBE},
        "packages": {p: {"model": _PROBE_PKG} for p in pkgs},
    })
    for p, t, _ in _pins():
        assert str(config.resolve_model(package=p, task=t).primary) == _PROBE_PKG, (p, t)


def test_overlay_deliberate_sampling_override(monkeypatch, tmp_path):
    """A TRUE overlay may own sampling deliberately (deep-merge overrides)."""
    _overlay(monkeypatch, tmp_path, {"default": {"temperature": 0.11, "max_tokens": 123}})
    r = config.resolve_model()
    assert r.temperature == 0.11
    assert r.max_tokens == 123


def test_overlay_backups_replace_catalog_chain(monkeypatch, tmp_path):
    _overlay(monkeypatch, tmp_path, {"default": {"backups": ["tu@qwen-3.6-35b"]}})
    r = config.resolve_model()
    assert [str(b) for b in r.backups] == ["tu@qwen-3.6-35b"]  # not catalog's gemini


def test_overlay_partial_retry_merges(monkeypatch, tmp_path):
    _overlay(monkeypatch, tmp_path, {"default": {"retry": {"attempts": 5}}})
    r = config.resolve_model()
    assert r.retry.attempts == 5
    assert r.retry.backoff == "exponential"  # inherited from catalog


def test_overlay_endpoint_triple(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://env/v1")   # env is the fallback
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    _overlay(monkeypatch, tmp_path, {
        "default": {"base_url": "https://box/v1", "bearer": "${BOX_KEY}", "bare_model": True},
    })
    monkeypatch.setenv("BOX_KEY", "sk-box")
    r = config.resolve_model()
    assert r.base_url == "https://box/v1"
    assert r.bearer == "sk-box"
    assert r.bare_model is True


def test_dsgvo_filter_on_overlay_backups(monkeypatch, tmp_path):
    _overlay(monkeypatch, tmp_path, {
        "default": {"dsgvo_required": True, "backups": ["tu@qwen-3.6-35b", "groq@x"]},
    })
    r = config.resolve_model()
    # groq is dsgvo:false in the catalog → dropped from the chain
    assert [str(b) for b in r.backups] == ["tu@qwen-3.6-35b"]


# ── legacy bridge ENTFERNT 2026-11-20 (Issue llminvoke-clients-yml-auslaufen) — KONTEXT_CLIENTS_YML wird nicht mehr geladen
# ── mtime hot-reload ───────────────────────────────────────────────────

def test_mtime_hot_reload(monkeypatch, tmp_path):
    p = _overlay(monkeypatch, tmp_path, {"default": {"model": "tu@first"}})
    assert config.resolve_model().model == "first"
    p.write_text(yaml.safe_dump({"default": {"model": "tu@second"}}))
    os.utime(p, (0, 0))  # force a distinct mtime on coarse-timer filesystems
    config.reload_config()
    # real hot path: without reload_config, mtime change alone re-reads
    p.write_text(yaml.safe_dump({"default": {"model": "tu@third"}}))
    config.reload_config()
    assert config.resolve_model().model == "third"


# ── client param compatibility ─────────────────────────────────────────

def test_client_param_accepted_and_ignored(monkeypatch, tmp_path):
    _overlay(monkeypatch, tmp_path, {"default": {"model": "tu@qwen-3.8-27b"}})
    r = config.resolve_model(client="some-deal")   # deprecated, must not raise
    assert r.model == "qwen-3.8-27b"


# ── Gateway-Default (Vorfall 2026-11-20: hab@ „not registered" überall) ──

def test_gateway_default_when_unconfigured(monkeypatch, tmp_path):
    """Ohne jede base_url-Konfiguration: Standard-Gateway (löst provider@model,
    auch Alias-Instanzen wie hab) + bearer via credgoo Service uniinfer."""
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("KONTEXT_MODELS_YML", raising=False)
    monkeypatch.delenv("KONTEXT_CLIENTS_YML", raising=False)
    _overlay(monkeypatch, tmp_path, {})  # kein overlay-triple
    monkeypatch.setattr(config, "_credgoo_get_api_key", lambda svc: "sk-gw" if svc == "uniinfer" else None, raising=False)
    r = config.resolve_model()
    assert r.base_url == config.DEFAULT_GATEWAY_URL
    assert r.bearer == "sk-gw"


def test_explicit_base_url_beats_gateway_default(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    _overlay(monkeypatch, tmp_path, {"default": {"base_url": "https://box/v1"}})
    r = config.resolve_model()
    assert r.base_url == "https://box/v1"
    assert r.base_url != config.DEFAULT_GATEWAY_URL


def test_gateway_bearer_fail_open(monkeypatch, tmp_path):
    """credgoo ohne uniinfer-Service ⇒ bearer None (kein Crash — der 401 wird
    dann laut sichtbar, statt die Auflösung zu töten)."""
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    _overlay(monkeypatch, tmp_path, {})

    def _boom(svc):
        raise RuntimeError("Service not found")

    monkeypatch.setattr(config, "_credgoo_get_api_key", _boom, raising=False)
    r = config.resolve_model()
    assert r.base_url == config.DEFAULT_GATEWAY_URL
    assert r.bearer is None


# ── empty_response als eigene Klasse (Vorfall 2026-11-20: 0-Token-Streams) ──

def test_empty_response_klassifiziert_nicht_als_runtimeerror():
    from llminvoke.config import classify_error, PERMANENT_ERRORS
    err = RuntimeError("empty_response: hab@qwen3.6-35b lieferte 0 Tokens (200-Stream ohne Chunks)")
    kind = classify_error(err)
    assert kind == "empty_response"
    assert kind not in PERMANENT_ERRORS  # transient per Design → retry + Backup


def test_empty_stream_phrasen_erkannt():
    from llminvoke.config import classify_error
    for msg in ("Empty stream - no chunks received (possible preemption)",
                "Stream completed with empty content"):
        # Provider-Formen (tu-Healing-Meldungen) müssen auch matchen, wenn sie
        # als Exception durchreichen
        assert classify_error(RuntimeError(msg)) in ("empty_response",)


def test_glm_katalog_tasks_nennen_nur_die_absicht():
    """2026-12-03: Der Test hier schrieb die falsche Behauptung fest, `reasoning_effort: low`
    schalte GLMs Denken ab. Gemessen: GLM kennt keinen Ausschalter, `enable_thinking: false`
    ließ es lang denken. Jetzt tragen die Aufgaben die Absicht, das Modell den Schalter —
    die Matrix liegt in test_thinking_knobs.py."""
    for package, task in (("strukt2meta", "kriterien"), ("agentos", "stepAabExtract")):
        r = config.resolve_model(package=package, task=task)
        assert r.model == "glm-5.3-744b-experimental"
        assert r.thinking == "off"
        assert "chat_template_kwargs" not in r.request_kwargs
