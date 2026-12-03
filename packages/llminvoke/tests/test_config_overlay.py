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


def test_overlay_blanket_yields_to_catalog_task_pin(monkeypatch, tmp_path):
    """Overlay default.model does NOT beat a catalog task pin (Owner 2026-11-02,
    0.3.5; lost with clients.yml, restored 2026-12-03 — the GLM pin for
    strukt2meta.kriterien took effect on no box). Endpoint stays overlay's."""
    _overlay(monkeypatch, tmp_path, {"default": {
        "model": "tu@qwen-3.8-27b", "backups": ["tu@qwen-3.8-27b"],
        "base_url": "https://gw.example/v1",
    }})
    r = config.resolve_model(package="strukt2meta", task="kriterien")
    assert r.model == "glm-5.3-744b-experimental"   # catalog task pin
    assert r.base_url == "https://gw.example/v1"     # overlay endpoint domain
    # blanket backups dropped: the chain comes from the catalog, never the
    # primary itself (2026-12-03: tu@qwen with backup tu@qwen on five boxes)
    assert [str(b) for b in r.backups] == ["tu@deepseek-v4-vision-exp-284b", "tu@qwen-3.8-27b"]
    assert all(str(b) != str(r.primary) for b in r.backups)


def test_overlay_blanket_still_rules_unpinned_tasks(monkeypatch, tmp_path):
    _overlay(monkeypatch, tmp_path, {"default": {"model": "tu@qwen-3.8-27b"}})
    r = config.resolve_model(package="agentos", task="stepAssess")   # no catalog pin
    assert r.model == "qwen-3.8-27b"


def test_bare_model_overlay_keeps_blanket_over_catalog_pin(monkeypatch, tmp_path):
    """dgx form: own single-model endpoint — a tu@… catalog pin is unroutable there."""
    _overlay(monkeypatch, tmp_path, {"default": {
        "model": "openai@nvidia/Qwen3.6-35B-A3B-NVFP4", "bare_model": True,
        "base_url": "http://127.0.0.1:8000/v1",
    }})
    r = config.resolve_model(package="strukt2meta", task="kriterien")
    assert r.model == "nvidia/Qwen3.6-35B-A3B-NVFP4"


def test_overlay_package_model_beats_catalog_task_pin(monkeypatch, tmp_path):
    _overlay(monkeypatch, tmp_path, {
        "default": {"model": "tu@qwen-3.8-27b"},
        "packages": {"strukt2meta": {"model": "tu@other-model"}},
    })
    r = config.resolve_model(package="strukt2meta", task="kriterien")
    assert r.model == "other-model"   # explicit overlay level = ops decision


def test_overlay_task_routing_wins(monkeypatch, tmp_path):
    _overlay(monkeypatch, tmp_path, {
        "default": {"model": "tu@qwen-3.8-27b"},
        "packages": {"pdf2md": {"tasks": {"vlm": {"model": "tu@other-model"}}}},
    })
    r = config.resolve_model(package="pdf2md", task="vlm")
    assert r.model == "other-model"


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
