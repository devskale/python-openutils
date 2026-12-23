"""Hermetische Tests für die daily model-gather routine (generate_models.py).

Verhalten entsteht aus Kombination — kein echter Netzwerk-Call, kein echter
Provider. Jede Testform entspricht einem historischen Verstoß:

- Cache war write-once-forever (prod: 4 Monate altes models.dev-Enrichment)
- Korrupter/truncated Cache hätte jeden künftigen Run gekillt (unkapterter
  json.load im Hot Path von main())
- Transient leerer Provider flog für 24h aus dem Listing (Listing-Flap)
- _stale_models.json wurde non-atomar geschrieben
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import generate_models as gm


# ------------------------------------------------------------------ #
# fetch_models_dev: TTL + stale-beats-none + corrupt-cache robustness
# ------------------------------------------------------------------ #
def _write_cache(tmp_path, payload, mtime=None):
    cache = tmp_path / "_models_dev_cache.json"
    cache.write_text(payload if isinstance(payload, str) else json.dumps(payload))
    if mtime is not None:
        os.utime(cache, (mtime, mtime))
    return cache


def test_cache_fresh_is_used_without_refetch(tmp_path, monkeypatch):
    cache = _write_cache(tmp_path, {"openai": {"models": {"gpt-x": {}}}},
                         mtime=time.time())
    monkeypatch.setattr(gm, "MODELS_DEV_CACHE", cache)
    calls = []
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *a, **k: calls.append(1) or (_ for _ in ()).throw(AssertionError("refetch!")),
    )
    data = gm.fetch_models_dev()
    assert data == {"openai": {"models": {"gpt-x": {}}}}
    assert calls == []


def test_cache_stale_triggers_refetch_and_atomic_rewrite(tmp_path, monkeypatch):
    cache = _write_cache(tmp_path, {"old": True}, mtime=time.time() - 30 * 86400)
    monkeypatch.setattr(gm, "MODELS_DEV_CACHE", cache)

    class Resp:
        def __enter(self):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"openai": {"models": {"fresh": {}}}}).encode()

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: Resp())
    monkeypatch.setattr("urllib.request.Request", lambda *a, **k: None)

    data = gm.fetch_models_dev()
    assert data == {"openai": {"models": {"fresh": {}}}}
    # atomic rewrite: no .tmp leftover, file replaced
    assert json.loads(cache.read_text())["openai"]["models"] == {"fresh": {}}
    assert not (tmp_path / "_models_dev_cache.json.tmp").exists()
    assert cache.stat().st_mtime > time.time() - 60


def test_refetch_failure_serves_stale_cache(tmp_path, monkeypatch):
    cache = _write_cache(tmp_path, {"old": True}, mtime=time.time() - 30 * 86400)
    monkeypatch.setattr(gm, "MODELS_DEV_CACHE", cache)

    def boom(*a, **k):
        raise OSError("network down")

    monkeypatch.setattr("urllib.request.urlopen", boom)
    monkeypatch.setattr("urllib.request.Request", lambda *a, **k: None)
    data = gm.fetch_models_dev()
    assert data == {"old": True}


def test_corrupt_cache_refetches_or_degrades_to_empty(tmp_path, monkeypatch):
    _write_cache(tmp_path, '{"truncated": ', mtime=time.time())
    monkeypatch.setattr(gm, "MODELS_DEV_CACHE", tmp_path / "_models_dev_cache.json")

    def boom(*a, **k):
        raise OSError("network down")

    monkeypatch.setattr("urllib.request.urlopen", boom)
    monkeypatch.setattr("urllib.request.Request", lambda *a, **k: None)
    assert gm.fetch_models_dev() == {}  # kein Crash — Run läuft ohne Enrichment weiter


# ------------------------------------------------------------------ #
# carry_forward_empty_providers: Listing-Flap-Schutz
# ------------------------------------------------------------------ #
def test_empty_provider_carried_forward():
    existing = {
        "groq": {"models": [{"id": "old-groq-1"}]},
        "openai": {"models": [{"id": "gpt-1"}]},
    }
    result = {"openai": {"models": [{"id": "gpt-1"}]}}  # groq transient leer
    carried = gm.carry_forward_empty_providers(result, existing, {"groq"})
    assert carried == 1
    assert result["groq"]["models"] == [{"id": "old-groq-1"}]


def test_provider_with_real_zero_models_not_carried():
    existing = {"dead": {"models": [{"id": "x"}]}}
    result = {}
    # 'dead' lieferte erfolgreich LEER (nicht in empty_providers — der Fetch
    # war ok): kein Carry, Modell-Tod decayt über last_seen/PRUNE_DAYS.
    assert gm.carry_forward_empty_providers(result, existing, set()) == 0
    assert "dead" not in result


def test_carry_never_overrides_fresh_result():
    existing = {"groq": {"models": [{"id": "stale"}]}}
    result = {"groq": {"models": [{"id": "fresh"}]}}
    gm.carry_forward_empty_providers(result, existing, {"groq"})
    assert result["groq"]["models"] == [{"id": "fresh"}]


# ------------------------------------------------------------------ #
# refresh_custom_aliases: fleet instances with their own endpoint aged
# between lazy /v1/models/{alias} calls (prod 2026-12-09: ubu 14 days stale)
# ------------------------------------------------------------------ #
class _Spec:
    def __init__(self, base_url=None, is_builtin=False, enabled=True,
                 requires_api_key=True, credgoo_service=None, provider="openai-compat"):
        self.base_url = base_url
        self.is_builtin = is_builtin
        self.enabled = enabled
        self.requires_api_key = requires_api_key
        self.credgoo_service = credgoo_service
        self.provider = provider


class _ListsViaBaseUrl:
    @classmethod
    def list_models(cls, api_key=None, base_url=None):
        return []


class _ListsNotViaBaseUrl:
    @classmethod
    def list_models(cls, api_key=None, account_id=None):
        return []


def _fleet(monkeypatch, list_impl, keys=None):
    """Hermetic fleet: two live custom endpoints, one keyless, one disabled,
    one dead, plus a builtin and a class-default instance that are NOT ours."""
    specs = {
        "groq": _Spec(is_builtin=True),
        "tu": _Spec(base_url=None),
        "ubu": _Spec("http://127.0.0.1:22080/audio/v1", credgoo_service="ubugrill-tts"),
        "ubu-old": _Spec("http://127.0.0.1:9/v1", enabled=False),
        "dead": _Spec("http://127.0.0.1:1/v1", credgoo_service="dead-svc"),
        "keyless": _Spec("http://127.0.0.1:5/v1", requires_api_key=False),
    }
    calls = []

    def fake_list(alias, token):
        calls.append((alias, token))
        return list_impl(alias, token)

    monkeypatch.setattr("uniinfer.config.instances.get_instances", lambda: specs)
    monkeypatch.setattr("uniinfer.provider_access.list_models_for_provider", fake_list)
    key_map = {"ubugrill-tts": "k-ubu", "dead-svc": "k-dead"} if keys is None else keys
    monkeypatch.setattr("credgoo.get_api_key", lambda service=None, **kw: key_map.get(service))
    classes = {"openai-compat": _ListsViaBaseUrl, "cloudflare": _ListsNotViaBaseUrl}
    monkeypatch.setattr(
        "uniinfer.ProviderFactory.get_provider_class", staticmethod(lambda provider: classes[provider])
    )
    return calls


def test_refresh_custom_aliases_refetches_live_custom_endpoints_only(monkeypatch):
    calls = _fleet(monkeypatch, lambda alias, token: ["m1", "m2"])
    counts = gm.refresh_custom_aliases()
    assert counts == {"dead": 2, "keyless": 2, "ubu": 2}
    # sorted alias order; the instance's own credgoo key rides as its provider key, keyless → ""
    assert calls == [("dead", "k-dead"), ("keyless", ""), ("ubu", "k-ubu")]


def test_refresh_custom_aliases_dead_member_is_logged_not_raised(monkeypatch, caplog):
    def list_impl(alias, token):
        if alias == "dead":
            raise RuntimeError("connection refused")
        return ["m1"]

    _fleet(monkeypatch, list_impl)
    with caplog.at_level("WARNING", logger="generate_models"):
        counts = gm.refresh_custom_aliases()
    assert counts == {"keyless": 1, "ubu": 1}
    assert "dead" in caplog.text and "refetch failed" in caplog.text


def test_refresh_custom_aliases_only_scope_and_missing_key(monkeypatch, caplog):
    calls = _fleet(monkeypatch, lambda alias, token: ["m1"], keys={"ubugrill-tts": "k-ubu", "dead-svc": None})
    with caplog.at_level("WARNING", logger="generate_models"):
        counts = gm.refresh_custom_aliases(only={"ubu", "dead"})
    # only= limits the sweep; a member without a key is skipped loudly, not attempted keyless
    assert calls == [("ubu", "k-ubu")]
    assert counts == {"ubu": 1}
    assert "no API key via credgoo 'dead-svc'" in caplog.text


def test_refresh_custom_aliases_credgoo_outage_skips_member(monkeypatch, caplog):
    calls = _fleet(monkeypatch, lambda alias, token: ["m1"])

    def broken(service=None, **kw):
        raise ConnectionError("airtable down")

    monkeypatch.setattr("credgoo.get_api_key", broken)
    with caplog.at_level("WARNING", logger="generate_models"):
        counts = gm.refresh_custom_aliases()
    # only the keyless instance survives a credgoo outage; the sweep itself does not raise
    assert counts == {"keyless": 1}
    assert calls == [("keyless", "")]
    assert "credgoo 'ubugrill-tts' failed" in caplog.text


def test_refresh_custom_aliases_carries_over_addressing_aliases_of_non_listing_providers(monkeypatch, caplog):
    # clef/cfrun route one Cloudflare model each via base_url and never list — before
    # 2026-12-09 the sweep (and the lazy route) hit them with a TypeError every day.
    specs = {
        "clef": _Spec("https://api.cloudflare.com/client/v4/accounts/x/ai/run/@cf/cloudflare/clef",
                      provider="cloudflare", credgoo_service="cloudflare"),
        "ubu": _Spec("http://127.0.0.1:22080/audio/v1", credgoo_service="ubugrill-tts"),
    }
    calls = []
    monkeypatch.setattr("uniinfer.config.instances.get_instances", lambda: specs)
    monkeypatch.setattr("uniinfer.provider_access.list_models_for_provider", lambda a, t: calls.append(a) or ["m"])
    monkeypatch.setattr("credgoo.get_api_key", lambda service=None, **kw: "k")
    classes = {"openai-compat": _ListsViaBaseUrl, "cloudflare": _ListsNotViaBaseUrl}
    monkeypatch.setattr("uniinfer.ProviderFactory.get_provider_class", staticmethod(lambda p: classes[p]))
    with caplog.at_level("INFO", logger="generate_models"):
        counts = gm.refresh_custom_aliases()
    assert calls == ["ubu"] and counts == {"ubu": 1}
    assert "clef" in caplog.text and "carried over" in caplog.text and "refetch failed" not in caplog.text


# ------------------------------------------------------------------ #
# merge_models_dev: reasoning_options + description passthrough
# ------------------------------------------------------------------ #
def test_merge_models_dev_copies_description_and_reasoning_options():
    models = [{"id": "m1"}, {"id": "m2", "description": "live", "capabilities": {"reasoning_options": ["low"]}}]
    dev_provider = {
        "models": {
            "m1": {
                "description": "from models.dev",
                "reasoning": True,
                "reasoning_options": ["low", "medium", "xhigh"],
            },
            "m2": {
                "description": "should not override",
                "reasoning_options": ["high"],
            },
        }
    }
    out = gm.merge_models_dev(models, dev_provider)
    assert out[0]["description"] == "from models.dev"
    assert out[0]["capabilities"]["reasoning"] is True
    assert out[0]["capabilities"]["reasoning_options"] == ["low", "medium", "xhigh"]
    assert out[1]["description"] == "live"
    assert out[1]["capabilities"]["reasoning_options"] == ["low"]


def test_merge_models_dev_omits_empty_reasoning_options():
    models = [{"id": "m1"}]
    dev_provider = {"models": {"m1": {"reasoning_options": []}}}
    out = gm.merge_models_dev(models, dev_provider)
    assert "reasoning_options" not in (out[0].get("capabilities") or {})


def test_merge_models_dev_uses_type_overrides_for_embed_dimensions():
    models = [{"id": "e1", "type": "chat"}]
    dev_provider = {"models": {"e1": {"limit": {"output": 1536}}}}
    out = gm.merge_models_dev(models, dev_provider, type_overrides={"e1": "embed"})
    assert out[0]["dimensions"] == 1536

