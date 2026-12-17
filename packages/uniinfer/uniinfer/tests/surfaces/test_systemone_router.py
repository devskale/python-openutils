"""Systemone-Pass-Through: generisch über Instanz-Aliase, kein Modell-Hardcode.

Fälle:
- dgemma-ähnlicher keyless Custom-Alias → forwarded an base_url/systemone,
  alias@-Präfix gestript, Antwort relayed
- unbekannter Alias → 404
- fehlendes model-Feld → 400
- requires_api_key-Instanz ohne Token → 401 (Gate wie im Chat)
"""
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from uniinfer.config.instances import InstanceSpec
from uniinfer.proxy_routers.systemone import create_systemone_router


def _parse(model: str):
    alias, _, rest = model.partition("@")
    return alias, rest


def _app(spec, require_token=False):
    app = FastAPI()
    app.include_router(create_systemone_router(parse_provider_model=_parse))
    return TestClient(app)


def _spec(alias, keyless=True):
    return InstanceSpec(alias=alias, provider="openai-compat", is_builtin=False,
                        base_url=f"https://{alias}.example/v1",
                        requires_api_key=not keyless)


def test_forward_strips_prefix_and_relays(monkeypatch):
    spec = _spec("dgemma")
    monkeypatch.setattr("uniinfer.proxy_routers.systemone.resolve_instance",
                        lambda a: spec)
    monkeypatch.setattr("uniinfer.proxy_routers.systemone.instance_requires_api_key",
                        lambda a: False)

    captured = {}

    class Resp:
        status_code = 200
        def json(self):
            return {"answers": {"x": {"type": "noul", "noul": 0.9}}}

    async def fake_post(self, url, json=None, headers=None, timeout=None):
        captured["url"] = url
        captured["json"] = json
        return Resp()

    import httpx
    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    monkeypatch.setattr("uniinfer.core._shared_async_client",
                        lambda: httpx.AsyncClient())

    c = _app(spec)
    r = c.post("/v1/systemone", json={
        "model": "dgemma@google/diffusiongemma-26B-A4B-it",
        "state": {"note": "log line"},
        "questions": {"alarm": {"type": "noul", "text": "Alarm?"}},
    })
    assert r.status_code == 200
    assert r.json()["answers"]["x"]["noul"] == 0.9
    assert captured["url"] == "https://dgemma.example/v1/systemone"
    assert captured["json"]["model"] == "google/diffusiongemma-26B-A4B-it"  # prefix weg
    assert "state" in captured["json"] and "questions" in captured["json"]


def test_unknown_alias_404(monkeypatch):
    monkeypatch.setattr("uniinfer.proxy_routers.systemone.resolve_instance",
                        lambda a: (_ for _ in ()).throw(ValueError("nope")))
    c = _app(None)
    r = c.post("/v1/systemone", json={"model": "nope@m", "state": {}, "questions": {}})
    assert r.status_code == 404


def test_missing_model_400():
    c = _app(None)
    r = c.post("/v1/systemone", json={"state": {}, "questions": {}})
    assert r.status_code == 400
    assert "model" in r.json()["error"]["message"]


def test_api_key_instance_requires_token(monkeypatch):
    spec = _spec("gated", keyless=False)
    monkeypatch.setattr("uniinfer.proxy_routers.systemone.resolve_instance",
                        lambda a: spec)
    monkeypatch.setattr("uniinfer.proxy_routers.systemone.instance_requires_api_key",
                        lambda a: True)
    monkeypatch.setattr("uniinfer.proxy_routers.systemone.verify_provider_access",
                        lambda token, alias: (_ for _ in ()).throw(
                            PermissionError("no access")))
    c = _app(spec)
    r = c.post("/v1/systemone", json={"model": "gated@m", "state": {}, "questions": {}})
    assert r.status_code == 401


def test_keyed_instance_forwards_upstream_bearer(monkeypatch):
    """Keyed-Instanz: der von verify_provider_access aufgelöste Key wandert
    als Upstream-Bearer in den Forward (Gateway-Auth am Ziel, z.B. dgx
    model-proxy hinter einem Tunnel) — nicht nur als Caller-Gate."""
    spec = _spec("d3mini", keyless=False)
    monkeypatch.setattr("uniinfer.proxy_routers.systemone.resolve_instance",
                        lambda a: spec)
    monkeypatch.setattr("uniinfer.proxy_routers.systemone.instance_requires_api_key",
                        lambda a: True)
    monkeypatch.setattr("uniinfer.proxy_routers.systemone.verify_provider_access",
                        lambda token, alias: "sk-dgxp-upstream-token")

    captured = {}

    class Resp:
        status_code = 200
        def json(self):
            return {"answers": {"team": {"type": "choice", "choice": "billing"}}}

    async def fake_post(self, url, json=None, headers=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers
        return Resp()

    import httpx
    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    monkeypatch.setattr("uniinfer.core._shared_async_client",
                        lambda: httpx.AsyncClient())

    c = _app(spec)
    r = c.post("/v1/systemone",
               headers={"authorization": "Bearer caller-combo-token"},
               json={"model": "d3mini@vllm-sr/d3-mini", "state": {}, "questions": {}})
    assert r.status_code == 200
    assert captured["headers"]["Authorization"] == "Bearer sk-dgxp-upstream-token"


def _wrap_setup(monkeypatch, content, usage=None):
    """Instanz ohne base_url (built-in) + gefaktes Target für den Chat-Pfad."""
    spec = _spec("opencode", keyless=False)
    spec = InstanceSpec(alias="opencode", provider="opencode", is_builtin=True,
                        base_url=None, requires_api_key=True)
    monkeypatch.setattr("uniinfer.proxy_routers.systemone.resolve_instance",
                        lambda a: spec)
    monkeypatch.setattr("uniinfer.proxy_routers.systemone.instance_requires_api_key",
                        lambda a: True)
    monkeypatch.setattr("uniinfer.proxy_routers.systemone.verify_provider_access",
                        lambda token, alias: "sk-upstream")

    captured = {}

    class FakeTarget:
        def __init__(self, provider_model, api_key=None, **kw):
            captured["provider_model"] = provider_model
            captured["api_key"] = api_key

        async def acomplete(self, messages, **kw):
            captured["messages"] = messages
            from types import SimpleNamespace
            msg = SimpleNamespace(content=content)
            return SimpleNamespace(message=msg, usage=usage or {})

    monkeypatch.setattr("uniinfer.completion.Target", FakeTarget)
    return captured


def test_chat_wrap_fallback_answers_object(monkeypatch):
    """Built-in ohne base_url: Chat-Wrap, Content = direktes Answers-Objekt."""
    import json as _json
    content = _json.dumps({"team": {"type": "choice", "choice": "billing",
                                    "probabilities": {"billing": 0.9, "tech": 0.1}}})
    captured = _wrap_setup(monkeypatch, content)
    c = _app(None)
    r = c.post("/v1/systemone",
               headers={"authorization": "Bearer caller"},
               json={"model": "opencode@jev-1.13-free",
                     "state": {"s": "x"}, "questions": {"team": {}}})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["answers"]["team"]["choice"] == "billing"
    assert body["model"] == "opencode@jev-1.13-free"
    # Wrap-Payload: letzte user-Nachricht = JSON mit state+questions
    sent = _json.loads(captured["messages"][0]["content"])
    assert sent["state"] == {"s": "x"} and "team" in sent["questions"]
    assert captured["provider_model"] == "opencode@jev-1.13-free"
    assert captured["api_key"] == "sk-upstream"


def test_chat_wrap_fallback_answers_key(monkeypatch):
    """Content = {"answers": {...}} → inneres Objekt wird gehoben."""
    import json as _json
    content = _json.dumps({"answers": {"ok": {"type": "noul", "noul": 0.8}},
                           "usage": {"input_tokens": 5}})
    _wrap_setup(monkeypatch, content)
    c = _app(None)
    r = c.post("/v1/systemone",
               headers={"authorization": "Bearer caller"},
               json={"model": "opencode@jev-1.13", "state": {}, "questions": {}})
    assert r.status_code == 200
    assert r.json()["answers"]["ok"]["noul"] == 0.8


def test_chat_wrap_non_json_content_502(monkeypatch):
    _wrap_setup(monkeypatch, "Ich bin kein JSON, nur Text.")
    c = _app(None)
    r = c.post("/v1/systemone",
               headers={"authorization": "Bearer caller"},
               json={"model": "opencode@jev-1.13", "state": {}, "questions": {}})
    assert r.status_code == 502
    assert "Systemone dialect" in r.json()["error"]["message"]


def test_systemone_path_override(monkeypatch):
    """systemone_path: None → /systemone-Suffix; "" → base AS-IS; custom → Suffix."""
    import httpx

    for so_path, expected_url in [
        (None, "https://clef.example/v1/systemone"),
        ("", "https://clef.example/v1"),
        ("/ai/run/clef", "https://clef.example/v1/ai/run/clef"),
    ]:
        spec = InstanceSpec(alias="clef", provider="openai-compat", is_builtin=False,
                            base_url="https://clef.example/v1",
                            requires_api_key=False,
                            systemone_path=so_path)
        monkeypatch.setattr("uniinfer.proxy_routers.systemone.resolve_instance",
                            lambda a: spec)
        monkeypatch.setattr("uniinfer.proxy_routers.systemone.instance_requires_api_key",
                            lambda a: False)
        captured = {}

        class Resp:
            status_code = 200
            def json(self):
                return {"answers": {}}

        async def fake_post(self, url, json=None, headers=None, timeout=None):
            captured["url"] = url
            return Resp()

        monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
        monkeypatch.setattr("uniinfer.core._shared_async_client",
                            lambda: httpx.AsyncClient())
        monkeypatch.setattr("uniinfer.proxy_routers.systemone._resolve_credgoo_service",
                            lambda a: (_ for _ in ()).throw(Exception("no key")))
        c = _app(spec)
        r = c.post("/v1/systemone", json={"model": "clef@x", "state": {}, "questions": {}})
        assert r.status_code == 200, r.text
        assert captured["url"] == expected_url, (so_path, captured["url"])


def test_cf_result_wrapper_unwrapped(monkeypatch):
    """CF {success, result:{answers}} → flacher {answers}-Shape für Consumer."""
    import httpx
    spec = InstanceSpec(alias="clef-flash", provider="cloudflare", is_builtin=False,
                        base_url="https://cf.example/ai/run/clef-flash",
                        requires_api_key=False, systemone_path="")
    monkeypatch.setattr("uniinfer.proxy_routers.systemone.resolve_instance",
                        lambda a: spec)
    monkeypatch.setattr("uniinfer.proxy_routers.systemone.instance_requires_api_key",
                        lambda a: False)
    monkeypatch.setattr("uniinfer.proxy_routers.systemone._resolve_credgoo_service",
                        lambda a: (_ for _ in ()).throw(Exception("no key")))

    class Resp:
        status_code = 200
        def json(self):
            return {"success": True, "errors": [],
                    "result": {"model": "clef-flash",
                               "answers": {"team": {"type": "choice", "choice": "billing"}},
                               "usage": {"input_tokens": 10}}}

    async def fake_post(self, url, json=None, headers=None, timeout=None):
        return Resp()

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    monkeypatch.setattr("uniinfer.core._shared_async_client",
                        lambda: httpx.AsyncClient())
    c = _app(spec)
    r = c.post("/v1/systemone", json={"model": "clef-flash@clef-flash",
                                      "state": {}, "questions": {}})
    assert r.status_code == 200
    body = r.json()
    assert body["answers"]["team"]["choice"] == "billing"
    assert "result" not in body and "success" not in body


# ── Dialekt-Layer: decision (questions) vs. extraction (fields) ──────────

def _native_setup(monkeypatch, alias, so_path):
    """Native Instanz mit base_url + optionalem systemone_path."""
    spec = InstanceSpec(alias=alias, provider="cloudflare", is_builtin=False,
                        base_url=f"https://{alias}.example/ai/run",
                        requires_api_key=False,
                        systemone_path=so_path)
    monkeypatch.setattr("uniinfer.proxy_routers.systemone.resolve_instance",
                        lambda a: spec)
    monkeypatch.setattr("uniinfer.proxy_routers.systemone.instance_requires_api_key",
                        lambda a: False)

    captured = {}

    class Resp:
        status_code = 200
        def json(self):
            return {"fields": {"urgency": {"value": 4, "confidence": 0.9}}}

    async def fake_post(self, url, json=None, headers=None, timeout=None):
        captured["url"] = url
        captured["json"] = json
        return Resp()

    import httpx
    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    monkeypatch.setattr("uniinfer.core._shared_async_client",
                        lambda: httpx.AsyncClient())
    return captured


def test_extraction_native_passthrough(monkeypatch):
    """ Clairic-Fall: fields-Payload geht 1:1 an die native Instanz —
    systemone_path '/{model}' baut die URL aus EINER Familien-Instanz."""
    captured = _native_setup(monkeypatch, "cfrun", "/{model}")
    c = _app(None)
    r = c.post("/v1/systemone", json={
        "model": "cfrun@cf/cloudflare/clairic",
        "state": {"ticket": "Paket seit 5 Tagen weg"},
        "fields": {"urgency": {"type": "estimate", "unit": "1-5"},
                   "team": {"type": "enum", "options": ["billing", "versand"]}},
    })
    assert r.status_code == 200, r.text
    assert captured["url"] == "https://cfrun.example/ai/run/cf/cloudflare/clairic"
    fwd = captured["json"]
    assert fwd["model"] == "cf/cloudflare/clairic"  # alias@ gestrippt
    assert "fields" in fwd and "state" in fwd and "questions" not in fwd


def test_untyped_model_extraction_passthrough(monkeypatch):
    """Forward-kompatibel: ungetyptes Modell + fields → nativer Passthrough
    (Typisierung im Katalog kann nachgezogen werden)."""
    captured = _native_setup(monkeypatch, "futurebox", None)
    c = _app(None)
    r = c.post("/v1/systemone", json={
        "model": "futurebox@some/new-extractor",
        "state": {"s": 1}, "fields": {"x": {"type": "boolean"}}})
    assert r.status_code == 200
    assert captured["url"] == "https://futurebox.example/ai/run/systemone"
    assert "fields" in captured["json"]


def test_extraction_on_chatwrap_400(monkeypatch):
    """Extraction auf built-in ohne base_url: klarer 400 (Chat-Wrap kann kein
    Extraction — keine Output-Tokens), NICHT der kryptische 502."""
    spec = InstanceSpec(alias="cloudflare", provider="cloudflare", is_builtin=True,
                        base_url=None, requires_api_key=True)
    monkeypatch.setattr("uniinfer.proxy_routers.systemone.resolve_instance",
                        lambda a: spec)
    monkeypatch.setattr("uniinfer.proxy_routers.systemone.instance_requires_api_key",
                        lambda a: True)
    monkeypatch.setattr("uniinfer.proxy_routers.systemone.verify_provider_access",
                        lambda token, alias: "sk-upstream")
    c = _app(None)
    r = c.post("/v1/systemone",
               headers={"authorization": "Bearer caller"},
               json={"model": "cloudflare@@cf/cloudflare/clairic",
                     "state": {"s": 1}, "fields": {"x": {"type": "boolean"}}})
    assert r.status_code == 400
    assert "native instance" in r.json()["error"]["message"]


def test_body_without_questions_or_fields_400(monkeypatch):
    captured = _native_setup(monkeypatch, "cfrun", "/{model}")
    c = _app(None)
    r = c.post("/v1/systemone", json={"model": "cfrun@cf/cloudflare/clairic",
                                      "state": {}})
    assert r.status_code == 400
    assert "questions" in r.json()["error"]["message"] and "fields" in r.json()["error"]["message"]


def test_dialect_mismatch_catalog_400(monkeypatch):
    """Katalog-Typ ist Autorität: ein als 'decision' getyptes Modell lehnt
    einen fields-Payload ab statt ihn falsch durchzureichen.

    Das Typing kommt vom GEMOCKTEN Katalog: die Runtime-type_overrides.json
    wird vom models-refresh aus Live-Daten regeneriert (tote Backends wie
    vllm-sr/d3-mini werden geprunt, neue wie LiquidAI/d1-2B ergänzt) und
    ist als Fixture nicht deterministisch (Vorfall: Deploy-Gate amd rot
    nach d3-mini-Prune, lokal grün).
    """
    captured = _native_setup(monkeypatch, "d3mini", None)
    monkeypatch.setattr(
        "uniinfer.proxy_routers.systemone._catalog_systemone_type",
        lambda m: "decision" if m == "vllm-sr/d3-mini" else None)
    c = _app(None)
    r = c.post("/v1/systemone", json={
        "model": "d3mini@vllm-sr/d3-mini",
        "state": {}, "fields": {"x": {"type": "boolean"}}})
    assert r.status_code == 400
    assert "decision" in r.json()["error"]["message"]


def _vorlage_als_typ_tabelle(monkeypatch):
    """Die getrackte Vorlage statt der Laufzeit-Datei: die liegt nicht im Repo und fehlt auf frischen Checkouts."""
    import os

    import uniinfer.proxy_routers.systemone as so
    monkeypatch.setattr(so, "_TYPE_OVERRIDES_PATH", os.path.join(
        os.path.dirname(so.__file__), "..", "models", "type_overrides.default.json"))
    monkeypatch.setattr(so, "_type_overrides_cache", None)


def test_clairic_typed_extraction_in_catalog(monkeypatch):
    """type_overrides.json typed clairic als 'extraction' — questions-Payload
    auf ein Extraction-Modell wird abgelehnt."""
    captured = _native_setup(monkeypatch, "cfrun", "/{model}")
    _vorlage_als_typ_tabelle(monkeypatch)
    c = _app(None)
    r = c.post("/v1/systemone", json={
        "model": "cfrun@cf/cloudflare/clairic",
        "state": {}, "questions": {"q": {"type": "noul"}}})
    assert r.status_code == 400
    assert "extraction" in r.json()["error"]["message"]


def test_catalog_lookup_normalizes_leading_at(monkeypatch):
    """Live-Format: CF-Modell-ids tragen führendes '@' ('@cf/…'), die
    type_overrides-Keys nicht — der Typ-Lookup normalisiert, damit die
    Katalog-Autorität greift (sonst fällt clairic auf chat/Payload-Fallback)."""
    captured = _native_setup(monkeypatch, "cfrun", "/{model}")
    _vorlage_als_typ_tabelle(monkeypatch)
    c = _app(None)
    r = c.post("/v1/systemone", json={
        "model": "cfrun@@cf/cloudflare/clairic",
        "state": {}, "questions": {"q": {"type": "noul"}}})
    assert r.status_code == 400
    assert "extraction" in r.json()["error"]["message"]


def test_token_scope_resolves_alias_to_provider(monkeypatch):
    """Ein cloudflare-Token bedient ALLE Cloudflare-Instanz-Aliase (cfrun,
    clef, …): der Constraint-Check normalisiert Alias → spec.provider."""
    from uniinfer.proxy_services.token_registry import TokenRegistryError, check_token_constraints
    import pytest as _pytest

    spec = InstanceSpec(alias="cfrun", provider="cloudflare", is_builtin=False,
                        base_url="https://x.example", requires_api_key=True,
                        systemone_path="/{model}")
    d3 = InstanceSpec(alias="d3mini", provider="openai-compat", is_builtin=False,
                      base_url="http://127.0.0.1:18020/v1", requires_api_key=True,
                      credgoo_service="dgxp")
    specs = {"cfrun": spec, "d3mini": d3,
             "tu": InstanceSpec(alias="tu", provider="tu", is_builtin=True)}
    monkeypatch.setattr("uniinfer.config.instances.resolve_instance",
                        lambda a: specs[a])
    meta = {"tokens": {"deadbeef": {"providers": ["cloudflare", "dgxp"], "name": "t"}}}
    check_token_constraints("deadbeef", "cfrun", meta)    # cloudflare via provider
    check_token_constraints("deadbeef", "d3mini", meta)    # dgxp via credgoo_service
    with _pytest.raises(TokenRegistryError):
        check_token_constraints("deadbeef", "tu", meta)  # fremder Provider


# ── Selbstauskunft: Membership-Check (GET /models) + Model-Echo ──────────
# Vorfall 2026-11-02: /v1/systemone leitete hab@qwen3.6-35b still an den
# d1-2B-Container weiter (Instanz ignorierte das model-Feld, antwortete als
# LiquidAI/d1-2B). Zwei Guardrails gegen stilles Rerouting:
# 1. Membership: angefragtes Modell muss in der Instanz-Modellliste sein
# 2. Echo: Antwort-model muss dem angefragten Modell entsprechen

@pytest.fixture(autouse=True)
def _clear_models_cache():
    from uniinfer.proxy_routers import systemone as _so
    _so._instance_models_cache.clear()
    yield
    _so._instance_models_cache.clear()


def _native_probe_setup(monkeypatch, alias, models_result, response_model=None):
    """Native Instanz; GET /models liefert models_result (dict | Exception),
    POST antwortet mit optionalem model-Echo."""
    import httpx

    spec = InstanceSpec(alias=alias, provider="openai-compat", is_builtin=False,
                        base_url=f"https://{alias}.example/v1",
                        requires_api_key=False)
    monkeypatch.setattr("uniinfer.proxy_routers.systemone.resolve_instance",
                        lambda a: spec)
    monkeypatch.setattr("uniinfer.proxy_routers.systemone.instance_requires_api_key",
                        lambda a: False)

    captured = {"post_calls": 0, "get_url": None}

    class ModelsResp:
        status_code = 200
        def json(self):
            return models_result
        def raise_for_status(self):
            pass

    class Resp:
        status_code = 200
        def json(self):
            out = {"answers": {"x": {"type": "noul", "noul": 0.9}}}
            if response_model is not None:
                out["model"] = response_model
            return out

    async def fake_get(self, url, headers=None, timeout=None):
        captured["get_url"] = url
        if isinstance(models_result, Exception):
            raise models_result
        return ModelsResp()

    async def fake_post(self, url, json=None, headers=None, timeout=None):
        captured["post_calls"] += 1
        return Resp()

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)
    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    monkeypatch.setattr("uniinfer.core._shared_async_client",
                        lambda: httpx.AsyncClient())
    return captured


def test_unserved_model_rejected_404(monkeypatch):
    """Membership-Check: Modell nicht in der Instanz-Liste → 404 statt
    stillem Forward an das geladene Modell (Vorfall hab@qwen3.6-35b)."""
    captured = _native_probe_setup(
        monkeypatch, "habtest",
        models_result={"data": [{"id": "LiquidAI/d1-2B"}]})
    c = _app(None)
    r = c.post("/v1/systemone", json={
        "model": "habtest@qwen3.6-35b", "state": {}, "questions": {"q": {}}})
    assert r.status_code == 404, r.text
    err = r.json()["error"]["message"]
    assert "not served" in err and "qwen3.6-35b" in err
    assert "LiquidAI/d1-2B" in err  # sagt, was die Instanz STATDESSEN bedient
    assert captured["post_calls"] == 0  # nie weitergeleitet


def test_served_model_forwards_with_echo_ok(monkeypatch):
    """Modell in der Liste → Forward; Antwort-Echo == angefragt → 200."""
    _native_probe_setup(
        monkeypatch, "habok",
        models_result={"data": [{"id": "LiquidAI/d1-2B"}]},
        response_model="LiquidAI/d1-2B")
    c = _app(None)
    r = c.post("/v1/systemone", json={
        "model": "habok@LiquidAI/d1-2B", "state": {}, "questions": {"q": {}}})
    assert r.status_code == 200, r.text


def test_models_list_unavailable_fails_open(monkeypatch):
    """GET /models nicht ermittelbar (CF '{model}'-Instanzen, tote URLs) →
    Check übersprungen, Forward läuft (fail-open)."""
    import httpx as _hx
    captured = _native_probe_setup(
        monkeypatch, "nofail", models_result=_hx.ConnectError("no dns"))
    c = _app(None)
    r = c.post("/v1/systemone", json={
        "model": "nofail@whatever", "state": {}, "questions": {"q": {}}})
    assert r.status_code == 200, r.text
    assert captured["post_calls"] == 1


def test_model_echo_mismatch_502(monkeypatch):
    """Rauchmelder: Backend antwortet als ANDERES Modell als angefragt
    (silent rerouting) → 502 statt stiller Durchreichung."""
    _native_probe_setup(
        monkeypatch, "habecho",
        models_result={"data": [{"id": "qwen3.6-35b"}, {"id": "LiquidAI/d1-2B"}]},
        response_model="LiquidAI/d1-2B")
    c = _app(None)
    r = c.post("/v1/systemone", json={
        "model": "habecho@qwen3.6-35b", "state": {}, "questions": {"q": {}}})
    assert r.status_code == 502, r.text
    err = r.json()["error"]["message"]
    assert "LiquidAI/d1-2B" in err and "qwen3.6-35b" in err


# ── Nativer Weg über die Anbieter-Konfiguration (config/systemone.json) ─────

KURZNAME, VOLLER_NAME, FREMDES_MODELL = "modell-a", "Hersteller/Modell-A", "Hersteller/Modell-B"


@pytest.fixture(params=["anbieter", "alias"])
def native_provider(request):
    """(Alias, Anbieter) je nativ geführtem Anbieter — aus der Konfiguration, nicht aus dem Test."""
    from uniinfer.config import providers

    provider = next(p for p, v in providers._SYSTEMONE.items() if v.get("native"))
    return (provider if request.param == "anbieter" else f"{provider}-zweitkonto"), provider


def _ask_native(monkeypatch, alias, provider, response_model):
    """Instanz OHNE base_url; der Upstream führt KURZNAME und meldet sich als ``response_model``."""
    captured = _native_probe_setup(
        monkeypatch, alias, models_result={"data": [{"id": KURZNAME}]},
        response_model=response_model)
    spec = InstanceSpec(alias=alias, provider=provider, is_builtin=alias == provider,
                        base_url=None, requires_api_key=False)
    monkeypatch.setattr("uniinfer.proxy_routers.systemone.resolve_instance",
                        lambda a: spec)
    return captured, _app(None).post("/v1/systemone", json={
        "model": f"{alias}@{KURZNAME}", "state": "", "questions": {"q": {}}})


def test_native_provider_skips_chat_wrap(monkeypatch, native_provider):
    """Geht nativ an die Adresse des Anbieters, auch über einen Alias — und der
    volle Modellname im Echo gilt als dasselbe Modell."""
    from uniinfer.factory import ProviderFactory

    alias, provider = native_provider
    captured, r = _ask_native(monkeypatch, alias, provider, VOLLER_NAME)
    assert r.status_code == 200, r.text
    assert captured["post_calls"] == 1
    base = ProviderFactory.get_provider_class(provider)._DEFAULT_BASE_URL
    assert captured["get_url"] == f"{base}/models"


def test_native_provider_still_detects_other_model(monkeypatch, native_provider):
    """Die gelockerte Schreibweise verdeckt kein fremdes Modell."""
    _, r = _ask_native(monkeypatch, *native_provider, FREMDES_MODELL)
    assert r.status_code == 502, r.text


# ── Verhalten wie im Chat-Weg: Wartezeit, Fehlerform, Zählung ──────────


def _upstream(monkeypatch, status, payload, headers=None):
    """Keyless-Instanz vor einem Upstream mit fester Antwort; liefert (Client-Antwort, Zählungen)."""
    import httpx
    from uniinfer.proxy_services import key_usage, stats

    spec = _spec("upstream")
    monkeypatch.setattr("uniinfer.proxy_routers.systemone.resolve_instance", lambda a: spec)
    monkeypatch.setattr("uniinfer.proxy_routers.systemone.instance_requires_api_key", lambda a: False)

    def antwort(req):
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": KURZNAME}]})
        return httpx.Response(status, json=payload, headers=headers or {})

    monkeypatch.setattr("uniinfer.core._shared_async_client",
                        lambda: httpx.AsyncClient(transport=httpx.MockTransport(antwort)))
    counted = {"keys": [], "stats": []}
    monkeypatch.setattr(type(key_usage.get_key_usage()), "note",
                        lambda self, token, model, key=None: counted["keys"].append(model))
    monkeypatch.setattr(type(stats.get_stats()), "record",
                        lambda self, model, **kw: counted["stats"].append((model, kw)))
    r = _app(None).post("/v1/systemone", json={
        "model": f"upstream@{KURZNAME}", "state": "", "questions": {"q": {}}})
    return r, counted


def test_retry_after_reaches_the_caller(monkeypatch):
    r, _ = _upstream(monkeypatch, 429, {"error": {"message": "zu schnell"}}, {"Retry-After": "7"})
    assert r.status_code == 429
    assert r.headers["retry-after"] == "7"


@pytest.mark.parametrize("payload", [
    {"error": {"message": "Grund"}}, {"error": "Grund"}, {"detail": "Grund"},
    {"success": False, "errors": [{"code": 1, "message": "Grund"}]}])
@pytest.mark.parametrize("status", [400, 429, 500])
def test_upstream_errors_have_one_shape(monkeypatch, status, payload):
    r, _ = _upstream(monkeypatch, status, payload)
    assert r.status_code == status
    assert r.json()["error"]["message"] == "Grund"
    assert r.json()["error"]["code"] == status and r.json()["error"]["type"]


@pytest.mark.parametrize("status", [200, 429])
def test_every_upstream_request_is_counted(monkeypatch, status):
    _, counted = _upstream(monkeypatch, status, {"answers": {}, "usage": {"input_tokens": 9, "output_tokens": 1}})
    model = f"upstream@{KURZNAME}"
    assert counted["keys"] == [model]
    (name, kw), = counted["stats"]
    assert name == model and kw["status"] == status
    if status == 200:
        assert kw["usage"]["prompt_tokens"] == 9 and kw["usage"]["completion_tokens"] == 1


def test_native_answer_passes_unchanged(monkeypatch):
    """confidence ist ein eigenes Feld des Modells — das Gateway rechnet es nicht um."""
    answer = {"answers": {"c": {"type": "choice", "choice": "a", "confidence": 0.5,
                                "probabilities": {"a": 0.8, "b": 0.2}}}}
    r, _ = _upstream(monkeypatch, 200, answer)
    assert r.json() == answer
