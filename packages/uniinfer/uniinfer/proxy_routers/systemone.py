"""Systemone: eine Tür für System-One-Modelle — decision UND extraction.

``POST /v1/systemone`` leitet an Instanz-Aliase weiter, dialekt-agnostisch:

- **decision** (``{"model", "state", "questions"}`` → ``{answers}``):
  jev, clef, d1-2B (dgx), …
- **extraction** (``{"model", "state", "fields"}`` → typisierte Feldwerte
  mit Confidence): clairic, … — Forward-Pass, keine Output-Tokens.

Zwei deklarative Achsen, kein Provider-Hardcode:

1. **Dialekt** ist eine Modell-Eigenschaft: ``type_overrides.json`` typed
   Modelle als ``decision``/``extraction`` (Katalog-Typ ist Autorität); der
   Payload-Shape (``questions`` vs. ``fields``) ist Fallback für Ungetypte
   und wird bei Typ-Konflikt mit klarer 400 abgelehnt.

2. **Transport** ist eine Instanz-Eigenschaft: Instanzen MIT ``base_url``
   werden nativ durchgereicht (Body 1:1, beide Dialekte), ebenso Anbieter,
   die ``config/systemone.json`` als ``native`` führt (samt Aliassen); alle
   übrigen built-ins gehen durch den Chat-Wrap, der NUR decision bedienen kann —
   Extraction-Modelle generieren keine Output-Tokens, Chat-Wrap ist dafür
   physikalisch unmöglich → 400 statt kryptischem 502.

``systemone_path``-Suffix pro Instanz: ``None`` → ``/systemone`` (native
vLLM/jev), ``""`` → base_url AS-IS, ``"/{model}"`` → Modell im Pfad (eine
Instanz pro Endpoint, z.B. CF Workers AI ``/ai/run`` für ALLE CF-Modelle).

Auth folgt dem Chat-Muster: keyless Instanzen kommen ohne Proxy-Token aus;
alles andere verlangt Provider-Zugang — der aufgelöste Key wird als
Upstream-Bearer weitergereicht.
"""
from __future__ import annotations

import json
import time

import httpx
from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from uniinfer.auth import get_optional_proxy_token, verify_provider_access
from uniinfer.config.instances import instance_requires_api_key, resolve_instance
from uniinfer.provider_access import _resolve_credgoo_service


# ── Dialekt-Layer: Modell-Eigenschaft, deklarativ aus dem Katalog ────────

_SYSTEMONE_TYPES = {"decision", "extraction"}
_type_overrides_cache: tuple[float, dict] | None = None


# Abweichender Ort der Typ-Tabelle (Tests lesen die getrackte Vorlage statt des Laufzeit-Stands).
_TYPE_OVERRIDES_PATH: str | None = None


def _catalog_systemone_type(bare_model: str) -> str | None:
    """``decision``/``extraction`` aus type_overrides.json (mtime-gecacht).

    Gleiche kuratierte Quelle wie der Katalog (``/v1/models``-Typ-Auflösung):
    Neu Modelle werden deklarativ getyped, kein Router-/Provider-Code nötig.
    """
    global _type_overrides_cache
    import os
    path = _TYPE_OVERRIDES_PATH or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "models", "type_overrides.json")
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return None
    if _type_overrides_cache is not None and _type_overrides_cache[0] == mtime:
        doc = _type_overrides_cache[1]
    else:
        try:
            import json as _json
            with open(path) as f:
                doc = _json.load(f).get("models", {})
            _type_overrides_cache = (mtime, doc)
        except (OSError, ValueError):
            return None
    t = doc.get(bare_model, doc.get(bare_model.lstrip("@")))
    return t if t in _SYSTEMONE_TYPES else None


def _dialect_from_body(body: dict) -> str | None:
    """``extraction`` wenn ``fields`` am Root, ``decision`` wenn ``questions``."""
    if isinstance(body.get("fields"), (dict, list)):
        return "extraction"
    if isinstance(body.get("questions"), dict):
        return "decision"
    return None


def _resolve_dialect(bare_model: str, body: dict) -> tuple[str | None, JSONResponse | None]:
    """Dialekt-Auflösung: Katalog-Typ ist Autorität, Payload-Shape Fallback.

    Rückgabe (Dialekt | None, Fehler-Response | None).
    """
    payload_dialect = _dialect_from_body(body)
    if payload_dialect is None:
        return None, _error(400, "systemone body must contain 'questions' (decision) "
                                 "or 'fields' (extraction)")
    catalog_type = _catalog_systemone_type(bare_model)
    if catalog_type is not None and catalog_type != payload_dialect:
        return None, _error(
            400, f"model '{bare_model}' is typed '{catalog_type}' in the "
                 f"catalog; body carries a {payload_dialect} payload "
                 f"({'fields' if payload_dialect == 'extraction' else 'questions'})")
    return payload_dialect, None


# ── Selbstauskunft: Instanz-Modellliste (GET /models), TTL-gecacht ──────
# Vorfall 2026-11-02: hab@qwen3.6-35b wurde still an den d1-2B-Container
# geroutet (Instanz mit EINEM geladenen Modell ignoriert das model-Feld im
# Body). Backends mit Modellliste self-describe ihre Fähigkeiten — der
# Router schaut hin statt Handpflege (type_overrides) zu betreiben.

_MODELS_TTL_OK = 60.0
_MODELS_TTL_FAIL = 10.0
_instance_models_cache: dict[str, tuple[float, "frozenset[str] | None"]] = {}


async def _instance_model_ids(base: str, headers: dict[str, str]) -> "frozenset[str] | None":
    """Modell-IDs der Instanz via GET {base}/models — Selbstauskunft.

    None = nicht ermittelbar (Endpoint fehlt/DNS/Timeout) → Aufrufer
    fail-open (z.B. CF-Instanzen mit ``systemone_path='/{model}'``, wo
    /models keine verlässliche Instanz-Liste liefert).
    """
    now = time.monotonic()
    hit = _instance_models_cache.get(base)
    if hit is not None and hit[0] > now:
        return hit[1]
    try:
        from uniinfer.core import _shared_async_client
        resp = await _shared_async_client().get(
            f"{base}/models", headers=headers, timeout=5)
        resp.raise_for_status()
        doc = resp.json()
        ids = frozenset(
            m["id"] for m in doc.get("data", [])
            if isinstance(m, dict) and m.get("id"))
        expires, val = now + _MODELS_TTL_OK, ids
    except Exception:
        expires, val = now + _MODELS_TTL_FAIL, None
    _instance_models_cache[base] = (expires, val)
    return val


def _systemone_base(spec) -> str:
    """Adresse des nativen Endpunkts — leer heißt Chat-Wrap.

    Erst die Instanz (``base_url``), sonst der Anbieter: führt ihn
    ``config/systemone.json`` als ``native``, gilt die Adresse seiner Klasse.
    So erben alle Aliasse des Anbieters den Weg ohne Overlay-Eintrag.
    """
    if spec.base_url:
        return spec.base_url.rstrip("/")
    from uniinfer.config.providers import has_native_systemone
    if not has_native_systemone(spec.provider):
        return ""
    from uniinfer.factory import ProviderFactory
    cls = ProviderFactory.get_provider_class(spec.provider)
    return (getattr(cls, "_DEFAULT_BASE_URL", None) or "").rstrip("/")


def _same_model(served: str, requested: str) -> bool:
    """Gleiches Modell trotz anderer Schreibweise (``LiquidAI/d1-3B`` = ``d1-3b``)?

    Gateways führen Modelle unter einem Kurznamen und melden den vollen Namen
    zurück: Organisation und Großschreibung zählen nicht, der Name schon.
    """
    return served.rsplit("/", 1)[-1].casefold() == requested.rsplit("/", 1)[-1].casefold()


_ERROR_TYPES = {400: "invalid_request_error", 401: "authentication_error", 403: "permission_error",
                404: "not_found_error", 429: "rate_limit", 504: "timeout_error"}


def _error(status: int, message: str, retry_after: str | None = None, **extra) -> JSONResponse:
    """Jeder Fehler in EINER Form: ``{"error": {message, type, code}}`` wie im Chat-Weg."""
    default = "upstream_error" if status >= 500 else "invalid_request_error"
    return JSONResponse(
        {"error": {"message": message, "type": _ERROR_TYPES.get(status, default), "code": status, **extra}},
        status_code=status, headers={"Retry-After": retry_after} if retry_after else None)


def _upstream_message(payload) -> str:
    """Fehlertext aus den Formen der Anbieter (OpenAI, FastAPI, Cloudflare, Klartext)."""
    if isinstance(payload, dict):
        for found in (payload.get("error"), payload.get("detail"), payload.get("errors"), payload.get("raw")):
            if isinstance(found, list) and found:
                found = found[0]
            if isinstance(found, dict):
                found = found.get("message") or json.dumps(found, ensure_ascii=False)
            if found:
                return str(found)
    return json.dumps(payload, ensure_ascii=False)[:2000]


def _record(token, provider_model: str, upstream_key, response: JSONResponse, usage, started: float) -> None:
    """Zählung wie im Chat-Weg: Verbrauch je Schlüssel und Statistik je Modell."""
    from uniinfer.proxy_services.key_usage import get_key_usage
    from uniinfer.proxy_services.stats import get_stats

    get_key_usage().note(token, provider_model, upstream_key)
    u = usage if isinstance(usage, dict) else {}
    get_stats().record(
        provider_model, status=response.status_code, latency_ms=(time.monotonic() - started) * 1000,
        usage={"prompt_tokens": u.get("prompt_tokens", u.get("input_tokens")),
               "completion_tokens": u.get("completion_tokens", u.get("output_tokens")),
               "total_tokens": u.get("total_tokens")})


def create_systemone_router(
    parse_provider_model=None,
) -> APIRouter:
    router = APIRouter()

    @router.post("/v1/systemone")
    async def systemone(
        request: Request,
        api_bearer_token: str | None = Depends(get_optional_proxy_token),
    ):
        try:
            body = await request.json()
        except Exception:
            return _error(400, "body must be JSON")

        model = body.get("model")
        if not model:
            return _error(400, "field 'model' ('alias@model') is required")

        if parse_provider_model is not None:
            alias, bare_model = parse_provider_model(model)
        else:
            alias, _, bare_model = model.partition("@")

        try:
            spec = resolve_instance(alias)
        except Exception as e:
            return _error(404, f"unknown instance '{alias}': {e}")

        dialect, dialect_err = _resolve_dialect(bare_model, body)
        if dialect_err is not None:
            return dialect_err

        # Auth: keyless Instanzen (public vLLM) brauchen keinen Proxy-Key;
        # alles andere verlangt Provider-Zugang wie im Chat-Flow. Der dabei
        # aufgelöste Key wird als Upstream-Bearer weitergereicht (Gateway-Auth
        # am Ziel, z.B. dgx model-proxy hinter einem Tunnel) statt verworfen.
        upstream_key = None
        if instance_requires_api_key(alias):
            try:
                upstream_key = verify_provider_access(api_bearer_token, alias)
            except Exception as e:
                return _error(getattr(e, "status_code", None) or 401, str(getattr(e, "detail", None) or e))
        else:
            try:
                from credgoo import get_api_key as _gk
                upstream_key = _gk(_resolve_credgoo_service(alias))
            except Exception:
                upstream_key = None

        base = _systemone_base(spec)
        if not base:
            if dialect != "decision":
                return _error(400, "extraction models need a native instance "
                                   "(base_url); chat-wrap only serves decision — "
                                   "extraction generates no output tokens")
            started = time.monotonic()
            response, usage = await _chat_wrap(alias, bare_model, body, upstream_key)
            _record(api_bearer_token, model, upstream_key, response, usage, started)
            return response

        forward = {k: v for k, v in body.items() if k != "model"}
        forward["model"] = bare_model  # bare id — Upstreams kennen kein alias@

        headers = {"Content-Type": "application/json"}
        if upstream_key:
            headers["Authorization"] = f"Bearer {upstream_key}"

        # Membership-Check: was bedient die Instanz wirklich? Ein Backend
        # mit EINEM geladenen Modell ignoriert das model-Feld im Body und
        # antwortet still mit seinem Modell — hier wird das angefragte
        # Modell gegen die Liste geprüft, BEFOR weitergeleitet wird.
        probe_headers = {"Authorization": f"Bearer {upstream_key}"} if upstream_key else {}
        served = await _instance_model_ids(base, probe_headers)
        if served is not None and bare_model not in served:
            return _error(404, f"model '{bare_model}' is not served by instance "
                               f"'{alias}' (serves: {', '.join(sorted(served))})")

        # Systemone-Ziel: Default /systemone-Suffix; Overlay kann pro Instanz
        # überschreiben ("" = base_url AS-IS, "/{model}" = Modell im Pfad —
        # eine Instanz pro Endpoint, z.B. CF Workers AI /ai/run).
        so_path = getattr(spec, "systemone_path", None)
        if so_path is None:
            so_path = "/systemone"
        if "{model}" in so_path:
            so_path = so_path.replace("{model}", bare_model.lstrip("/"))
        started = time.monotonic()
        response, usage = await _native(f"{base}{so_path}", forward, headers, bare_model)
        _record(api_bearer_token, model, upstream_key, response, usage, started)
        return response

    async def _native(url, forward, headers, bare_model):
        """1:1 an den nativen Endpunkt → (Antwort, usage)."""
        from uniinfer.core import _shared_async_client
        try:
            resp = await _shared_async_client().post(url, json=forward, headers=headers, timeout=60)
        except httpx.TimeoutException:
            return _error(504, f"upstream timeout at {url}"), None
        except Exception as e:
            return _error(502, f"upstream error: {e}"), None

        try:
            payload = resp.json()
        except Exception:
            payload = {"raw": resp.text[:2000]}
        if resp.status_code >= 400:
            # Wartezeit des Anbieters weitergeben: der Aufrufer richtet seine Pause danach.
            retry_after = getattr(resp, "headers", {}).get("retry-after")
            return _error(resp.status_code, _upstream_message(payload), retry_after), None
        # CF Workers AI wickelt System-One-Antworten in {success, result: …} —
        # für Consumer-Einheitlichkeit heben: flacher {answers, usage}-Shape
        # wie native vLLM/jev-Endpoints.
        if (isinstance(payload, dict) and payload.get("success") is True
                and isinstance(payload.get("result"), dict)):
            payload = payload["result"]
        usage = payload.get("usage") if isinstance(payload, dict) else None
        # Rauchmelder Silent Rerouting: antwortet das Backend als ANDERES
        # Modell als angefragt (Ignorieren des model-Felds, falscher Tunnel),
        # war der Request falsch geroutet — nicht still durchreichen.
        if (isinstance(payload, dict) and payload.get("model")
                and not _same_model(str(payload["model"]), bare_model)):
            return _error(502, f"upstream served model '{payload['model']}' but "
                               f"'{bare_model}' was requested"), usage
        return JSONResponse(payload, status_code=resp.status_code), usage

    async def _chat_wrap(alias, bare_model, body, api_key):
        """Fallback für Instanzen ohne natives /systemone (built-ins wie
        opencode/pollinations): {state, questions} als letzte user-Nachricht
        durch den Chat-Pfad des Providers (Target), Antwort-Content als JSON
        zurück im Systemone-Shape. Content = {answers: …} ODER direkt das
        Answers-Objekt (Jev-Dialekt). Nur für Decision-Modelle — der Router
        lehnt Extraction-Dialekt vor diesem Wrap ab. → (Antwort, usage)"""
        from uniinfer.completion import Target
        from uniinfer.errors import RateLimitError

        wrap_payload = {"state": body.get("state"), "questions": body.get("questions")}
        try:
            target = Target(f"{alias}@{bare_model}", api_key)
            resp = await target.acomplete(
                [{"role": "user", "content": json.dumps(wrap_payload)}])
        except RateLimitError as e:
            wait = getattr(e, "retry_after", None)
            return _error(429, f"chat-wrap upstream error: {e}", str(max(1, int(wait))) if wait else None), None
        except Exception as e:
            return _error(502, f"chat-wrap upstream error: {e}"), None

        usage = getattr(resp, "usage", None)
        usage = usage if isinstance(usage, dict) and usage else None

        content = getattr(getattr(resp, "message", None), "content", None)
        if not content or not isinstance(content, str):
            return _error(502, "chat-wrap: upstream returned no content"), usage
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            return _error(502, "chat-wrap: upstream content is not JSON "
                               "(model speaks no Systemone dialect)", content=content[:200]), usage

        answers = parsed.get("answers") if isinstance(parsed, dict) and "answers" in parsed else parsed
        out = {"model": f"{alias}@{bare_model}", "answers": answers}
        if usage:
            out["usage"] = usage
        return JSONResponse(out), usage

    return router
