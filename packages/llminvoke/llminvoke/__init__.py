"""llminvoke — shared LLM invocation layer for kontext.one.

Bridges uniinfer (the inference library) + credgoo (API key manager) behind
one small interface. Three invocation levels, all config-aware::

    call_llm   — retry + backoff + backup chain + extract → str   (recommended)
    invoke_llm — one-shot → raw response                        (escape hatch)
    stream_llm — streaming → Iterator[str]                      (before-first-token retry;
                  include_reasoning=True → StreamPiece-Stücke mit .kind, Denkphase live)

Model config (which model, params, backups, retry, DSGVO) resolves through
``resolve_model`` per the ADR 0004 precedence chain::

    env var  >  team-settings (DB)  >  clients.yml (runtime)  >  catalog default

See ``config.py`` for the resolver + ``ResolvedConfig`` shape.
"""
from __future__ import annotations

import json
import os
import queue
import random
import sys
import threading
import time
from dataclasses import replace
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from typing import Iterable, Iterator

from credgoo import get_api_key
from uniinfer import (
    ChatCompletionRequest,
    ChatMessage,
    ProviderFactory,
    extract_response_text,
)

from llminvoke.config import (
    PERMANENT_ERRORS,
    DecisionPolicy,
    REPETITION_LOOP,
    ModelRef,
    RepetitionLoop,
    ResolvedConfig,
    RetryPolicy,
    _deep_merge,
    _extract_retry_after,
    _retry_after_from_headers,
    classify_error,
    ALARM,
    alarm_stufe,
    emit_alarm,
    denk_modus,
    get_model_info,
    sampling_profil,
    is_dsgvo_provider,
    resolve_decision_policy,
    resolve_outage_policy,
    resolve_overtake_policy,
    resolve_repetition_policy,
    resolve_model,
    thinking_kwargs,
    thinking_knobs_for,
)
from llminvoke.ausfall import KiAusfall, als_ausfall, ausfall_grenze, mit_ausdauer, mit_grenze
from llminvoke.turns import TurnBudget, TurnLimit, TurnLoop

# Single Source: pyproject ist die einzige Versionsquelle — hier nur lesen
try:
    __version__ = _pkg_version("llminvoke")
except PackageNotFoundError:  # Quell-Checkout ohne Installation
    __version__ = "0.0.0+source"

__all__ = [
    # invocation
    "invoke_llm",
    "call_llm",
    "stream_llm",
    "decide",
    "StreamPiece",
    "iter_llm_events",
    "create_provider",
    # fo-t7: empty-chain failure signal
    "LLMChainExhausted",
    "RepetitionLoop",
    # Ausfall des Dienstes: ein Typ für alle Pakete, Warten statt Lücken
    "KiAusfall",
    "als_ausfall",
    "ausfall_grenze",
    "mit_ausdauer",
    "mit_grenze",
    # Schrittbudget der Agenten
    "TurnBudget",
    "TurnLimit",
    "TurnLoop",
    # config (ADR 0004)
    "resolve_model",
    "ResolvedConfig",
    "RetryPolicy",
    "DecisionPolicy",
    "ModelRef",
    "get_model_info",
    "is_dsgvo_provider",
    "classify_error",
    "emit_alarm",
    "call_llm_with_usage",
    "call_llm_with_meta",
]


# ════════════════════════════════════════════════════════════════════════
# Provider + message helpers
# ════════════════════════════════════════════════════════════════════════

def create_provider(provider: str, *, base_url: str | None = None, api_key: str | None = None):
    """credgoo key → ProviderFactory.get_provider. Public for consumers that
    need the raw provider (e.g. custom streaming with chunk inspection).

    ``base_url`` (the llm-gateway endpoint) + ``api_key`` override the provider's
    own — used by the gateway path (invoke_llm with a resolved base_url+bearer).
    """
    key = api_key if api_key is not None else get_api_key(provider)
    kwargs: dict = {"api_key": key}
    if base_url:
        kwargs["base_url"] = base_url
    return ProviderFactory.get_provider(provider, **kwargs)


def _build_messages(
    prompt: str | None,
    messages: list[ChatMessage] | None,
    system_prompt: str | None,
) -> list[ChatMessage]:
    """Resolve messages: explicit > built from prompt/system_prompt.

    Explicit dict messages are coerced to ChatMessage: callers passing raw
    ``{'role': ..., 'content': ...}`` dicts otherwise crash the GATEWAY path
    with a cryptic upstream 400 ("messages[0].user.content: Field required") —
    _invoke_via_openai_sdk serializes via getattr(), and getattr on a dict
    returns None (Vorfall: TU-smoke 2026-09-05 — alle Nicht-vllm-Routen 400ten
    auf content=null; die vllm-Route tolerierte es und maskierte den Bug).
    """
    if messages is not None:
        return [
            m if isinstance(m, ChatMessage) else ChatMessage(**m)
            for m in messages
        ]
    msgs: list[ChatMessage] = []
    if system_prompt:
        msgs.append(ChatMessage(role="system", content=system_prompt))
    msgs.append(ChatMessage(role="user", content=prompt or ""))
    return msgs


def _resolve_call_config(
    *,
    config: ResolvedConfig | None,
    package: str | None,
    client: str | None,
    task: str | None,
    model: str | None,
    provider: str | None,
    temperature: float | None,
    max_tokens: int | None,
    max_attempts: int | None,
    env_prefix: str | None,
) -> ResolvedConfig:
    """Build a ResolvedConfig from call_llm/stream_llm args + apply overrides.

    Precedence within a single call:
      1. explicit ``config=`` (caller resolved already)
      2. ``package=``/``task=`` → resolve_model (catalog + box overlay)
      3. explicit ``model=``+``provider=`` → single-model config (backward compat)

    Per-call overrides (temperature, max_tokens, max_attempts) layer on top.
    """
    if config is not None:
        cfg = config
    elif package or client or task:
        cfg = resolve_model(package, client, task, env_prefix=env_prefix)
    elif model and provider:
        # Resolve base_url/bearer from env + clients.yml default so explicit-model
        # calls still route via the gateway when configured. Without this, callers
        # passing model+provider (e.g. FAP audit steps) bypassed the proxy → direct
        # uniinfer → "Event loop is closed". resolve_model() reads env OPENAI_BASE_URL
        # + clients.yml default; we keep its endpoint and override only the primary.
        cfg = resolve_model(env_prefix=env_prefix)
        cfg = replace(cfg, primary=ModelRef(provider=provider, model=model))
    else:
        raise ValueError(
            "call_llm needs one of: config=, package=/client=/task=, or model=+provider="
        )

    # explicit model/provider override the resolved primary (but keep backups/retry)
    if model and provider and cfg.primary.model != model:
        cfg = replace(cfg, primary=ModelRef(provider=provider, model=model))

    overrides: dict = {}
    if temperature is not None:
        overrides["temperature"] = float(temperature)
        overrides["temperatur_fest"] = True
    if max_tokens is not None:
        overrides["max_tokens"] = int(max_tokens)
    if max_attempts is not None:
        # backward compat: legacy per-model retry count
        overrides["retry"] = replace(cfg.retry, attempts=max(1, int(max_attempts)))
    if overrides:
        cfg = replace(cfg, **overrides)
    return cfg


# ════════════════════════════════════════════════════════════════════════
# invoke_llm — one-shot (the escape hatch; no retry, no backup)
# ════════════════════════════════════════════════════════════════════════

_TOP_LEVEL_REQUEST_KWARGS = ("tools", "tool_choice", "parallel_tool_calls", "response_format")


def _to_openai_messages(messages: list[ChatMessage]) -> list[dict]:
    """Convert ChatMessage objects (incl. tool fields) to OpenAI dicts; pass raw dicts verbatim."""
    out: list[dict] = []
    for m in messages:
        if isinstance(m, dict):
            out.append(m)
            continue
        d: dict = {"role": getattr(m, "role", None) or "user", "content": getattr(m, "content", None)}
        if getattr(m, "tool_calls", None):
            d["tool_calls"] = [
                tc if isinstance(tc, dict) else (tc.model_dump() if hasattr(tc, "model_dump") else dict(tc))
                for tc in m.tool_calls
            ]
        if getattr(m, "tool_call_id", None):
            d["tool_call_id"] = m.tool_call_id
        rd = getattr(m, "reasoning_details", None)
        if rd:
            d.setdefault("extra_fields", {})["reasoning_details"] = rd
        out.append(d)
    return out


def _split_openai_kwargs(request_kwargs: dict, *, allow_stream: bool = False) -> tuple[dict, dict]:
    """Separate top-level OpenAI parameters (tools, response_format, ...) from extra_body."""
    top_keys = _TOP_LEVEL_REQUEST_KWARGS + (("stream",) if allow_stream else ())
    top_kwargs = {k: request_kwargs[k] for k in top_keys if k in request_kwargs}
    extra = {k: v for k, v in request_kwargs.items() if k not in top_keys and k != "extra_body"}
    if isinstance(request_kwargs.get("extra_body"), dict):
        extra = _deep_merge(request_kwargs["extra_body"], extra)
    return top_kwargs, extra


_openai_clients_lock = threading.Lock()
_openai_clients: dict[tuple[type, str, str], object] = {}


def _get_openai_client(base_url: str, bearer: str | None):
    """Return a cached sync OpenAI client per ``(OpenAI class, base_url, bearer)``."""
    # Timeout aus dem SDK selbst: es ist der Typ der HTTP-Bibliothek, auf der das SDK läuft. Ein
    # httpx.Timeout lehnt ein SDK auf httpx2 ab („Invalid timeout … got httpx.Timeout“, 2026-12-11) —
    # jeder Aufruf kam dann leer zurück.
    from openai import OpenAI, Timeout

    api_key = bearer or "missing"
    timeout = Timeout(connect=10.0, read=90.0, write=30.0, pool=10.0)
    # max_retries=0: Wiederholen ist Sache der Kette hier — die SDK-eigenen 2 Wiederholungen
    # vervielfachten jeden Versuch (totes Erstmodell: 9 Anfragen, 150 s bis zum Ersatzmodell).
    # Test mocks (MagicMock / lambdas) expect fresh instantiation per patched call.
    if not isinstance(OpenAI, type) or getattr(OpenAI, "__module__", "").startswith("unittest.mock"):
        return OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)
    key = (OpenAI, base_url, api_key)
    with _openai_clients_lock:
        client = _openai_clients.get(key)
        if client is None:
            client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)
            _openai_clients[key] = client
        return client


def _invoke_via_openai_sdk(
    *,
    base_url: str,
    bearer: str | None,
    provider: str,
    model: str,
    bare_model: bool = False,
    messages: list[ChatMessage],
    temperature: float,
    max_tokens: int,
    request_kwargs: dict,
):
    """Gateway call via the STANDARD SYNC openai SDK (no asyncio).

    Why: uniinfer's provider.complete() bridges to its async httpx client via
    asyncio.run(), which closes the event loop after every call; the process-
    global client's connection pool then fills with zombie connections bound to
    dead loops → "Event loop is closed" under high call counts (the PA
    stepAssess storm). The openai SDK's own client manages its lifecycle sanely
    and never crosses an event loop, so this path is immune. Returns a uniinfer
    ChatCompletionResponse so the rest of llminvoke (extract/usage/alarm) is
    unchanged. Model id is ``provider@model`` (the proxy routes by prefix).
    """
    from uniinfer import ChatCompletionResponse
    # Fail-fast on stalls: a read timeout (no bytes for 90s) beats a 300s total
    # hang when the upstream stalls (HTTP 000 — connection up, zero bytes).
    # llminvoke then retries (timeout is transient → _try_model backoff), and a
    # 429 raises openai.RateLimitError → classify_error → rate_limited →
    # retry-after-backoff (already wired). connect/pool stay tight so a dead
    # peer fails in seconds, not minutes.
    client = _get_openai_client(base_url, bearer)
    model_id = model if bare_model else f"{provider}@{model}"
    openai_messages = _with_json_hint(_to_openai_messages(messages), request_kwargs)
    top_kwargs, extra = _split_openai_kwargs(request_kwargs, allow_stream=True)
    resp = client.chat.completions.create(
        model=model_id,
        messages=openai_messages,
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body=extra or None,
        **top_kwargs,
    )
    # Crash loud (golden rule): no choices = gateway/upstream malfunction, not a
    # legitimate empty. Surface it as an explicit error so it alarms + retries
    # visibly — never degrade into a silent empty-content verdict.
    if not resp.choices:
        raise RuntimeError(
            f"gateway {base_url} returned no choices for {model_id}: "
            f"{resp.model_dump() if hasattr(resp, 'model_dump') else resp!r}"
        )
    choice = resp.choices[0]
    msg = choice.message
    u = getattr(resp, "usage", None)
    usage = (
        {
            "prompt_tokens": getattr(u, "prompt_tokens", 0),
            "completion_tokens": getattr(u, "completion_tokens", 0),
            "total_tokens": getattr(u, "total_tokens", 0),
        }
        if u
        else {}
    )
    _tcs = getattr(msg, "tool_calls", None) or None
    if _tcs:
        _tcs = [
            tc if isinstance(tc, dict) else (tc.model_dump() if hasattr(tc, "model_dump") else dict(tc))
            for tc in _tcs
        ]
    return ChatCompletionResponse(
        message=ChatMessage(
            role=(getattr(msg, "role", None) or "assistant"),
            content=getattr(msg, "content", None),
            tool_calls=_tcs,
            tool_call_id=getattr(msg, "tool_call_id", None),
        ),
        provider=provider,
        model=getattr(resp, "model", model_id),
        usage=usage,
        raw_response=resp.model_dump() if hasattr(resp, "model_dump") else {},
        finish_reason=getattr(choice, "finish_reason", None),
        thinking=(
            getattr(msg, "reasoning_content", None)
            or getattr(msg, "thinking", None)
            or getattr(msg, "reasoning", None)
        ),
    )


def _with_json_hint(messages: list[dict], request_kwargs: dict) -> list[dict]:
    """Hängt an Anfragen mit JSON-Vertrag den Kompakt-Hinweis (``default.repetition.json_hint``).

    Die übergebenen Nachrichten bleiben unverändert.
    """
    hint = resolve_repetition_policy().json_hint if request_kwargs.get("response_format") else ""
    if not hint or not messages:
        return messages
    last = messages[-1]
    content = last.get("content")
    if isinstance(content, str):
        content = f"{content}\n\n{hint}"
    elif isinstance(content, list):
        content = [*content, {"type": "text", "text": hint}]
    else:
        return messages
    return [*messages[:-1], {**last, "content": content}]


def invoke_llm(
    *,
    model: str,
    provider: str,
    messages: list[ChatMessage],
    temperature: float = 0.7,
    max_tokens: int = 4096,
    base_url: str | None = None,
    bearer: str | None = None,
    bare_model: bool = False,
    **request_kwargs,
):
    """One-shot invocation: credgoo → provider → request → .complete().

    Returns the raw ChatCompletionResponse (for consumers that need
    usage data, error classification, or custom extraction). No retry, no
    backup — agentos uses this inside its own chain/breaker loop.

    ``base_url`` (the llm-gateway endpoint): when set, the call goes through the
    STANDARD openai SDK (sync) against that gateway with ``bearer``; the model
    id sent is the FULL ``provider@model`` (the proxy routes by the prefix). This
    bypasses uniinfer's async client entirely (no asyncio → no event-loop bug).
    Without ``base_url``, the named provider + bare model use the legacy direct
    path (uniinfer provider.complete()).
    """
    if base_url:
        return _invoke_via_openai_sdk(
            base_url=base_url, bearer=bearer, provider=provider, model=model,
            messages=messages, temperature=temperature, max_tokens=max_tokens,
            request_kwargs=request_kwargs, bare_model=bare_model,
        )
    prov = create_provider(provider)
    request = ChatCompletionRequest(
        messages=messages,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        streaming=False,
        **_direkt(request_kwargs),
    )
    return prov.complete(request)


# ════════════════════════════════════════════════════════════════════════
# call_llm — retry + backoff + backup chain (the recommended entry point)
# ════════════════════════════════════════════════════════════════════════

def with_retry(
    fn,
    *,
    retry=None,
    fail_fast: bool = False,
    alarm_provider: str | None = None,
    alarm_model: str | None = None,
    package: str | None = None,
    client: str | None = None,
):
    """Retry ANY LLM-shaped callable with the canonical retry semantics.

    One seam for robustness (User 2026-11-10: model errors 429/500 can
    always happen — the whole workflow must be robust): consumers that need
    the RAW response (tool-calling agents) get the same retry/backoff/
    Retry-After/alarm treatment that ``call_llm`` gives text callers.

    ``fn() -> response`` — raise on failure; transient errors (rate_limited/
    timeout/network/server_error/…) retry with backoff, permanent errors
    (auth/context/not_found/bad_request) stop immediately. Returns the
    response, or ``None`` if exhausted/permanent (caller decides: backup
    chain, raise, or degrade loudly).
    """
    from .config import _extract_retry_after, classify_error

    r = retry if isinstance(retry, RetryPolicy) else RetryPolicy()
    attempts = 1 if fail_fast else r.attempts
    err: BaseException = RuntimeError("not attempted")
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:
            err = exc
        kind = classify_error(err)
        if kind in PERMANENT_ERRORS:
            break
        if attempt < attempts - 1:
            ra = _extract_retry_after(err) if kind == "rate_limited" else None
            time.sleep(r.delay_for(attempt + 1, ra))
    if alarm_provider or alarm_model:
        emit_alarm(
            ALARM, alarm_provider or "?", alarm_model or "?",
            classify_error(err), str(err), package=package, client=client,
        )
    return None


# Modell-Ausfall merken (Muster: Cooldown je Deployment wie bei LiteLLM): ein Glied, das mit
# Server-Fehler/Timeout/Netzfehler ausfiel, wird übersprungen, solange die Kette ein anderes hat —
# sonst zahlt jeder Aufruf den toten Erstversuch neu. Der Prozess pausiert es sofort, die ganze Box
# ab ``after`` Ausfällen in Folge (jeder Worker-Job ist ein eigener Prozess); ein Erfolg hebt auf.
# Werte: models.yml → default.outage.
_AUSFALL_ARTEN = frozenset({"server_error", "timeout", "network_error"})
_ausgefallen: dict[tuple[str, str], float] = {}


def _ausfall_datei() -> str | None:
    """Box-globaler Merker; unter pytest nur mit eigenem LLMINVOKE_OUTAGE_FILE (wie der Decision-Takt)."""
    explicit = os.environ.get("LLMINVOKE_OUTAGE_FILE")
    if explicit or os.environ.get("PYTEST_CURRENT_TEST"):
        return explicit or None
    return "/tmp/llminvoke-model-outages.json"


def _ausfall_eintraege() -> dict[str, dict]:
    pfad = _ausfall_datei()
    try:
        with open(pfad or "", encoding="utf-8") as fh:
            daten = json.loads(fh.read() or "{}")
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in daten.items() if isinstance(v, dict)} if isinstance(daten, dict) else {}


def model_outages() -> dict[str, dict]:
    """Modelle, die diese Box gerade überspringt: ``{"provider@model": {"until", "since", "strikes", "kind"}}``."""
    jetzt = time.time()
    return {k: v for k, v in _ausfall_eintraege().items() if float(v.get("until", 0.0)) > jetzt}


def _kette(cfg: ResolvedConfig) -> list[ModelRef]:
    """Die Kette ohne pausierte Glieder; sind alle pausiert, die ganze Kette."""
    jetzt = time.monotonic()
    box = model_outages() if len(cfg.chain) > 1 else {}
    frei = [r for r in cfg.chain
            if _ausgefallen.get((r.provider, r.model), 0.0) <= jetzt and f"{r.provider}@{r.model}" not in box]
    return frei or list(cfg.chain)


def _merke_ausfall(ref: ModelRef, art: str, *, sofort: bool = False) -> str:
    """Ausfall vermerken; Rückgabe: Zusatz für den Alarm, wenn die Box das Modell jetzt überspringt.

    sofort: die aktive Probe hat es festgestellt — die Box überspringt es gleich, ohne weitere Ausfälle abzuwarten.
    Ist es schon pausiert, verlängert die Probe die Sperre um die erste Pause (sonst liefe sie zwischen zwei
    Proben ab und Aufrufe zahlten wieder den Timeout) und meldet nichts Neues (Rückgabe leer, kein zweiter Alarm)."""
    if art not in _AUSFALL_ARTEN:
        return ""
    policy = resolve_outage_policy()
    _ausgefallen[(ref.provider, ref.model)] = time.monotonic() + policy.pauses[0]
    name, jetzt = f"{ref.provider}@{ref.model}", time.time()
    verlaengert = False

    def vermerken(box: dict) -> dict:
        nonlocal verlaengert
        alt = box.get(name) if isinstance(box.get(name), dict) else {}
        until = float(alt.get("until", 0.0))
        if until > jetzt:  # schon pausiert: parallele Aufrufe verlängern nicht, die Probe schon
            if sofort:
                verlaengert = True
                box[name] = {**alt, "last": jetzt, "until": max(until, jetzt + policy.pauses[0]), "kind": art}
            return box
        # liegt der letzte Ausfall lange zurück, beginnt die Zählung neu
        if jetzt - max(until, float(alt.get("last", 0.0))) > policy.pauses[-1]:
            alt = {}
        strikes = int(alt.get("strikes", 0)) + 1
        if sofort:
            strikes = max(strikes, policy.after)
        stufe = strikes - policy.after
        pause = policy.pauses[min(stufe, len(policy.pauses) - 1)] if stufe >= 0 else 0.0
        box[name] = {"strikes": strikes, "since": alt.get("since", jetzt), "last": jetzt,
                     "until": jetzt + pause, "kind": art}
        return box

    ergebnis = _box_read_write(vermerken, _ausfall_datei())
    until = float(ergebnis[1][name]["until"]) if ergebnis else 0.0
    if until <= jetzt or verlaengert:
        return ""
    return f" — vorübergehend ausgefallen, wird bis {time.strftime('%H:%M', time.localtime(until))} übersprungen"


def _merke_erfolg(ref: ModelRef) -> None:
    """Ein Erfolg hebt die Markierung auf (geschrieben wird nur, wenn es eine gibt)."""
    _ausgefallen.pop((ref.provider, ref.model), None)
    name = f"{ref.provider}@{ref.model}"
    if name in _ausfall_eintraege():
        _box_read_write(lambda box: {k: v for k, v in box.items() if k != name}, _ausfall_datei())


def _try_model(
    ref: ModelRef,
    cfg: ResolvedConfig,
    msgs: list[ChatMessage],
    fail_fast: bool,
    request_kwargs: dict,
    *,
    package: str | None,
    client: str | None,
    ersatz_folgt: bool = False,
    arten: list[str] | None = None,
) -> tuple[str | None, object | None]:
    """Try one model with retry/backoff.

    ersatz_folgt: es gibt ein weiteres Glied — ein Ausfall (Server-Fehler/Timeout/Netz) wechselt
    dann sofort dorthin, statt dasselbe tote Modell zu wiederholen.
    arten: nimmt die Fehlerart eines gescheiterten Glieds auf.
 Returns (text, response) on success,
    (None, None) on failure.

    - fail_fast: one shot, no retry.
    - transient errors (429/timeout/network): retry with backoff (honors Retry-After).
    - permanent errors (auth/context-exceeded): stop retrying this model immediately.
    - empty response: treated as a failure (Q8) — retried, then walks to backup.
    """
    attempts = 1 if fail_fast else cfg.retry.attempts
    merged_kwargs = _glied_kwargs(ref, cfg, _deep_merge(cfg.request_kwargs, request_kwargs))
    err: BaseException = RuntimeError("not attempted")
    temperature, merged_kwargs = _glied_sampling(ref, cfg, merged_kwargs)
    for attempt in range(attempts):
        try:
            response = invoke_llm(
                model=ref.model,
                provider=ref.provider,
                messages=msgs,
                temperature=temperature,
                max_tokens=cfg.max_tokens,
                base_url=cfg.base_url,
                bearer=cfg.bearer,
                bare_model=cfg.bare_model,
                **merged_kwargs,
            )
            text = extract_response_text(response)
            if text:
                _merke_erfolg(ref)
                return text, response
            err = RuntimeError(
                f"empty_response: {ref.provider}@{ref.model} lieferte 0 Tokens"
                " (200-Stream ohne Chunks — Präemption/Rate-Limit-Shadow-Verdacht)"
            )  # empty = failure (Q8); Klassifizierung: config.empty_response (transient)
        except Exception as exc:
            err = exc

        kind = classify_error(err)
        if kind in PERMANENT_ERRORS:
            break  # don't retry permanent errors on this model
        if kind == REPETITION_LOOP:
            waermer = resolve_repetition_policy().retry_temperature
            if temperature >= waermer and ersatz_folgt:
                break  # auch mit höherer Temperatur eine Schleife → Ersatzmodell
            temperature = max(temperature, waermer)
            continue
        if ersatz_folgt and kind in _AUSFALL_ARTEN:
            break  # Ersatzmodell steht bereit — nicht auf das ausgefallene warten
        # transient → backoff before next attempt (skip on last)
        if attempt < attempts - 1:
            ra = _extract_retry_after(err) if kind == "rate_limited" else None
            time.sleep(cfg.retry.delay_for(attempt + 1, ra))

    vermerk = _merke_ausfall(ref, classify_error(err))
    if arten is not None:
        arten.append(classify_error(err))
    emit_alarm(
        alarm_stufe(ersatz_folgt), ref.provider, ref.model,
        classify_error(err), str(err) + vermerk,
        package=package, client=client,
    )
    return None, None


class LLMChainExhausted(RuntimeError):
    """The entire model chain failed (all models returned empty/errored).

    Raised by ``call_llm(raise_on_empty=True)`` so a CLI can turn a silent ``""``
    into a loud Failure (fo-t7, ADR 0007 Failure plane) — distinct from the
    Defect plane: this lowers ``job.success`` + emits a ROBOTNI error.

    ``dauerhaft``: jedes Glied scheiterte an Anfrage oder Zugang (``PERMANENT_ERRORS``) — Warten hilft nicht.
    """

    def __init__(self, meldung: str = "", *, arten: Iterable[str] = ()) -> None:
        super().__init__(meldung)
        self.arten = tuple(arten)  # Fehlerart je gescheitertem Glied (classify_error)
        self.dauerhaft = bool(self.arten) and all(a in PERMANENT_ERRORS for a in self.arten)


class DecisionWaitTooLong(RuntimeError):
    """Der Decision-Takt verlangt mehr Wartezeit, als dieser Aufruf Budget hat.

    Nicht weiter warten, sondern scheitern. Die Meldung trägt ``rate_limited``,
    damit Klassifikation und Alarm sie richtig einordnen; ``wait`` sind die
    Sekunden, die der Takt verlangt hätte.
    """

    def __init__(self, wait: float, budget: float) -> None:
        super().__init__(
            f"rate_limited: Decision-Takt verlangt {wait:.1f} s — mehr als das Warte-Budget "
            f"von {budget:.1f} s dieses Aufrufs"
        )
        self.wait = wait


def call_llm(
    prompt: str | None = None,
    *,
    config: ResolvedConfig | None = None,
    package: str | None = None,
    client: str | None = None,
    task: str | None = None,
    model: str | None = None,
    provider: str | None = None,
    messages: list[ChatMessage] | None = None,
    system_prompt: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    max_attempts: int | None = None,
    fail_fast: bool = False,
    raise_on_empty: bool = False,
    env_prefix: str | None = None,
    **request_kwargs,
) -> str:
    """Full invocation: retry + backoff + backup chain + extract → text.

    Config resolution (ADR 0004): pass ``config=`` (pre-resolved),
    ``package=``/``client=``/``task=`` (resolve from catalog + clients.yml),
    or ``model=``+``provider=`` (explicit single-model, backward compat).

    Args:
        prompt: user prompt (used if messages is None).
        messages: explicit message list (overrides prompt — for multipart/image).
        system_prompt: prepends a system message (ignored if messages given).
        temperature / max_tokens: per-call overrides on the resolved config.
        max_attempts: backward-compat override for retry attempts.
        fail_fast: opt-in — skip retry, escalate to backup on any error.
        env_prefix: e.g. ``"PDF2MD_VLM"`` — ``<PREFIX>_MODEL``/``_PROVIDER``
            override the primary (Q12); backups still flow from config.
        **request_kwargs: passthrough to ChatCompletionRequest.

    Returns the extracted text, or ``""`` if the entire chain fails.
    """
    cfg = _resolve_call_config(
        config=config, package=package, client=client, task=task,
        model=model, provider=provider,
        temperature=temperature, max_tokens=max_tokens,
        max_attempts=max_attempts, env_prefix=env_prefix,
    )
    msgs = _build_messages(prompt, messages, system_prompt)
    pkg = package or _package_from_env()
    cli = client or os.environ.get("KONTEXT_CLIENT", "").strip() or None

    kette, arten = _kette(cfg), []
    for ref in kette:
        text, _response = _try_model(ref, cfg, msgs, fail_fast, request_kwargs, package=pkg, client=cli,
                                ersatz_folgt=ref is not kette[-1], arten=arten)
        if text is not None:
            return text
    if raise_on_empty:
        raise LLMChainExhausted(
            f"LLM chain exhausted ({len(cfg.chain)} model(s)) — all returned empty/failed", arten=arten
        )
    return ""  # entire chain exhausted


def _stamp_usage_details_flat(usage: dict) -> dict:
    """Provider-Usage-Details FLACH aufstempeln: ``cached_tokens`` (in) +
    ``reasoning_tokens`` — DER eine Normalisierer an der Invocation-Seam.

    OpenAI-/vLLM-kompatible Endpunkte (Aqueduct, DGX) melden die Details nur
    VERSCHACHTELT: ``prompt_tokens_details.cached_tokens`` (wie viel vom
    Prompt kam aus dem Prefix-Cache) und ``completion_tokens_details.
    reasoning_tokens`` (Denk-Tokens). Konsumenten wollen in/out/cached-in
    FLACH lesen (agentos TokenTracker → llm-Block in der Kriterien-History)
    — bisher warf jede Schicht sie still weg. Bereits flache Keys gewinnen,
    die rohen Felder bleiben unangetastet, das Dict wird kopiert (nie mutiert).
    """
    ptd = usage.get("prompt_tokens_details")
    ctd = usage.get("completion_tokens_details")
    flat: dict = {}
    if not usage.get("cached_tokens") and isinstance(ptd, dict) and ptd.get("cached_tokens"):
        flat["cached_tokens"] = int(ptd["cached_tokens"])
    if not usage.get("reasoning_tokens") and isinstance(ctd, dict) and ctd.get("reasoning_tokens"):
        flat["reasoning_tokens"] = int(ctd["reasoning_tokens"])
    return {**usage, **flat} if flat else usage


def _extract_usage(response: object) -> dict | None:
    """Best-effort usage extraction from a raw response."""
    if response is None:
        return None
    usage = getattr(response, "usage", None)
    if isinstance(usage, dict):
        return _stamp_usage_details_flat(usage)
    return None


def _extract_served_meta(ref: ModelRef, response: object) -> dict:
    """Which model actually answered: gateway echo > requested ref.

    The gateway echoes the concrete model in the response body (auto@free
    resolves proxy-side; fallback chains can serve a backup) — so the echo
    wins. The requested ref is the fallback for providers that don't echo.
    ``provider`` is parsed from the echoed ``provider@model`` when possible
    (an auto@free echo serves from a concrete provider, not "auto").
    """
    served = getattr(response, "model", None)
    served = served if isinstance(served, str) and served else str(ref)
    provider = served.split("@", 1)[0] if "@" in served else ref.provider
    return {
        "requested": str(ref),
        "model": served,
        "provider": provider,
    }


# ── Decision-Takt: ein Slot je Intervall + progressiver 429-Cooldown ─────
# Vorfall klark0-systemone-retry-storm (2026-11-21): Batch-Parallelität
# (Decisions sind ~0.2s schnell) lief >4 req/s gegen ein Bucket mit 240/min.
# Drei Bremsen, drei Aufgaben (Werte: models.yml → default.decision):
#   Takt      — Mindestabstand zweier Decisions, pro Prozess UND box-global
#               (pdf2md-Jobs sind je eigene Prozesse → flock-Datei).
#   Backoff   — wartet nur den EINEN Aufruf, der die 429 bekam (RetryPolicy).
#   Cooldown  — gemeinsame Pause aller Caller der Box nach einer 429; je
#               weitere 429 in Folge länger, nach Ruhe wieder vorn.
# Issue llminvoke-test-decision-pace-flaky (2026-11-30): Prozess- und Box-Slot
# wurden getrennt vergeben — Threads überholten einander zwischen den Ebenen
# und landeten auf demselben Weckzeitpunkt. Jetzt EIN Zug unter dem Prozess-Lock.
_decision_pace_lock = threading.Lock()
_decision_pace_state: dict = {"last": 0.0, "cooldown_until": 0.0, "strikes": 0}


def _decision_policy() -> DecisionPolicy:
    """Takt-Werte je Aufruf frisch — das Box-Overlay bleibt ohne Redeploy editierbar."""
    return resolve_decision_policy()


def _pace_file_path() -> str | None:
    """Box-globaler Takt-Speicher — Subprozesse (pdf2md-Job je Prozess)
    teilen EINEN Takt je Maschine (Vorfall: 251/min trotz Prozess-Takt).

    Unter pytest gibt es ohne eigenes LLMINVOKE_DECISION_PACE_FILE KEINE Box-Datei
    (None): kein Test darf den echten Takt der Maschine schreiben. Vorfall
    30.11.2026: Ein simulierter Zeitwert (Jahr 2027) landete in /tmp — jede
    Decide der Box wäre 45 Tage lang gewartet.
    """
    explicit = os.environ.get("LLMINVOKE_DECISION_PACE_FILE")
    if explicit:
        return explicit
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    return "/tmp/llminvoke-decision-pace.json"


def _box_read_write(update, path: str | None) -> tuple[dict, dict] | None:
    """Box-Datei unter flock lesen, ``update(alt)`` anwenden, zurückschreiben.

    Liefert (alt, neu); ist die Datei nicht nutzbar: None — fail-open, der
    Prozess-Takt greift weiter (ein Takt-Fehler darf Decisions nicht töten).
    """
    try:
        import fcntl
        import json as _json

        if path is None:
            return None
        with open(path, "a+", encoding="utf-8") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                fh.seek(0)
                raw = fh.read().strip()
                old = _json.loads(raw) if raw else {}
                if not isinstance(old, dict):
                    raise ValueError(f"kein JSON-Objekt: {raw[:60]}")
                new = update(dict(old))
                fh.seek(0)
                fh.truncate()
                fh.write(_json.dumps(new))
                fh.flush()
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)
        return old, new
    except (OSError, ValueError):
        return None


def _slot_wait(now: float, state: dict, policy: DecisionPolicy) -> float:
    """Wartezeit bis zum nächsten freien Slot: nach Cooldown-Ende UND hinter dem letzten Slot."""
    return max(0.0, float(state.get("cooldown_until", 0.0)) - now,
               float(state.get("last", 0.0)) + policy.min_interval - now)


def _cooldown(now: float, state: dict, policy: DecisionPolicy) -> tuple[int, float]:
    """(Stufe, Dauer) für die nächste 429 — war die Box nach dem letzten Cooldown
    ``cooldown_reset_after`` lang ohne 429, beginnt die Leiter wieder vorn."""
    strikes = int(state.get("strikes", 0))
    if now >= float(state.get("cooldown_until", 0.0)) + policy.cooldown_reset_after:
        strikes = 0
    return strikes, policy.cooldowns[min(strikes, len(policy.cooldowns) - 1)]


def _too_long(wait: float, deadline: float | None, policy: DecisionPolicy) -> None:
    """Warten, das das Warte-Budget des Aufrufs (``deadline``, monotonic) überschreitet, verweigern."""
    if deadline is not None and wait > 0 and time.monotonic() + wait > deadline + 1e-9:
        raise DecisionWaitTooLong(wait, policy.max_wait)


def _paced(channel: str = "systemone", deadline: float | None = None) -> None:
    """Blockiere, bis der Decision-Takt es erlaubt — EIN Slot, prozess- und box-global.

    Prozess- und Box-Slot werden unter demselben Prozess-Lock vergeben: zwischen
    den Ebenen kann niemand überholen (vorher: zwei Threads, ein Weckzeitpunkt).
    Der Slot liegt hinter Cooldown-Ende und letztem Slot — auch während eines
    Cooldowns bleiben die Abstände gewahrt, am Ende entlädt sich kein Rudel.

    ``deadline``: Warten, das es überschreitet, wird verweigert (DecisionWaitTooLong)
    und belegt keinen Slot — das Warte-Budget des Aufrufs.
    """
    policy = _decision_policy()
    jitter = random.uniform(0, policy.jitter)
    with _decision_pace_lock:
        wait = _slot_wait(time.monotonic(), _decision_pace_state, policy)
        _too_long(wait, deadline, policy)

        def reserve(box: dict) -> dict:
            nonlocal wait
            wait = max(wait, _slot_wait(time.time(), box, policy))
            _too_long(wait, deadline, policy)  # hebt vor dem Schreiben an: kein Slot für einen abgelehnten Aufruf
            return {"last": time.time() + wait + jitter, "cooldown_until": box.get("cooldown_until", 0.0),
                    "strikes": int(box.get("strikes", 0))}

        _box_read_write(reserve, _pace_file_path())
        _decision_pace_state["last"] = time.monotonic() + wait + jitter
    wait += jitter   # der Jitter steckt in beiden Reservierungen — Abstände bleiben ≥ Intervall
    if wait > 0:
        time.sleep(wait)


def _pace_note_rate_limit(retry_after: float | None = None) -> float:
    """Nach einer 429: gemeinsamen Cooldown setzen — Prozess UND Box. Liefert die Dauer in s.

    Progressiv: die k-te 429 in Folge wartet ``policy.cooldowns[k-1]`` (letzter
    Wert = Deckel). Verlangt der Server per Retry-After mehr, gilt das — bis
    zum Deckel. Der Backoff des einzelnen Aufrufs (RetryPolicy) wird nicht
    addiert: sein nächster Versuch wartet nur den dann noch restlichen Cooldown.
    """
    policy = _decision_policy()

    def at_least(wait: float) -> float:  # Retry-After: Wunsch des Servers, gedeckelt
        if retry_after is None:
            return wait
        return max(wait, min(retry_after, policy.cooldowns[-1]))

    with _decision_pace_lock:
        strikes, wait = _cooldown(time.monotonic(), _decision_pace_state, policy)
        wait = at_least(wait)

        def note(box: dict) -> dict:
            nonlocal strikes, wait
            bstrikes, bwait = _cooldown(time.time(), box, policy)
            strikes, wait = max(strikes, bstrikes), max(wait, at_least(bwait))
            return {"last": box.get("last", 0.0), "cooldown_until": time.time() + wait, "strikes": strikes + 1}

        _box_read_write(note, _pace_file_path())
        _decision_pace_state.update(cooldown_until=time.monotonic() + wait, strikes=strikes + 1)
    return wait


def _systemone_post(
    url: str, bearer: str | None, payload: dict, timeout: float = 45.0, deadline: float | None = None
) -> dict:
    """POST an den System-One-Endpoint (Transport, testbar zu mocken).

    Prozesweiter Decision-Takt (Vorfall klark0-systemone-retry-storm 2026-11-21:
    Batch-Parallelität — viele Threads × kurze Decisions — sprengte das
    gemeinsame Gateway-Bucket und erdrückte hab-Chat proxy-weit): min-Intervall
    zwischen Decisions pro Prozess + globaler Cooldown nach 429, damit auch
    parallele Caller gemeinsam bremsen statt sich gegenseitig das Bucket
    wegzuziehen."""
    import json as _json
    import urllib.error
    import urllib.request

    _paced("systemone", deadline=deadline)
    req = urllib.request.Request(
        url,
        data=_json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {bearer}"} if bearer else {})},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return _json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", "replace")[:200]
        except Exception:
            pass
        err = RuntimeError(f"HTTP {e.code}: {body}")
        retry_after = _retry_after_from_headers(getattr(e, "headers", None))
        if retry_after is not None:
            err.retry_after = retry_after  # type: ignore[attr-defined]
        raise err from e


def decide(
    state: str,
    questions: dict,
    *,
    model: str | None = None,
    package: str | None = None,
    client: str | None = None,
    task: str | None = None,
    max_attempts: int | None = None,
    timeout: float = 45.0,
) -> dict:
    """System-One decision call (LiquidAI-d1-Familie u.a.): state + getypte
    questions → ``{answers}`` mit Wahrscheinlichkeiten je Label — keine Token-
    Generierung (gemessen ~0.2 s/Decision, Vorfall-Klasse: Grauzonen-
    Adjudikation, gibberish-digit-mush 2026-11-20).

    Routing über den Gateway (``{base_url}/systemone`` — uniioai-proxy →
    nativer Endpoint, z.B. hab → d1-2B auf dgx) mit derselben Auflösung wie
    call_llm (package/task-Defaults, Gateway-Default-base_url, credgoo-
    bearer). ``model`` (ModelRef-Form ``"hab@LiquidAI/d1-2B"``) ersetzt nur das
    Erstmodell. Die Kette ist die der Aufgabe, aber nur mit Gliedern, die der
    Katalog als ``surface: systemone`` führt — Chat-Backups können keine
    Entscheidungen. Fällt ein Glied aus (5xx/Timeout/Netz) oder scheitert es
    permanent, folgt sofort das nächste; ausgefallene Glieder überspringt die
    Box wie bei call_llm. 429 wartet nach der RetryPolicy inkl. Retry-After.

    Raises LLMChainExhausted bei Erschöpfung (fo-t7-Konvention).
    Returns das ``answers``-Dict, z.B. ``{"garbling": {"type": "choice",
    "choice": "no", "probabilities": {...}}}``.
    """
    from .config import _extract_retry_after, classify_error

    cfg = resolve_model(package=package, client=client, task=task)
    if not cfg.base_url:
        raise RuntimeError("decide(): keine base_url konfiguriert (Gateway-Default fehlt) — KONTEXT_MODELS_YML prüfen")
    kette = _entscheidungs_kette(cfg, model)
    url = cfg.base_url.rstrip("/") + "/systemone"
    attempts = max_attempts or cfg.retry.attempts
    deadline = time.monotonic() + _decision_policy().max_wait  # Warte-Budget: Takt, Cooldown und Backoff zusammen
    fehler: list[str] = []
    for i, ref in enumerate(kette):
        ersatz_folgt = i < len(kette) - 1
        payload = {"model": str(ref), "state": state, "questions": questions}
        err: BaseException = RuntimeError("not attempted")
        for attempt in range(attempts):
            try:
                d = _systemone_post(url, cfg.bearer, payload, timeout=timeout, deadline=deadline)
                answers = d.get("answers")
                if not isinstance(answers, dict) or not answers:
                    raise RuntimeError(f"empty_response: systemone lieferte keine answers ({str(d)[:120]})")
                _merke_erfolg(ref)
                return answers
            except DecisionWaitTooLong as exc:
                err = exc
                break  # Warte-Budget erschöpft — nicht weiter blockieren
            except Exception as exc:
                err = exc
            kind = classify_error(err)
            if kind in PERMANENT_ERRORS or (ersatz_folgt and kind in _AUSFALL_ARTEN):
                break  # permanent, oder ein Ersatz steht bereit — nicht auf das ausgefallene warten
            ra = _extract_retry_after(err) if kind == "rate_limited" else None
            if kind == "rate_limited":
                # Decision-Takt: gemeinsamer, progressiver Cooldown für alle Threads und Prozesse der Box
                _pace_note_rate_limit(retry_after=ra)
            if attempt < attempts - 1:
                delay = cfg.retry.delay_for(attempt + 1, ra)
                if time.monotonic() + delay > deadline + 1e-9:
                    err = DecisionWaitTooLong(delay, _decision_policy().max_wait)
                    break
                time.sleep(delay)
        vermerk = _merke_ausfall(ref, classify_error(err))
        emit_alarm(alarm_stufe(ersatz_folgt and not isinstance(err, DecisionWaitTooLong)),
                   ref.provider, ref.model, classify_error(err), str(err) + vermerk,
                   package=package, client=client)
        fehler.append(f"{ref}: {str(err)[:160]}")
        if isinstance(err, DecisionWaitTooLong):
            break  # das Budget gilt für den ganzen Aufruf
    raise LLMChainExhausted(f"decide({' → '.join(str(r) for r in kette)}): {' | '.join(fehler)}")


def _entscheidungs_kette(cfg: ResolvedConfig, model: str | None) -> list[ModelRef]:
    """Erstmodell (ausdrücklich oder aus der Aufgabe) plus die Backups, die Entscheidungen können
    (Katalog ``surface: systemone``); ausgefallene Glieder überspringt ``_kette``."""
    erst = ModelRef.parse(model) if model else cfg.primary
    backups = [b for b in cfg.backups
               if b != erst and get_model_info(str(b)).get("surface") == "systemone"]
    return _kette(replace(cfg, primary=erst, backups=backups))


def call_llm_with_meta(
    prompt: str | None = None,
    *,
    config: ResolvedConfig | None = None,
    package: str | None = None,
    client: str | None = None,
    task: str | None = None,
    model: str | None = None,
    provider: str | None = None,
    messages: list[ChatMessage] | None = None,
    system_prompt: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    max_attempts: int | None = None,
    fail_fast: bool = False,
    env_prefix: str | None = None,
    **request_kwargs,
) -> tuple[str, dict | None]:
    """Same as call_llm but also returns WHICH model served the call.

    Returns ``(text, meta)`` with ``meta = {"requested", "model", "provider",
    "usage"}``: ``requested`` is the chain member the call landed on (a backup
    that served shows up here, not the configured primary), ``model`` is that
    call's echoed id — the gateway echoes the concrete model in the response
    body (auto@free resolves proxy-side), falling back to ``requested`` when
    the provider doesn't echo. ``meta`` is ``None`` when the entire chain
    fails.
    """
    cfg = _resolve_call_config(
        config=config, package=package, client=client, task=task,
        model=model, provider=provider,
        temperature=temperature, max_tokens=max_tokens,
        max_attempts=max_attempts, env_prefix=env_prefix,
    )
    msgs = _build_messages(prompt, messages, system_prompt)
    pkg = package or _package_from_env()
    cli = client or os.environ.get("KONTEXT_CLIENT", "").strip() or None

    kette = _kette(cfg)
    for ref in kette:
        text, response = _try_model(ref, cfg, msgs, fail_fast, request_kwargs, package=pkg, client=cli,
                                ersatz_folgt=ref is not kette[-1])
        if text is not None:
            meta = _extract_served_meta(ref, response)
            meta["usage"] = _extract_usage(response)
            return text, meta
    return "", None


def call_llm_with_usage(
    prompt: str | None = None,
    *,
    config: ResolvedConfig | None = None,
    package: str | None = None,
    client: str | None = None,
    task: str | None = None,
    model: str | None = None,
    provider: str | None = None,
    messages: list[ChatMessage] | None = None,
    system_prompt: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    max_attempts: int | None = None,
    fail_fast: bool = False,
    env_prefix: str | None = None,
    **request_kwargs,
) -> tuple[str, dict | None]:
    """Same as call_llm but also returns a usage dict (prompt/completion/total tokens).

    Usage is extracted from the raw response on success; ``None`` if unavailable.
    Same retry/backoff/backup chain as ``call_llm``.
    """
    cfg = _resolve_call_config(
        config=config, package=package, client=client, task=task,
        model=model, provider=provider,
        temperature=temperature, max_tokens=max_tokens,
        max_attempts=max_attempts, env_prefix=env_prefix,
    )
    msgs = _build_messages(prompt, messages, system_prompt)
    pkg = package or _package_from_env()
    cli = client or os.environ.get("KONTEXT_CLIENT", "").strip() or None

    kette = _kette(cfg)
    for ref in kette:
        text, response = _try_model(ref, cfg, msgs, fail_fast, request_kwargs, package=pkg, client=cli,
                                ersatz_folgt=ref is not kette[-1])
        if text is not None:
            usage = _extract_usage(response)
            return text, {**usage, "modell": str(ref)} if usage else usage
    return "", None


# ════════════════════════════════════════════════════════════════════════
# stream_llm — streaming with before-first-token retry (Q20)
# ════════════════════════════════════════════════════════════════════════

class StreamPiece(str):
    """Markiertes Stream-Stück: ``kind`` ∈ {"reasoning", "content"}.

    str-Subclass, damit der Iterator[str]-Contract von ``stream_llm`` bestehen
    bleibt — join()/isinstance(str) funktionieren unverändert. Consumer mit
    ``include_reasoning=True`` verzweigen auf ``.kind`` (Denkphase als Progress
    zeigen, Antwort separat akkumulieren), ohne die Tupel-API von
    ``iter_llm_events`` zu brauchen.
    """

    kind: str

    def __new__(cls, text: str, kind: str) -> "StreamPiece":
        obj = super().__new__(cls, text)
        obj.kind = kind
        return obj


def _chunk_reasoning(chunk) -> str | None:
    """First non-empty reasoning string across provider field variants."""
    msg = getattr(chunk, "message", None)
    for val in (
        getattr(msg, "reasoning_content", None),
        getattr(chunk, "thinking", None),
        getattr(msg, "reasoning", None),
    ):
        if isinstance(val, str) and val:
            return val
    return None


def _chunk_has_payload(chunk) -> bool:
    """Erster substanzieller Token? — Werkzeugaufruf-Fragmente und derselbe Drei-Stellen-Vertrag wie
    :func:`_chunk_events`: reasoning an ``chunk.message.reasoning_content``,
    ``chunk.thinking`` oder ``chunk.message.reasoning``; Content an ``chunk.message.content``.
    """
    msg = getattr(chunk, "message", None)
    if isinstance(getattr(msg, "content", None), str) and msg.content:
        return True
    # Werkzeugaufruf ohne Text ist eine Antwort (E2E 2026-12-08: der Strom wurde sonst bis zum Ende
    # nach Text durchsucht, als „empty_response“ verworfen und die Aufrufe gingen verloren).
    if getattr(msg, "tool_calls_delta", None):
        return True
    return _chunk_reasoning(chunk) is not None


def _stream_via_openai_sdk(
    *,
    base_url: str,
    bearer: str | None,
    provider: str,
    model: str,
    bare_model: bool = False,
    messages: list[ChatMessage],
    temperature: float,
    max_tokens: int,
    request_kwargs: dict,
):
    """Gateway STREAM via the sync openai SDK — yields duck-typed chunks.

    Streaming twin of :func:`_invoke_via_openai_sdk` (same event-loop
    immunity, same timeouts). The gateway routes by the ``provider@model``
    prefix, so instance aliases (hab, …) that uniinfer's ProviderFactory
    doesn't know become streamable: ``create_provider('hab')`` raises
    "not registered" even WITH a base_url override (the factory resolves
    by provider NAME before any kwarg reaches a constructor) — Vorfall
    2026-11-04 (dgx-hab-episoden): der Primary-Kettenplatz verbrannte pro
    Step an diesem ValueError plus 20–30 s an toten Backups (ttfb 32–44 s).
    """
    from types import SimpleNamespace

    client = _get_openai_client(base_url, bearer)
    model_id = model if bare_model else f"{provider}@{model}"
    openai_messages = _with_json_hint(_to_openai_messages(messages), request_kwargs)
    top_kwargs, extra = _split_openai_kwargs(request_kwargs, allow_stream=False)
    raw_stream = client.chat.completions.create(
        model=model_id,
        messages=openai_messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
        stream_options={"include_usage": True},
        extra_body=extra or None,
        **top_kwargs,
    )

    def _adapt(raw_iter):
        try:
            for raw in raw_iter:
                delta = raw.choices[0].delta if raw.choices else None
                content = getattr(delta, "content", None) if delta is not None else None
                reasoning = getattr(delta, "reasoning_content", None) if delta is not None else None
                if not reasoning and delta is not None:
                    reasoning = getattr(delta, "thinking", None)
                if not reasoning and delta is not None:
                    # vLLM hat ``reasoning_content`` in ``reasoning`` umbenannt (Doku
                    # „Reasoning Outputs“: wer noch den alten Namen liest, liest still nichts).
                    reasoning = getattr(delta, "reasoning", None)
                # Tool-Call-DELTAS durchreichen (2026-11-10): OpenAI-Streaming
                # liefert tool_calls in Fragmenten ({index, id?, function:{name?,
                # arguments-part}}) — roh yielden, die Akkumulation gehört EINER
                # Stelle (assemble_tool_call_deltas), aufgerufen von iter_llm_events.
                tcd = getattr(delta, "tool_calls", None) if delta is not None else None
                finish = getattr(raw.choices[0], "finish_reason", None) if raw.choices else None
                usage = getattr(raw, "usage", None)
                usage = None if usage is None else (
                    usage if isinstance(usage, dict)
                    else usage.model_dump() if hasattr(usage, "model_dump") else dict(usage)
                )
                yield SimpleNamespace(
                    message=SimpleNamespace(
                        content=content, reasoning_content=reasoning,
                        tool_calls_delta=tcd,
                    ),
                    thinking=None,
                    usage=usage,
                    finish_reason=finish,
                )
        finally:  # abgebrochen oder überholt: Verbindung freigeben, sonst rechnet das Modell weiter
            if callable(zu := getattr(raw_iter, "close", None)):
                zu()

    return _adapt(raw_stream)


def _overtake(oeffnen, ref: ModelRef):
    """``oeffnen()`` mit Überholen: Bleibt es ``after`` Sekunden still, läuft dieselbe Anfrage parallel noch einmal; das erste
    Ergebnis zählt, die übrigen Ströme werden geschlossen. Ein Fehler beendet die Anfrage erst, wenn keine andere mehr läuft.

    Anlass 2026-12-17: TU ließ jede fünfte Anfrage 2–18 s ohne Antwort stehen, eine zweite kam sofort durch („hedged requests“,
    Dean/Barroso, The Tail at Scale). Fehler und Wiederholungen behandelt weiter der Aufrufer."""
    policy = resolve_overtake_policy()
    if ref.provider not in policy.providers or policy.max_open < 2:
        return oeffnen()
    fertig: queue.SimpleQueue = queue.SimpleQueue()
    schloss, vergeben = threading.Lock(), False

    def lauf(nr: int) -> None:
        nonlocal vergeben
        try:
            ergebnis, fehler = oeffnen(), None
        except Exception as exc:  # noqa: BLE001 — geht an den Aufrufer
            ergebnis, fehler = None, exc
        with schloss:
            zu_spaet = vergeben
            vergeben = vergeben or fehler is None
        if not zu_spaet:
            fertig.put((nr, ergebnis, fehler))
        elif ergebnis and callable(zu := getattr(ergebnis[0], "close", None)):
            zu()

    gestartet = offen = 0
    while True:
        if gestartet < policy.max_open:
            gestartet += 1
            offen += 1
            threading.Thread(target=lauf, args=(gestartet,), daemon=True).start()
        try:
            nr, ergebnis, fehler = fertig.get(timeout=policy.after if gestartet < policy.max_open else None)
        except queue.Empty:
            print(f"[llm] {ref.provider}@{ref.model}: {policy.after * gestartet:g} s still, Anfrage {gestartet + 1} überholt", file=sys.stderr, flush=True)
            continue
        if fehler is None:
            return ergebnis
        offen -= 1
        if not offen:
            raise fehler
        gestartet = policy.max_open  # eine scheiterte, die übrigen laufen noch: keine weitere starten


def _glied_kwargs(ref: ModelRef, cfg: ResolvedConfig, request_kwargs: dict) -> dict:
    """Die request_kwargs für EIN Kettenglied: die Denk-Absicht der Aufgabe
    (``cfg.thinking``) in den Schalter dieses Modells übersetzt, unter die
    ausdrücklichen Argumente des Aufrufs gelegt."""
    if not cfg.thinking:
        return request_kwargs
    return _deep_merge(thinking_kwargs(cfg.thinking, thinking_knobs_for(ref)), request_kwargs)


def _glied_sampling(ref: ModelRef, cfg: ResolvedConfig, request_kwargs: dict) -> tuple[float, dict]:
    """Temperatur und Sampling für EIN Kettenglied (``request_kwargs`` schon mit dem Denk-Schalter dieses Glieds):
    das Profil seiner Modellkarte für den Denk-Modus — die Empfehlung des Herstellers, wie vLLM sie aus
    ``generation_config.json`` nähme, aber je Modus. Ein Ersatzmodell bekommt sein eigenes. Vorrang haben, was der
    Aufruf ausdrücklich setzt (Temperatur, Sampling-Felder in den request_kwargs); ohne Profil gilt die Temperatur
    der Aufgabe."""
    profil = sampling_profil(ref, denk_modus(ref, cfg.thinking, request_kwargs), cfg.stil)
    if not profil:
        return cfg.temperature, request_kwargs
    temperatur = float(profil.pop("temperature", cfg.temperature))
    if cfg.temperatur_fest:
        temperatur = cfg.temperature
    return temperatur, (_deep_merge({"extra_body": profil}, request_kwargs) if profil else request_kwargs)


def _direkt(request_kwargs: dict) -> dict:
    """request_kwargs für den direkten uniinfer-Weg: was der Gateway-Weg als ``extra_body`` in den Body legt, reicht
    uniinfer als ``extra`` durch."""
    kw = dict(request_kwargs)
    if isinstance(eb := kw.pop("extra_body", None), dict) and eb:
        kw["extra"] = {**eb, **(kw.get("extra") or {})}
    return kw


def _start_stream(
    ref: ModelRef,
    cfg: ResolvedConfig,
    msgs: list[ChatMessage],
    request_kwargs: dict,
):
    """Open a stream + capture the first non-empty chunk, retrying transient errors.

    Returns ``(stream_iterator, first_chunk)`` — the first chunk with content,
    reasoning_content ODER thinking (siehe :func:`_chunk_has_payload`).
    Raises on exhaustion.
    This is the "before first token" phase — cheap to retry/backup (Q20).
    """
    attempts = cfg.retry.attempts
    err: BaseException = RuntimeError("not attempted")
    request_kwargs = _glied_kwargs(ref, cfg, request_kwargs)
    temperatur, request_kwargs = _glied_sampling(ref, cfg, request_kwargs)

    def oeffnen():
        """Eine Anfrage: ``(Strom, erstes Stück mit Inhalt)``"""
        if cfg.base_url:
            # Gateway-Zweig (Vorfall 2026-11-04, dgx-hab-episoden): der
            # Gateway routet per provider@model-Präfix — auch Alias-only-
            # Instanzen (hab), die die ProviderFactory nicht kennt. Der
            # alte Weg (create_provider mit base_url-Override) warf für
            # Aliase ValueError "not registered" (die Factory resolved
            # per Name, bevor das base_url-kwarg irgendwo ankam) und
            # verheizte den Primary-Kettenplatz + 20–30 s an toten
            # Backups pro Step (ttfb 32–44 s).
            stream = _stream_via_openai_sdk(
                base_url=cfg.base_url, bearer=cfg.bearer,
                provider=ref.provider, model=ref.model,
                bare_model=cfg.bare_model, messages=msgs,
                temperature=temperatur, max_tokens=cfg.max_tokens,
                request_kwargs=request_kwargs,
            )
        else:
            # Direkter Provider-Call (base_url None → Provider-Default,
            # z.B. TU-Aqueduct) braucht das BARE model — aqueduct 400t auf
            # 'tu@glm-…' („no healthy deployments", stream starb leer und
            # die Kette fiel auf hab-qwen zurück; strukt2meta-Vorfall).
            prov = create_provider(ref.provider, api_key=cfg.bearer)
            request = ChatCompletionRequest(
                messages=msgs,
                model=ref.model,
                temperature=temperatur,
                max_tokens=cfg.max_tokens,
                streaming=True,
                **_direkt(request_kwargs),
            )
            stream = prov.stream_complete(request)
        for chunk in stream:
            if _chunk_has_payload(chunk):
                return stream, chunk
        raise RuntimeError(
            f"empty_response: {ref.provider}@{ref.model} lieferte 0 Tokens"
            " (200-Stream ohne Chunks — Präemption/Rate-Limit-Shadow-Verdacht)"
        )  # stream yielded nothing; Klassifizierung: config.empty_response (transient)

    for attempt in range(attempts):
        try:
            return _overtake(oeffnen, ref)
        except Exception as exc:
            err = exc

        kind = classify_error(err)
        if kind in PERMANENT_ERRORS:
            break
        if attempt < attempts - 1:
            ra = _extract_retry_after(err) if kind == "rate_limited" else None
            time.sleep(cfg.retry.delay_for(attempt + 1, ra))

    raise err


def _member_events(
    first,
    stream,
    ref: ModelRef,
    *,
    replay: bool,
    package: str | None,
    client: str | None,
    state: dict,
    ersatz_folgt: bool = False,
):
    """Events of ONE chain member (first chunk + rest) — the single place a stream is read.

    Tool-call fragments are collected and delivered as ONE terminal
    ``("tool_calls", …)`` event. An error mid-stream raises the alarm and ends this
    member; ``state["clean"]`` tells the core whether it ran to completion.
    """
    tc_frags: list = []

    def _of_chunk(chunk):
        for kind, payload in _chunk_events(chunk):
            if kind == "tool_calls_delta":
                tc_frags.extend(payload)
                continue
            # Wer geantwortet hat: Sprang ein Ersatz ein, nannte das Protokoll weiter das erste Modell (2026-12-29).
            yield (kind, {**payload, "modell": str(ref)} if kind == "usage" else payload)

    yield from _of_chunk(first)
    try:
        for chunk in stream:
            yield from _of_chunk(chunk)
    except Exception as exc:
        state["clean"] = False
        emit_alarm(
            alarm_stufe(replay and ersatz_folgt), ref.provider, ref.model,
            classify_error(exc),
            str(exc) + (" (mid-stream, Replay → nächstes Glied)" if replay else " (mid-stream)"),
            package=package, client=client,
        )
        if classify_error(exc) == REPETITION_LOOP and not replay:
            raise RepetitionLoop(str(ref)) from exc  # unbrauchbar, auch wenn schon Text floss — der Aufrufer wiederholt
    if tc_frags:
        yield ("tool_calls", assemble_tool_call_deltas(tc_frags))


def _stream_chain(
    cfg: ResolvedConfig,
    msgs: list[ChatMessage],
    request_kwargs: dict,
    *,
    replay: bool,
    package: str | None,
    client: str | None,
    vollstaendig: bool = False,
):
    """THE streaming core: one chain walk for every streaming front.

    Before the first token: behaves like ``call_llm`` — transient errors retry
    with backoff, then escalate to backup (Q20). Once the first token flows,
    the stream runs to completion with no retry/backup (cannot un-stream) —
    unless ``replay``: then each member's events are buffered and only a member
    that ran clean is yielded; a member stalling mid-stream is discarded and the
    next one starts over. Raises ``LLMChainExhausted`` if every member failed.

    vollstaendig: events flow live as without ``replay``, but a stream that never started or broke
    off ends with ``LLMChainExhausted`` instead of silently — the caller never takes a partial answer for a whole one.
    """
    # task/profile request_kwargs (temperature-Profile, nothink-Flags,
    # chat_template_kwargs …) MIT den per-call kwargs tief mergen — an DIESER einen
    # Stelle. 2026-08 stand das nur in iter_llm_events; stream_llm verlor die
    # Task-Parameter still (TU-Hänger 2026-12-02: enable_thinking kam nie an).
    merged_kwargs = _deep_merge(cfg.request_kwargs, request_kwargs)

    before_first = 0
    mid_stream = 0
    kette, arten = _kette(cfg), []
    for ref in kette:
        try:
            stream, first = _start_stream(ref, cfg, msgs, merged_kwargs)
        except Exception as exc:
            before_first += 1
            arten.append(classify_error(exc))
            vermerk = _merke_ausfall(ref, classify_error(exc))
            emit_alarm(
                alarm_stufe(ref is not kette[-1]), ref.provider, ref.model,
                classify_error(exc), str(exc) + vermerk,
                package=package, client=client,
            )
            continue  # next backup

        _merke_erfolg(ref)
        state = {"clean": True}
        events = _member_events(first, stream, ref, replay=replay, package=package, client=client, state=state,
                                ersatz_folgt=ref is not kette[-1])
        if not replay:
            # first token obtained — drain the rest, no backup (Q20)
            yield from events
            if vollstaendig and not state["clean"]:
                raise LLMChainExhausted(f"{ref}: stream interrupted after the first token", arten=["mid_stream"])
            return  # done — even if mid-stream errored, we don't backup

        # Gepuffert: erst wenn EIN Glied fehlerfrei durchgelaufen ist, fließt der Strom.
        parts = list(events)
        if state["clean"]:
            yield from parts
            return
        mid_stream += 1
        arten.append("mid_stream")
        # Puffer verwerfen, nächstes Glied von vorn

    if replay or vollstaendig:
        if mid_stream and not before_first:
            reason = "stream interrupted after the first token on every model"
        elif before_first and not mid_stream:
            reason = "every model failed before the first token"
        else:
            reason = "every model failed (before first token or interrupted mid-stream)"
        raise LLMChainExhausted(f"LLM chain exhausted ({len(cfg.chain)} model(s)) — {reason}", arten=arten)


def _stream_text(events, *, include_reasoning: bool):
    """The text front: events → pieces. Only content is text — plus the thinking
    on request. ``finish``, ``usage`` and tool calls are events, never text."""
    for kind, payload in events:
        if kind == "content":
            yield StreamPiece(payload, "content") if include_reasoning else payload
        elif include_reasoning and kind == "reasoning":
            yield StreamPiece(payload, "reasoning")


def stream_llm(
    prompt: str | None = None,
    *,
    config: ResolvedConfig | None = None,
    package: str | None = None,
    client: str | None = None,
    task: str | None = None,
    model: str | None = None,
    provider: str | None = None,
    messages: list[ChatMessage] | None = None,
    system_prompt: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    max_attempts: int | None = None,
    env_prefix: str | None = None,
    include_reasoning: bool = False,
    replay_on_error: bool = False,
    **request_kwargs,
) -> Iterator[str]:
    """Streaming invocation. Yields chunk texts as they arrive.

    Before the first token: behaves like ``call_llm`` — transient errors retry
    with backoff, then escalate to backup (Q20). Once the first token flows,
    the stream runs to completion with no retry/backup (cannot un-stream).

    replay_on_error: True → gepuffert statt live: der Strom wird erst
        durchgesammelt; ein Abbruch NACH dem ersten Token (Stall — der TU-Provider
        meldet „stream stalled after N chunks“) verwirft den Puffer und das nächste
        Glied beginnt ganz von vorn. Für strukturierte Extraktion, wo eine
        abgeschnittene Antwort schlimmer ist als eine späte (2026-12-01: DeepSeek
        stallte wiederholt mitten in langen Antworten). Scheitern alle Glieder
        mitten drin → ``LLMChainExhausted`` (laut), nie eine stille Teil-Antwort.

    Args: same resolution shape as ``call_llm`` (minus ``fail_fast``).
        include_reasoning: True → liefert ``StreamPiece``-Stücke (str-Subclass
            mit ``.kind`` ∈ {"reasoning", "content"}) statt nur Content-Text —
            die Denkphase wird live sichtbar, der str-Contract bleibt intakt.
    Yields: str chunk texts (StreamPiece bei include_reasoning=True).
        Alles weitere — ``finish``, ``usage``, Werkzeug-Aufrufe, Denken als
        Ereignisse: ``iter_llm_events``. Beide laufen über denselben Kern
        (:func:`_stream_chain`): gleiche Kette, gleiche Task-Parameter.
    """
    cfg = _resolve_call_config(
        config=config, package=package, client=client, task=task,
        model=model, provider=provider,
        temperature=temperature, max_tokens=max_tokens,
        max_attempts=max_attempts, env_prefix=env_prefix,
    )
    msgs = _build_messages(prompt, messages, system_prompt)
    yield from _stream_text(
        _stream_chain(
            cfg, msgs, request_kwargs,
            replay=replay_on_error,
            package=package or _package_from_env(),
            client=client or os.environ.get("KONTEXT_CLIENT", "").strip() or None,
        ),
        include_reasoning=include_reasoning,
    )


def assemble_tool_call_deltas(frags: list) -> list[dict]:
    """OpenAI-Streaming-Tool-Call-Fragmente zu vollen tool_call-Dicts summieren.

    Der Stream liefert je Fragment ``{index, id?, type?, function: {name?,
    arguments-teilstring}}`` — id/name im ersten Fragment, arguments werden
    über alle Fragmente konateniert. EINE Akkumulations-Stelle (llminvoke),
    Konsumenten bekommen fertige OpenAI-Shape-Dicts
    (``{id, type: 'function', function: {name, arguments}}``) — sortiert nach
    index, wie das Modell sie beabsichtigte.
    """
    acc: dict[int, dict] = {}
    for frag in frags or []:
        idx = getattr(frag, "index", None)
        if idx is None and isinstance(frag, dict):
            idx = frag.get("index")
        if idx is None:
            continue
        slot = acc.setdefault(int(idx), {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
        fid = getattr(frag, "id", None) or (frag.get("id") if isinstance(frag, dict) else None)
        if fid:
            slot["id"] = fid
        ftype = getattr(frag, "type", None) or (frag.get("type") if isinstance(frag, dict) else None)
        if ftype:
            slot["type"] = ftype
        fn = getattr(frag, "function", None) or (frag.get("function") if isinstance(frag, dict) else None)
        fname = (getattr(fn, "name", None) or (fn.get("name") if isinstance(fn, dict) else None)) if fn else None
        fargs = (getattr(fn, "arguments", None) or (fn.get("arguments") if isinstance(fn, dict) else None)) if fn else None
        if fname:
            slot["function"]["name"] += str(fname)
        if fargs:
            slot["function"]["arguments"] += str(fargs)
    return [acc[k] for k in sorted(acc)]


def _chunk_events(chunk):
    """Yield (kind, text) events from a streaming chunk: reasoning + content + usage.

    Der terminale Usage-Chunk (vLLM/OpenAI stream_options.include_usage — der
    Proxy reicht ihn durch) wird als ``("usage", dict)``-Event ausgeliefert,
    damit Streaming-Konsumenten Token-Zahlen behalten (klark0-UI zeigt
    Dauer+Tokens; Vorfall: nach Streaming-Upgrade alles 0).

    Reasoning kommt je nach Provider an TWO Stellen an:
    - ``chunk.message.reasoning_content`` (manche Provider)
    - ``chunk.thinking`` (uniinfer-Contract: TUProvider legt reasoning dort ab)
    Beide pruefen, erster gewinnt.
    """
    msg = getattr(chunk, "message", None)
    r = _chunk_reasoning(chunk)
    if r:
        yield ("reasoning", r)
    c = getattr(msg, "content", None)
    if isinstance(c, str) and c:
        yield ("content", c)
    # Tool-Call-Fragmente (Streaming-Tool-Agenten): roh durchreichen — die
    # Akkumulation macht iter_llm_events via assemble_tool_call_deltas.
    tcd = getattr(msg, "tool_calls_delta", None)
    if tcd:
        yield ("tool_calls_delta", tcd)
    # finish_reason (letzer Content-Chunk): 'length' = max_tokens-Stopp —
    # Konsumenten (Agent) failen darauf laut statt abgeschnittene Antworten.
    fin = getattr(chunk, "finish_reason", None)
    if fin:
        yield ("finish", fin)
    # Terminaler Usage-Chunk: choices leer, usage gefüllt → als Event durchreichen
    # (Details flach aufgestempelt — in/out/cached-in, siehe _stamp_usage_details_flat)
    u = getattr(chunk, "usage", None)
    if u:
        d = u if isinstance(u, dict) else (u.model_dump() if hasattr(u, "model_dump") else dict(u))
        if d:
            yield ("usage", _stamp_usage_details_flat(d))


def iter_llm_events(
    prompt: str | None = None,
    *,
    config: ResolvedConfig | None = None,
    package: str | None = None,
    client: str | None = None,
    task: str | None = None,
    model: str | None = None,
    provider: str | None = None,
    messages: list[ChatMessage] | None = None,
    system_prompt: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    max_attempts: int | None = None,
    env_prefix: str | None = None,
    vollstaendig: bool = False,
    **request_kwargs,
):
    """Streaming invocation yielding ``(kind, text)`` events — ``('reasoning', …)`` (the
    thinking) + ``('content', …)`` (the answer), ``('finish', …)``, ``('usage', …)`` and,
    for tool-call streams, ONE terminal ``('tool_calls', […])`` with the assembled calls.

    Same resolution + retry/backup as ``call_llm`` / ``stream_llm``; once the first
    token flows, the stream runs to completion with no retry/backup (cannot un-stream).
    Use this (not ``stream_llm``) when you want every event — live **thinking**
    (e.g. a streaming audit/Begründung), usage, finish reason, tool calls.

    ``vollstaendig=True``: a dead chain or a stream that breaks off raises ``LLMChainExhausted`` (default: ends silently).
    """
    cfg = _resolve_call_config(
        config=config, package=package, client=client, task=task,
        model=model, provider=provider,
        temperature=temperature, max_tokens=max_tokens,
        max_attempts=max_attempts, env_prefix=env_prefix,
    )
    msgs = _build_messages(prompt, messages, system_prompt)
    yield from _stream_chain(
        cfg, msgs, request_kwargs,
        replay=False,
        package=package or _package_from_env(),
        client=client or os.environ.get("KONTEXT_CLIENT", "").strip() or None,
        vollstaendig=vollstaendig,
    )


# ════════════════════════════════════════════════════════════════════════
# Backward-compat: read_model_config (worker /api/worker/version uses this)
# ════════════════════════════════════════════════════════════════════════

def _package_from_env() -> str | None:
    """Best-effort package name from call stack (for alarm attribution)."""
    return os.environ.get("KONTEXT_PACKAGE", "").strip() or None


def read_model_config(config_path: str | None = None, *, env_prefix: str | None = None) -> dict:
    """Read a package's model config, normalized to {default, tiers, tasks}.

    .. deprecated:: 0.2.0
        Prefer :func:`resolve_model` (ADR 0004). This shim remains for the
        worker ``/api/worker/version`` endpoint and legacy callers.
    """
    import json

    result: dict = {"default": None, "tiers": {}, "tasks": {}}

    if config_path and os.path.isfile(config_path):
        try:
            cfg = json.load(open(config_path, encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cfg = {}

        p, m = cfg.get("provider"), cfg.get("model")
        if p and m:
            result["default"] = f"{p}@{m}"

        llm = cfg.get("llm") or {}
        if isinstance(llm, dict):
            dp, dm = llm.get("default_provider"), llm.get("default_model")
            if dp and dm:
                result["default"] = f"{dp}@{dm}"
            for tier_name, tier_cfg in (llm.get("tiers") or {}).items():
                if isinstance(tier_cfg, dict):
                    models = tier_cfg.get("models") or []
                    if models:
                        result["tiers"][tier_name] = models[0]

        for key, val in cfg.items():
            if key == "llm":
                continue
            if isinstance(val, dict) and val.get("provider") and val.get("model"):
                result["tasks"][key] = f"{val['provider']}@{val['model']}"

    if env_prefix:
        ep = os.environ.get(f"{env_prefix}_PROVIDER", "")
        em = os.environ.get(f"{env_prefix}_MODEL", "")
        if ep and em:
            result["default"] = f"{ep}@{em}"

    return result
