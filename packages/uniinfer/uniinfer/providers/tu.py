from __future__ import annotations
"""
OpenAI-compliant TU provider implementation.
"""
from typing import Any, AsyncIterator
import asyncio
import httpx
import json
import logging
import hashlib
import os
import time
from datetime import datetime, timezone

from ..core import ChatCompletionRequest, ChatCompletionResponse, ChatMessage, ChatProvider, ModelInfo, REASONING_OFF

from ..errors import map_provider_error, UniInferError, RateLimitError
from ..config.providers import get_nothink_prompt_pin_models
from ..logging_utils import log_raw_response
from .model_group_info import apply_model_info, fetch_model_group_info

logger = logging.getLogger(__name__)

TU_BASE_URL = "https://aqueduct.ai.datalab.tuwien.ac.at/v1"
TU_STAGING_BASE_URL = "https://aqueduct-staging.ai.datalab.tuwien.ac.at/v1"

# Raw per-request/chunk logging to logs/tu_raw_chat.log is extremely verbose
# (every SSE line) and was filling disk (196 MB+). It is now gated behind
# the UNIINFER_DEBUG_RAW env var (off by default). Rare error-path diagnostics
# (preemption / empty stream) are still logged regardless of this flag.
def _raw_logging_enabled() -> bool:
    return os.getenv("UNIINFER_DEBUG_RAW", "").lower() in {"1", "true", "yes"}


def _log_outgoing_payload(model: str, payload: dict[str, Any], *, operation: str) -> None:
    """Audit trail for outgoing TU payloads.

    Always-on INFO line: model + payload keys + byte size — enough to spot a
    malformed/mutated request shape in the log without dumping user content.
    Full payload (messages included) only behind UNIINFER_DEBUG_RAW.
    """
    keys = ",".join(sorted(payload.keys()))
    raw = json.dumps(payload, default=str)  # single dump; size line always, raw only when enabled
    logger.info("[tu] %s -> %s | payload keys=[%s] bytes=%d", operation, model, keys, len(raw))
    if _raw_logging_enabled():
        logger.info("[tu] %s -> %s | FULL PAYLOAD: %s", operation, model, raw[:4000])



def _timeout_ctx(model: str, payload: dict[str, Any], budget: float | None = None) -> str:
    """Context-rich timeout message: empty str(httpx.ReadTimeout) produced the
    useless 'tu error: ' relays. Names the likely causes so the operator can
    act (oversized context vs wedged replica) without log diving. ``budget`` is
    the effective wait limit that fired (stream-open vs non-streaming)."""
    if budget is None:
        budget = TU_STREAM_OPEN_TIMEOUT
    kb = len(json.dumps(payload, default=str)) // 1024
    return (f"upstream timeout: no response within {budget:.0f}s "
            f"(model={model}, payload={kb}KB) — "
            f"likely wedged TU replica or oversized context (compact the session)")


def _parse_retry_after(headers: Any) -> float | None:
    """Parse a Retry-After header (delta-seconds or HTTP-date) if present."""
    raw = None
    if hasattr(headers, "get"):
        raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    raw = str(raw).strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        pass
    try:
        from email.utils import parsedate_to_datetime
        dt = parsedate_to_datetime(raw)
        if dt is not None:
            delta = (dt - datetime.now(timezone.utc)).total_seconds()
            return delta if delta > 0 else None
    except (TypeError, ValueError):
        pass
    return None


# Process-wide pool of httpx clients keyed by base_url — one client per
# upstream, reused across all requests (no per-request client creation → no
# native TLS/buffer leak under streaming load). See _get_async_client.
# Loop-aware (uniinfer-shared-client-event-loop-closed): value is (client,
# loop) — asyncio.run-per-call closes each loop, and a client pooled on a dead
# loop serves zombie connections ("Event loop is closed"). Recreate on loop
# mismatch; pooling holds within one long-lived loop.
#
# Keyed by (base_url, key_id): the Authorization header is baked into a client
# at mint time, so DISTINCT upstream keys (pool aliases like tu-klark,
# caller-supplied X-Provider-Key) each need their own pooled client — a
# base_url-only pool would silently serve every request on whichever key
# minted the first client (the historical bare-key-gate finding). Size-capped
# (TU_CLIENT_POOL_MAX, default 32) with oldest-first eviction: distinct keys
# are few (deployed pool + one per own-key caller), so the cap only bounds
# pathological own-key cardinality.
_TU_CLIENT_CACHE: dict[tuple[str, str], tuple[httpx.AsyncClient, asyncio.AbstractEventLoop]] = {}


def _tu_client_pool_max() -> int:
    """Cap for the per-key pooled client cache (env-configurable)."""
    try:
        return max(2, int(os.getenv("TU_CLIENT_POOL_MAX", "32")))
    except ValueError:
        return 32

# --- Stream robustness knobs -------------------------------------------------
# A TU backend that accepts a request but never answers (its wedged-replica
# failure mode) used to hold a stream open for the FULL httpx read timeout
# (300s) before the retry path could act — so a wedged stream produced several-
# minute hangs. These bound that window tightly:
#   * TU_STREAM_OPEN_TIMEOUT — max wait for response headers after POST
#   * TU_STREAM_GAP_TIMEOUT  — max idle time between SSE lines mid-stream
#   * TU_NONSTREAM_OPEN_TIMEOUT — max wait for a non-streaming completion
# A stream idle longer than the gap is treated as wedged: the pooled client is
# evicted and (if no chunk has reached the caller yet) the stream is replayed
# on a fresh connection. A non-streaming POST wedged past its open timeout is
# evicted and retried on fresh routing the same way. All overridable via env.
def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, ""))
    except (TypeError, ValueError):
        return default

TU_STREAM_OPEN_TIMEOUT = _env_float("TU_STREAM_OPEN_TIMEOUT", 90.0)
TU_STREAM_GAP_TIMEOUT = _env_float("TU_STREAM_GAP_TIMEOUT", 60.0)
TU_NONSTREAM_OPEN_TIMEOUT = _env_float("TU_NONSTREAM_OPEN_TIMEOUT", 30.0)


class _TokenBucket:
    """Minimal asyncio-safe token bucket (rate_per_min tokens per minute)."""

    def __init__(self, rate_per_min: float) -> None:
        self.rate = rate_per_min
        self.capacity = max(1.0, rate_per_min)
        self.tokens = float(self.capacity)
        self.updated = time.monotonic()
        self._lock = asyncio.Lock()

    async def take(self) -> float | None:
        """Consume one token; returns None when taken, else the seconds until
        the next token is available (caller decides how to react)."""
        async with self._lock:
            now = time.monotonic()
            self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate / 60.0)
            self.updated = now
            if self.tokens >= 1.0:
                self.tokens -= 1.0
                return None
            return (1.0 - self.tokens) * 60.0 / self.rate


_TU_RATE_BUCKET: _TokenBucket | None = None
_TU_RATE_BUCKET_RATE: float = 0.0


def _get_tu_rate_bucket() -> _TokenBucket | None:
    """Process-wide TU rate budget (TU_RATE_LIMIT_PER_MIN; 0/unset = off).

    TU soft-throttles over-quota requests by WEDGING them (minutes of silence)
    instead of answering 429 — so staying under the quota locally converts
    brutal upstream hangs into clean, immediate 429s with Retry-After."""
    global _TU_RATE_BUCKET, _TU_RATE_BUCKET_RATE
    rate = _env_float("TU_RATE_LIMIT_PER_MIN", 0.0)
    if rate <= 0:
        return None
    if _TU_RATE_BUCKET is None or rate != _TU_RATE_BUCKET_RATE:
        _TU_RATE_BUCKET = _TokenBucket(rate)
        _TU_RATE_BUCKET_RATE = rate
    return _TU_RATE_BUCKET


async def _enforce_tu_rate_budget(model: str) -> None:
    """Raise an immediate RateLimitError when the local TU budget is empty."""
    bucket = _get_tu_rate_bucket()
    if bucket is None:
        return
    wait_s = await bucket.take()
    if wait_s is not None:
        _TU_TELEMETRY.throttled += 1
        logger.warning(
            "[tu] local rate budget exhausted (%s/min) on %s — answering 429 + Retry-After %.1fs instead of wedging upstream",
            bucket.rate, model, wait_s,
        )
        raise RateLimitError(
            f"TU local rate budget exhausted ({bucket.rate:g}/min) — retry in {wait_s:.1f}s (keeps upstream under its quota)",
            status_code=429,
            retry_after=wait_s,
        )


class StreamStalledError(Exception):
    """Internal: a TU stream produced no data within the idle-gap timeout
    (wedged backend). Caught in ``astream_complete`` so it can replay from a
    fresh connection while no chunk has been emitted yet, otherwise it is
    surfaced to the caller as an upstream error."""


def _env_int(name: str, default: int) -> int:
    """Positive int from the environment, else *default* (0 disables)."""
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("Invalid %s=%r, using default %d.", name, raw, default)
        return default
    return value if value > 0 else 0


# Replays for a stream that ended with NO payload at all (vLLM generation halt:
# 200 OK, empty body — non-streaming with the identical payload succeeds,
# vllm#52613/#49717). Safe to replay: nothing reached the caller, so there is
# no prefix to duplicate. 0 = relay the empty stream as an error (historic
# behaviour). The healing counters on _TU_TELEMETRY make the effect measurable
# from /health: healed / (healed + unhealed) is the healing rate.
TU_EMPTY_STREAM_RETRIES = _env_int("TU_EMPTY_STREAM_RETRIES", 1)


class TUTelemetry:
    """Process-wide wedge/stall telemetry for the TU upstream, surfaced through
    the proxy /health ``upstream`` block so an operator can see at a glance how
    much is wedged or hanging right now."""

    def __init__(self) -> None:
        self.evictions = 0            # pooled httpx client evictions
        self.transport_retries = 0    # attempts after the first (retries)
        self.open_stalls = 0          # read timeouts while (re-)opening a stream
        self.body_stalls = 0          # idle-gap timeouts mid-stream
        self.stall_retries = 0        # successful replays after a pre-first-chunk stall
        self.rate_limits = 0          # upstream 429s relayed to the caller
        self.prime_retries = 0        # first-token window hit once (RC#5 retry)
        self.prime_timeouts = 0       # first token never arrived (2 windows) — 504 to caller
        self.last_prime_timeout: dict | None = None  # {model, ts(monotonic)}
        self.throttled = 0            # local 429s from the TU rate budget (TU_RATE_LIMIT_PER_MIN)
        # Empty-stream healing: a stream that ended with NO payload at all
        # (vLLM generation halt — non-streaming with the same payload succeeds,
        # vllm#52613/#49717). Replayed on a fresh connection while nothing has
        # been emitted. The counters below are the healing audit trail: they
        # answer "does the replay actually work?" from /health alone.
        self.empty_stream_retries = 0     # replays triggered
        self.empty_stream_healed = 0      # replay produced payload (healing worked)
        self.empty_stream_unhealed = 0    # every replay also empty (upstream really down)
        self.active_streams: dict[int, dict] = {}  # id -> {start,last,model}
        self._seq = 0

    def note_prime_retry(self, model: str) -> None:
        """First-token window elapsed once; the RC#5 retry is under way."""
        self.prime_retries += 1

    def note_prime_timeout(self, model: str) -> None:
        """Both first-token windows elapsed — caller gets a 504 chunk."""
        self.prime_timeouts += 1
        self.last_prime_timeout = {"model": model, "ts": time.monotonic()}

    def note_empty_stream_retry(self, model: str) -> None:
        """An empty stream is being replayed (healing attempt)."""
        self.empty_stream_retries += 1

    def note_empty_stream_healed(self, model: str) -> None:
        """The replay produced payload — the empty stream was transient."""
        self.empty_stream_healed += 1

    def note_empty_stream_unhealed(self, model: str) -> None:
        """Every replay stayed empty — the upstream is genuinely failing."""
        self.empty_stream_unhealed += 1

    def register_stream(self, model: str) -> int:
        self._seq += 1
        now = time.monotonic()
        self.active_streams[self._seq] = {"start": now, "last": now, "model": model}
        return self._seq

    def touch(self, sid: int) -> None:
        s = self.active_streams.get(sid)
        if s is not None:
            s["last"] = time.monotonic()

    def unregister(self, sid: int) -> None:
        self.active_streams.pop(sid, None)

    def snapshot(self, stalled_after_s: float) -> dict:
        now = time.monotonic()
        stuck = 0
        streams = []
        for s in self.active_streams.values():
            idle = now - s["last"]
            streams.append({
                "model": s["model"],
                "age_s": round(now - s["start"], 1),
                "idle_s": round(idle, 1),
            })
            if idle >= stalled_after_s:
                stuck += 1
        return {
            "evictions": self.evictions,
            "transport_retries": self.transport_retries,
            "open_stalls": self.open_stalls,
            "body_stalls": self.body_stalls,
            "stall_retries": self.stall_retries,
            "rate_limits": self.rate_limits,
            "prime_retries": self.prime_retries,
            "prime_timeouts": self.prime_timeouts,
            "empty_stream_retries": self.empty_stream_retries,
            "empty_stream_healed": self.empty_stream_healed,
            "empty_stream_unhealed": self.empty_stream_unhealed,
            "throttled": self.throttled,
            "last_prime_timeout": (
                {
                    "model": self.last_prime_timeout["model"],
                    "ago_s": round(now - self.last_prime_timeout["ts"], 1),
                }
                if self.last_prime_timeout
                else None
            ),
            "in_flight": len(streams),
            "stuck_streams": stuck,
            "stall_threshold_s": round(stalled_after_s, 1),
            "streams": streams,
        }


_TU_TELEMETRY = TUTelemetry()


async def clear_wedge_state() -> dict:
    """Force-drop + close every pooled TU client and reset the live wedge registry.

    Operator-triggered (proxy POST /debug/wedge/clear) when /health reports
    stuck streams. Closing the pooled httpx clients aborts any wedged in-flight
    request (kill the hang) and empties the pool, so every provider instance
    mints a brand-new connection (with its own API key) on its next request
    instead of reusing the wedged socket. Counters are kept for the historical
    picture; only the *live* stuck state is reset.

    Returns what was dropped/cleared so the caller (and /health) can confirm.
    """
    active = dict(_TU_TELEMETRY.active_streams)
    now = time.monotonic()
    cleared_streams = [
        {"model": s["model"], "idle_s": round(now - s["last"], 1)}
        for s in active.values()
    ]
    _TU_TELEMETRY.active_streams.clear()
    clients = [c for (c, _loop) in _TU_CLIENT_CACHE.values()]
    _TU_CLIENT_CACHE.clear()
    for client in clients:
        try:
            await client.aclose()
        except Exception:
            pass
    return {
        "closed_clients": len(clients),
        "cleared_streams": len(cleared_streams),
        "streams": cleared_streams,
    }


class TUProvider(ChatProvider):
    """TU (Tencent Unbounded) LLM Provider implementation."""

    _DEFAULT_MAX_TOKENS = 8192
    # Thinking-disable keys across the reasoning families served by TU (vLLM).
    # Qwen3.x/Gemma 4 read "enable_thinking"; DeepSeek V3.1/V4 + Holo2 read
    # "thinking". A reasoning-off intent fans BOTH out — each chat template
    # picks the key it understands and ignores the rest, so no per-model
    # registry is needed (verified live 2026-08-14: deepseek-v4-flash-284b
    # honors thinking:false, ignores enable_thinking; qwen-3.6-35b is the
    # inverse). New reasoning families pick one of these spellings for free.
    _THINKING_OFF_KNOBS: tuple[str, ...] = ("enable_thinking", "thinking")
    # Models where the template soft-switch in the first user message is the
    # VERIFIED way to disable thinking — shipped config, not code
    # (config/thinking_switches.json; Issue uniinfer-tu-nothink-pin-schadet-glm-5-3).
    _NOTHINK_PIN_MODELS: frozenset = get_nothink_prompt_pin_models("tu")
    # Soft-Switch-Token, das das Template liest (nur wo verifiziert).
    _NOTHINK_PIN_PREFIX = "/nothink"
    ACCESS_TIER = "granted"  # key-granted: TU Wien Aqueduct (university-hosted, access via key — not a public free tier, not paid-$)
    _CREDGOO_SERVICE = "tu"
    _DEFAULT_BASE_URL = TU_BASE_URL
    # OpenAI passthrough params to NEVER forward to vLLM even if a client sends
    # them as extras. Empty by default (vLLM ignores unknowns).
    EXTRA_FORWARD_DENY: frozenset[str] = frozenset()
    # One replay for a completion that carried nothing at all. TU Aqueduct
    # intermittently answers finish=length with empty content and no tool_calls
    # (the answer broke off before the call — toolcall_probe, 2026-10-10); the
    # same request on a fresh connection lands on a healthy replica, and the
    # dead attempt consumed no tokens. Without this flag the empty answer is
    # relayed as-is, which to an agent looks like a model bug.
    EMPTY_COMPLETION_RETRIES = 1
    MODEL_GROUP_INFO = True

    def __init__(self, api_key: str | None = None, base_url: str | None = None, supports_reasoning_effort: bool = False):
        """Initialize the TU provider.
        
        Args:
            api_key: The API key for TU. Defaults to TU_API_KEY env var.
            base_url: The base URL for the API.
            supports_reasoning_effort: Whether the backend supports reasoning_effort parameter.
                                       Aqueduct-backed endpoints typically don't support this.
        """
        self.api_key = api_key or os.getenv("TU_API_KEY")
        self._key_source = "explicit" if api_key else ("env" if os.getenv("TU_API_KEY") else "credgoo")
        if not self.api_key:
            try:
                from credgoo import get_api_key
                self.api_key = get_api_key(self._CREDGOO_SERVICE)
            except (ImportError, Exception):
                pass
        self.base_url = base_url or self._DEFAULT_BASE_URL
        self.supports_reasoning_effort = supports_reasoning_effort
        self._async_client: httpx.AsyncClient | None = None
        self._owns_client = True  # False once _get_async_client returns a pooled client
        
    def _new_async_client(self) -> httpx.AsyncClient:
        """Mint a fresh AsyncClient for this provider's base_url."""
        return httpx.AsyncClient(
            base_url=self.base_url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            },
            timeout=httpx.Timeout(300.0, connect=30.0),  # 5 min timeout for large models
            http2=True,
        )

    def _refresh_credgoo_key(self) -> bool:
        """Refetch the API key from credgoo after an upstream 401.

        credgoo-issued keys rotate without notice; a long-running process (the
        amd proxy) holds the old key until restart. Returns True when the key
        actually changed (caller should rebuild the pooled client — the key is
        baked into its Authorization header — and retry). Explicit/env keys are
        never refreshed here: the caller owns them.
        """
        if self._key_source != "credgoo":
            return False
        try:
            from credgoo import get_api_key
            # no_cache: the 401 IS the invalidation signal. A cached read would
            # serve the very key that just failed (TTL up to 7 days), so the
            # recovery could never see a rotation — it would raise "permanent
            # auth error" until the entry aged out. Truth lives on the backend;
            # the cache is only the fast path for calls that did NOT fail.
            fresh = get_api_key(self._CREDGOO_SERVICE, no_cache=True)
        except Exception as e:
            logger.warning("[%s] credgoo key refresh failed: %s", self._CREDGOO_SERVICE, e)
            return False
        if fresh and fresh != self.api_key:
            logger.info("[%s] credgoo key rotated — updated", self._CREDGOO_SERVICE)
            self.api_key = fresh
            return True
        return False

    def _replace_pooled_client(self) -> httpx.AsyncClient:
        """Evict the pooled client after a read timeout (wedged upstream backend).

        A backend that accepts the request but never answers (TU's wedged-
        replica failure mode) pins the pooled h2 connection — every multiplexed
        request on it hangs for the full read timeout, and so does every retry
        that reuses it. Replacing the pool entry forces the retry onto a fresh
        TCP/TLS connection (fresh load-balancer routing). The old client is
        deliberately NOT closed: in-flight requests on it must finish; it is
        dropped for GC instead.
        """
        _TU_TELEMETRY.evictions += 1
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        replacement = self._new_async_client()
        _TU_CLIENT_CACHE[self._client_cache_key()] = (replacement, loop)
        self._async_client = replacement
        self._owns_client = False
        logger.warning(
            "[%s] wedged routing — pooled client evicted; the next request gets a fresh connection",
            self._CREDGOO_SERVICE,
        )
        return replacement

    def _client_cache_key(self) -> tuple[str, str]:
        """Cache identity: (base_url, key-id) — one pooled client per KEY."""
        key_id = hashlib.sha256((self.api_key or "").encode()).hexdigest()[:16]
        return (self.base_url, key_id)

    async def _get_async_client(self) -> httpx.AsyncClient:
        """Get the shared (per base_url AND upstream key) httpx.AsyncClient for TU.

        Pooled per (base_url, key_id) so every request reuses ONE client (and
        its connection pool) instead of minting one per Target — per-request
        creation leaked native TLS/buffer memory under streaming load. Distinct
        upstream keys (aliases, caller-supplied) get distinct clients: the
        Authorization header is baked in at mint time. The client is cached
        process-wide; aclose() skips it (see _owns_client)."""
        # Respect a caller/test-injected client before consulting the pool.
        if self._async_client is not None and not self._async_client.is_closed:
            # Re-sync with the process-wide pool: a concurrent request may have
            # evicted this client after a read timeout (see _replace_pooled_client).
            # Without this, long-lived provider instances would keep serving on
            # the wedged connection forever. Injected clients (_owns_client) are
            # exempt — the caller owns their lifecycle.
            if not self._owns_client:
                pooled = _TU_CLIENT_CACHE.get(self._client_cache_key())
                if pooled is not None:
                    pooled_client = pooled[0]
                    if pooled_client is not self._async_client and not pooled_client.is_closed:
                        self._async_client = pooled_client
            return self._async_client
        loop = asyncio.get_running_loop()
        cached = _TU_CLIENT_CACHE.get(self._client_cache_key())
        if cached is not None:
            client, client_loop = cached
            if client.is_closed or client_loop is not loop or client_loop.is_closed():
                cached = None
        if cached is not None:
            client = cached[0]
        else:
            # HTTP/2 multiplexing: one connection per host serves all concurrent
            # streams, so the pool never reaches the contention that triggers the
            # httpcore #1093 connection-slot leak (HTTP/1.1-specific). ALPN falls
            # back to HTTP/1.1 for hosts that don't speak h2. Replaces the earlier
            # keepalive=0 workaround (which cost a TLS handshake per request).
            client = self._new_async_client()
            key = self._client_cache_key()
            while len(_TU_CLIENT_CACHE) >= _tu_client_pool_max():
                oldest_key, oldest = next(iter(_TU_CLIENT_CACHE.items()))
                if oldest_key == key:
                    break
                del _TU_CLIENT_CACHE[oldest_key]
                try:
                    await oldest[0].aclose()
                except Exception:
                    pass
            _TU_CLIENT_CACHE[key] = (client, loop)
        self._async_client = client
        self._owns_client = False
        return client

    async def aclose(self) -> None:
        """TU's httpx client is process-pooled per base_url (see
        _get_async_client) — never close it per request."""
        return

    async def _post_with_ratelimit_retry(
        self, client: httpx.AsyncClient, url: str, payload: dict[str, Any], model: str, max_retries: int | None = None
    ) -> httpx.Response:
        """POST with transparent 429 + transport-error retries.

        Upstream HTTP 429 is NOT throttled or internally retried — it is relayed
        to the caller as a RateLimitError immediately (the client does its own
        backoff). Only transient transport errors are retried a few times
        (TU_TRANSPORT_RETRIES, default 4; 0 = lean relay: fail on first error).
        """
        if max_retries is None:
            max_retries = int(_env_float("TU_TRANSPORT_RETRIES", 4.0))
        _log_outgoing_payload(model, payload, operation="POST")
        last_exc: Exception | None = None
        # Bound how long we wait for a non-streaming response: a wedged TU
        # replica answers only after 45–600s (production observation) while a
        # fresh-routing retry returns in <1s — fail this case in
        # TU_NONSTREAM_OPEN_TIMEOUT seconds instead of the client's 300s read
        # budget, so the evict+retry path below can heal it. Mirrors the
        # stream-open override in _open_stream_with_ratelimit_retry.
        base_t = getattr(client, "timeout", None)
        if isinstance(base_t, httpx.Timeout):
            open_timeout = httpx.Timeout(
                connect=base_t.connect, read=TU_NONSTREAM_OPEN_TIMEOUT,
                write=base_t.write, pool=base_t.pool,
            )
        else:
            open_timeout = httpx.Timeout(TU_NONSTREAM_OPEN_TIMEOUT, connect=30.0)
        for attempt in range(max_retries + 1):
            try:
                response = await client.post(url, json=payload, timeout=open_timeout)
            except httpx.TimeoutException as e:
                last_exc = e
                logger.warning("[%s] read timeout on %s (attempt %d/%d): %s %s", self._CREDGOO_SERVICE, model, attempt + 1, max_retries + 1, e, _timeout_ctx(model, payload, TU_NONSTREAM_OPEN_TIMEOUT))
                # Evict the poisoned pooled connection even when we won't retry:
                # pool hygiene, not a retry — a wedged backend pins the pooled
                # h2 connection, so without eviction every LATER request (lean
                # relay: TU_TRANSPORT_RETRIES=0 relays the failure to the
                # caller, whose own retry then arrives) would keep hitting the
                # wedged routing for as long as the replica stays wedged.
                if not self._owns_client:
                    client = self._replace_pooled_client()
                if attempt < max_retries:
                    _TU_TELEMETRY.transport_retries += 1
                    await asyncio.sleep(min(2.0 * (attempt + 1), 8.0))
                    continue
                raise map_provider_error(
                    self._CREDGOO_SERVICE, Exception(_timeout_ctx(model, payload, TU_NONSTREAM_OPEN_TIMEOUT))) from e
            except httpx.TransportError as e:
                last_exc = e
                logger.warning("[tu] network error on %s (attempt %d/%d): %s", model, attempt + 1, max_retries + 1, e)
                # Same wedged-routing poisoning as a read timeout (an LB-killed
                # silent connection) — evict unconditionally, retry optionally.
                if not self._owns_client:
                    client = self._replace_pooled_client()
                if attempt < max_retries:
                    _TU_TELEMETRY.transport_retries += 1
                    await asyncio.sleep(min(2.0 * (attempt + 1), 8.0))
                    continue
                raise map_provider_error(self._CREDGOO_SERVICE, e)
            if response.status_code == 401 and attempt < max_retries:
                # Key rotation: credgoo-issued keys rotate without notice and the
                # pooled client carries the old one in its Authorization header.
                # Refetch → rebuild → retry; if the key is unchanged (or not
                # credgoo-sourced) raise immediately (permanent error).
                if self._refresh_credgoo_key():
                    if not self._owns_client:
                        client = self._replace_pooled_client()
                    continue
                raise map_provider_error(
                    self._CREDGOO_SERVICE,
                    Exception(f"TU API error: 401 - {response.text}"),
                    status_code=401,
                    response_body=response.text,
                )
            if response.status_code == 429:
                # Transparent rate-limit transport: no proxy-side throttle — just
                # relay the upstream 429 to the caller; the client does its own
                # backoff instead of hanging on an internal replay.
                _TU_TELEMETRY.rate_limits += 1
                logger.warning("[%s] 429 on model %s — relaying 429 to caller", self._CREDGOO_SERVICE, model)
                raise map_provider_error(
                    self._CREDGOO_SERVICE,
                    Exception(f"TU API error: 429 - {response.text}"),
                    status_code=429,
                    response_body=response.text,
                    retry_after=_parse_retry_after(response.headers),
                )
            return response
        if last_exc is not None:
            if isinstance(last_exc, httpx.TimeoutException):
                raise map_provider_error(self._CREDGOO_SERVICE, Exception(_timeout_ctx(model, payload, TU_NONSTREAM_OPEN_TIMEOUT)))
            raise map_provider_error(self._CREDGOO_SERVICE, last_exc)
        raise map_provider_error(self._CREDGOO_SERVICE, Exception("TU API error: exhausted retries"))

    async def _open_stream_with_ratelimit_retry(
        self, client: httpx.AsyncClient, url: str, payload: dict[str, Any], model: str, max_retries: int | None = None
    ):
        """Open a streaming POST with transparent 429 + transport-error retries.

        Retries are env-tunable (TU_TRANSPORT_RETRIES, default 4; 0 = lean relay).

        Returns the ``(context_manager, response)`` pair; the caller must exit
        the context manager (e.g. via ``finally``). Upstream 429 is relayed to
        the caller as a RateLimitError immediately (no throttle/retry); only
        transient transport errors are retried a few times.
        """
        if max_retries is None:
            max_retries = int(_env_float("TU_TRANSPORT_RETRIES", 4.0))
        _log_outgoing_payload(model, payload, operation="STREAM-OPEN")
        last_exc: Exception | None = None
        # Bound how long we wait for response headers after POST. TU's wedged
        # backend accepts but never answers; a per-request read timeout here fails
        # that case in TU_STREAM_OPEN_TIMEOUT seconds instead of the client's 300s
        # streaming budget. The injected/retry client reuses its own pool timeout.
        base_t = getattr(client, "timeout", None)
        # Modell-abhängiger Open-Timeout (live 2026-11-02): Grossmodelle
        # (glm-5.x, 744B) brauchen auf GROSSen Prompts (strukt2meta-Kriterien:
        # Template + komplette AAB, ~50k Tokens) länger als 90s PREFILL, ehe
        # die ersten Headers kommen — der 90s-Wedged-Schutz fällte sie
        # fälschlich und die Kette fiel auf hab-qwen (SOLL-Vertrag stirbt).
        # Kleinmodelle behalten 90s (wedged replica wird weiterhin schnell
        # erkannt); Grossmodell-Budget separat per Env überschreibbar.
        _open_budget = (
            _env_float("TU_STREAM_OPEN_TIMEOUT_BIG", 300.0)
            if str(model).lower().startswith("glm-5")
            else TU_STREAM_OPEN_TIMEOUT
        )
        if isinstance(base_t, httpx.Timeout):
            open_timeout = httpx.Timeout(
                connect=base_t.connect, read=_open_budget,
                write=base_t.write, pool=base_t.pool,
            )
        else:
            open_timeout = httpx.Timeout(_open_budget, connect=30.0)
        for attempt in range(max_retries + 1):
            try:
                cm = client.stream("POST", url, json=payload, timeout=open_timeout)
                response = await cm.__aenter__()
            except httpx.TimeoutException as e:
                last_exc = e
                _TU_TELEMETRY.open_stalls += 1
                logger.warning("[%s] read timeout on %s stream (attempt %d/%d): %s %s", self._CREDGOO_SERVICE, model, attempt + 1, max_retries + 1, e, _timeout_ctx(model, payload))
                # Same unconditional pool hygiene as the non-streaming path:
                # evict the wedged routing even when the lean-relay config
                # (TU_TRANSPORT_RETRIES=0) relays the failure to the caller.
                if not self._owns_client:
                    client = self._replace_pooled_client()
                if attempt < max_retries:
                    _TU_TELEMETRY.transport_retries += 1
                    await asyncio.sleep(min(2.0 * (attempt + 1), 8.0))
                    continue
                raise map_provider_error(
                    self._CREDGOO_SERVICE, Exception(_timeout_ctx(model, payload))) from e
            except httpx.TransportError as e:
                last_exc = e
                logger.warning("[tu] network error on %s stream (attempt %d/%d): %s", model, attempt + 1, max_retries + 1, e)
                # Same wedged-routing poisoning — evict unconditionally, retry
                # optionally, mirroring the non-streaming path.
                if not self._owns_client:
                    client = self._replace_pooled_client()
                if attempt < max_retries:
                    _TU_TELEMETRY.transport_retries += 1
                    await asyncio.sleep(min(2.0 * (attempt + 1), 8.0))
                    continue
                raise map_provider_error(self._CREDGOO_SERVICE, e)
            if response.status_code == 401 and attempt < max_retries:
                # Same key-rotation handling as the non-streaming path: refetch
                # from credgoo, rebuild the pooled client (Authorization header),
                # retry. Unchanged key → permanent auth error.
                if self._refresh_credgoo_key():
                    try:
                        await cm.__aexit__(None, None, None)
                    except Exception:
                        pass
                    if not self._owns_client:
                        client = self._replace_pooled_client()
                    continue
                error_body = await response.aread()
                try:
                    await cm.__aexit__(None, None, None)
                except Exception:
                    pass
                raise map_provider_error(
                    self._CREDGOO_SERVICE,
                    Exception(f"TU API error: 401 - {error_body}"),
                    status_code=401,
                    response_body=error_body,
                )
            if response.status_code == 429:
                # Transparent rate-limit transport (see _post_with_ratelimit_retry):
                # no proxy-side throttle — surface the upstream 429 to the caller.
                _TU_TELEMETRY.rate_limits += 1
                logger.warning("[%s] 429 on model %s stream — relaying 429 to caller", self._CREDGOO_SERVICE, model)
                error_body = await response.aread()
                try:
                    await cm.__aexit__(None, None, None)
                except Exception:
                    pass
                raise map_provider_error(
                    self._CREDGOO_SERVICE,
                    Exception(f"TU API error: 429 - {error_body}"),
                    status_code=429,
                    response_body=error_body,
                    retry_after=_parse_retry_after(response.headers),
                )
            if response.status_code != 200:
                error_body = await response.aread()
                log_raw_response(
                    provider=self._CREDGOO_SERVICE,
                    operation="chat.completions.stream",
                    raw_response={
                        "status_code": response.status_code,
                        "body": error_body.decode("utf-8", errors="replace"),
                    },
                    log_file=os.path.join(os.getcwd(), "logs", "tu_raw_chat.log"),
                )
                try:
                    await cm.__aexit__(None, None, None)
                except Exception:
                    pass
                raise map_provider_error(
                    self._CREDGOO_SERVICE,
                    Exception(f"TU API error: {response.status_code} - {error_body}"),
                    status_code=response.status_code,
                    response_body=error_body,
                )
            return cm, response
        if last_exc is not None:
            if isinstance(last_exc, httpx.TimeoutException):
                raise map_provider_error(self._CREDGOO_SERVICE, Exception(_timeout_ctx(model, payload)))
            raise map_provider_error(self._CREDGOO_SERVICE, last_exc)
        raise map_provider_error(self._CREDGOO_SERVICE, Exception("TU API error: exhausted stream retries"))

    def _prepare_payload(self, request: ChatCompletionRequest) -> dict[str, Any]:
        """Prepare the request payload for the TU API.
        
        Args:
            request: The ChatCompletionRequest object.
            
        Returns:
            dict[str, Any]: The payload for the API request.
        """
        messages = []
        for m in request.messages:
            content = m.content
            # Preserve multimodal OpenAI-style content (text + image_url) for VLM models.
            # Fallback: if list is malformed/non-dict, keep only text parts.
            if isinstance(content, list):
                if all(isinstance(part, dict) and part.get("type") in {"text", "image_url"} for part in content):
                    content = content
                else:
                    text_parts = []
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "text":
                            text_parts.append(part.get("text", ""))
                    content = "".join(text_parts) if text_parts else None

            msg = {"role": m.role, "content": content}
            if m.tool_calls:
                msg["tool_calls"] = m.tool_calls
            if m.tool_call_id:
                msg["tool_call_id"] = m.tool_call_id
            messages.append(msg)

        payload = {
            "model": request.model or "qwen-coder-30b",
            "messages": messages,
            "temperature": request.temperature,
            "stream": request.streaming
        }
        payload["max_tokens"] = request.max_tokens or self._DEFAULT_MAX_TOKENS
            
        if request.tools:
            payload["tools"] = request.tools
            # `tool_choice="required"` is intentionally NOT supported on TU.
            # vLLM's required path uses constrained decoding, which conflicts
            # with the GLM-5.x reasoning/tool parser and produces deterministic
            # upstream 500s on reasoning models (e.g. glm-5.2-744b-preview).
            # See vLLM #42400, #39757, #36857 and vLLM forum #1945.
            # Fail fast with a clear message instead of forwarding a broken call.
            # To force a specific tool, pass a named tool_choice, e.g.:
            #   {"type": "function", "function": {"name": "..."}}
            if request.tool_choice == "required":
                raise ValueError(
                    "tool_choice='required' is not supported by the TU provider "
                    "(upstream vLLM constrained-decoding bug on reasoning models). "
                    "Use tool_choice='auto', or a named tool_choice to force a specific tool."
                )
            if request.tool_choice:
                payload["tool_choice"] = request.tool_choice
        
        if request.reasoning_effort and self.supports_reasoning_effort:
            payload["reasoning_effort"] = request.reasoning_effort

        # chat_template_kwargs — generic vLLM passthrough and the RELIABLE
        # thinking knob (top-level enable_thinking is silently ignored by
        # Qwen3.x / GLM-5.x; vLLM #35574). Forwarded verbatim: the escape hatch.
        ctk = dict(request.chat_template_kwargs or {})
        # reasoning_effort none/minimal disables reasoning (the cross-provider
        # contract). Different reasoning families expose DIFFERENT disable keys
        # here, so we inject the union of every known "thinking off" spelling:
        # Qwen3.x/Gemma read enable_thinking, DeepSeek V3.1/V4 + Holo2 read
        # thinking. The chat template consumes the key it understands and
        # ignores the others — no per-model branch needed. Caller VALUES win
        # for their own key (setdefault), but the union is ALWAYS completed:
        # one spelling alone is not portable across families — a caller
        # setting only enable_thinking still gets thinking added, so DeepSeek
        # keeps honoring the off (2026-12-03, Issue
        # uniinfer-tu-nothink-pin-schadet-glm-5-3: enable_thinking-only ran
        # 98s thinking on DeepSeek).
        if request.reasoning_effort in REASONING_OFF:
            for _knob in self._THINKING_OFF_KNOBS:
                ctk.setdefault(_knob, False)
        # Graduierte reasoning_effort (low/medium/high/xhigh) auf den
        # ZUVERLÄSSIGEN Transport heben (2026-11-09): llminvoices generisches
        # `thinking: medium` schreibt top-level reasoning_effort — Aqueduct
        # ignoriert das still (bzw. 400 je Client), während dasselbe Feld in
        # chat_template_kwargs dokumentiert funktioniert (3/3 Sonden live).
        # Gleiche escape-hatch-Prezedenz wie bei OFF: explizite ctk-Keys des
        # Callers gewinnen.
        if (
            request.reasoning_effort
            and request.reasoning_effort not in REASONING_OFF
            and "reasoning_effort" not in ctk
        ):
            ctk["reasoning_effort"] = request.reasoning_effort
        if ctk:
            payload["chat_template_kwargs"] = ctk

        # Template-Soft-Switch in der ersten User-Message: wirkt NUR, wo das
        # Chat-Template ihn liest. Kein glm-5*-Präfix im Code — die Liste der
        # live verifizierten Modelle steht in config/thinking_switches.json
        # (shipped, wie provider_limits.json). Grund: GLM-5.3-Templates lesen
        # weder enable_thinking/thinking noch einen Soft-Switch (vLLM #54744,
        # Maintainer: "GLM-5.3 officially no longer supports enable_thinking")
        # — der Pin trieb das Modell in 8/12 Aufrufen denkend in die
        # Token-Grenze (13–27 s; ohne Pin 3/3 richtig in 3–6 s). Nur pinnen,
        # wo verifiziert (glm-5.2-744b-preview, live 2026-11-02: 0,8 s TTFT).
        _reasoning_off = request.reasoning_effort in REASONING_OFF or any(
            ctk.get(k) is False for k in self._THINKING_OFF_KNOBS
        )
        if _reasoning_off and str(request.model or "").lower() in self._NOTHINK_PIN_MODELS:
            for i, m in enumerate(payload["messages"]):
                if m.get("role") == "user":
                    if not str(m.get("content", "")).lstrip().startswith(self._NOTHINK_PIN_PREFIX):
                        payload["messages"][i] = {
                            **m,
                            "content": self._NOTHINK_PIN_PREFIX + "\n" + str(m.get("content", "")),
                        }
                    break

        # OpenAI passthrough: forward unmapped OpenAI params (top_p,
        # response_format, seed, stream_options, logprobs, …) verbatim so new
        # OpenAI features reach vLLM without a per-field code change. Critically
        # this carries stream_options.include_usage so vLLM emits a terminal
        # usage chunk — without it, streaming consumers never see token counts.
        if getattr(request, "extra", None):
            _deny = getattr(self, "EXTRA_FORWARD_DENY", None) or frozenset()
            for _k, _v in request.extra.items():
                if _k not in _deny:
                    payload[_k] = _v

        return payload

    async def acomplete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        await _enforce_tu_rate_budget(request.model or "unknown")
        """Async completion implementation for TU."""
        client = await self._get_async_client()
        payload = self._prepare_payload(request)

        try:
            response = await self._post_with_ratelimit_retry(client, "/chat/completions", payload, request.model)

            # Log raw response for debugging (gated: very verbose)
            raw_text = response.text
            if _raw_logging_enabled():
                log_raw_response(
                    provider=self._CREDGOO_SERVICE,
                    operation="chat.completions",
                    raw_response={
                        "status_code": response.status_code,
                        "body": raw_text[:1000] if raw_text else "(empty)",
                    },
                    log_file=os.path.join(os.getcwd(), "logs", "tu_raw_chat.log"),
                )
            
            if response.status_code != 200:
                raise map_provider_error(self._CREDGOO_SERVICE, Exception(f"TU API error: {response.status_code} - {raw_text}"), status_code=response.status_code, response_body=raw_text)

            if not raw_text or not raw_text.strip():
                raise map_provider_error(self._CREDGOO_SERVICE, Exception("TU API returned empty response"), status_code=500, response_body="(empty)")
            
            try:
                data = response.json()
            except Exception as json_err:
                raise map_provider_error(self._CREDGOO_SERVICE, Exception(f"TU API JSON parse error: {json_err}. Response: {raw_text[:500]}"), status_code=500, response_body=raw_text)
            choice = (data.get("choices") or [{}])[0]
            message_data = choice.get("message", {}) or {}

            content = message_data.get("content")
            tool_calls = message_data.get("tool_calls")
            # Handle reasoning_content (TU thinking models)
            reasoning_content = message_data.get("reasoning_content") or message_data.get("reasoning")

            # TU throttles (>25 req/min) with 200 + empty content instead of a
            # proper 429. Empty is only legitimate when thinking consumed the
            # whole max_tokens budget (reasoning present) or the answer is a
            # tool call — anything else is a rate-limit shadow: map it onto the
            # existing 429 path so client-side backoff engages.
            if not content and not reasoning_content and not tool_calls:
                raise map_provider_error(
                    self._CREDGOO_SERVICE,
                    Exception("TU API returned empty content (suspected rate-limit shadow)"),
                    status_code=429,
                    response_body=raw_text[:500],
                )

            message = ChatMessage(
                role=message_data.get("role", "assistant"),
                content=content,
                tool_calls=tool_calls,
                tool_call_id=message_data.get("tool_call_id")
            )

            return ChatCompletionResponse(
                message=message,
                provider=self._CREDGOO_SERVICE,
                model=data.get("model", request.model or "qwen-coder-30b"),
                usage=data.get("usage", {}),
                raw_response=data,
                finish_reason=choice.get("finish_reason"),
                thinking=reasoning_content
            )
        except Exception as e:
            if isinstance(e, UniInferError):
                raise
            raise map_provider_error(self._CREDGOO_SERVICE, e)

    async def astream_complete(self, request: ChatCompletionRequest) -> AsyncIterator[ChatCompletionResponse]:
        await _enforce_tu_rate_budget(request.model or "unknown")
        """Async streaming completion implementation for TU.

        A stream that produces no data within ``TU_STREAM_GAP_TIMEOUT`` is
        treated as wedged: the pooled client is evicted and, while no chunk has
        reached the caller yet (nothing to replay), the stream is replayed on a
        fresh connection. Once data has been emitted it can no longer be
        replayed, so a stall there is surfaced as an upstream error. The retry
        window here only covers body stalls; ``_open_stream_with_ratelimit_retry``
        still owns the open-phase (headers) retries.
        """
        request.streaming = True
        payload = self._prepare_payload(request)
        max_retries = 4
        empty_stream_retries = TU_EMPTY_STREAM_RETRIES
        last_stall: StreamStalledError | None = None
        for attempt in range(max_retries + 1):
            client = await self._get_async_client()
            cm = response = None
            chunks_yielded = 0  # Track if we receive any valid chunks
            received_done = False  # Track if we received [DONE] marker
            received_finish_reason = False  # Track if we received finish_reason
            received_payload = False  # Track if any content/reasoning/tool_calls arrived
            try:
                cm, response = await self._open_stream_with_ratelimit_retry(
                    client, "/chat/completions", payload, request.model
                )
                sid = _TU_TELEMETRY.register_stream(request.model)
                try:
                    it = response.aiter_lines()
                    while True:
                        try:
                            line = await asyncio.wait_for(it.__anext__(), timeout=TU_STREAM_GAP_TIMEOUT)
                        except StopAsyncIteration:
                            break
                        except asyncio.TimeoutError:
                            # Wedged: no data within the idle gap. Evict the
                            # pooled connection and (if nothing emitted yet)
                            # replay fresh — handled in the except below.
                            _TU_TELEMETRY.body_stalls += 1
                            _TU_TELEMETRY.touch(sid)
                            raise StreamStalledError(request.model) from None
                        _TU_TELEMETRY.touch(sid)
                        if not line:
                            continue
                        if line.strip() == 'data: [DONE]':
                            received_done = True
                            break
                        if not line.startswith('data: '):
                            continue
                        # Per-chunk logging is extremely verbose and was filling disk.
                        # Only enabled when UNIINFER_DEBUG_RAW=1.
                        if _raw_logging_enabled():
                            log_raw_response(
                                provider=self._CREDGOO_SERVICE,
                                operation="chat.completions.stream",
                                raw_response={"line": line},
                                log_file=os.path.join(os.getcwd(), "logs", "tu_raw_chat.log"),
                            )

                        try:
                            data_str = line[6:]
                            data = json.loads(data_str)
                            if 'choices' in data and len(data['choices']) > 0:
                                choice = data['choices'][0]
                                delta = choice.get('delta', {})
                                finish_reason = choice.get('finish_reason')

                                if finish_reason:
                                    received_finish_reason = True

                                content = delta.get('content')
                                # Handle reasoning_content (TU thinking models)
                                reasoning_content = delta.get('reasoning_content') or delta.get('reasoning')
                                tool_calls = delta.get('tool_calls')
                                if content or reasoning_content or tool_calls:
                                    received_payload = True

                                if not content and not reasoning_content and not tool_calls and not finish_reason:
                                    if not data.get("usage"):
                                        continue

                                chunks_yielded += 1
                                message = ChatMessage(
                                    role=delta.get('role', 'assistant'),
                                    content=content,
                                    tool_calls=tool_calls
                                )

                                yield ChatCompletionResponse(
                                    message=message,
                                    provider=self._CREDGOO_SERVICE,
                                    model=data.get("model", request.model),
                                    usage=data.get("usage") or {},
                                    raw_response=data,
                                    finish_reason=finish_reason,
                                    thinking=reasoning_content  # Separate thinking content
                                )
                            elif data.get("usage"):
                                # Terminal usage-only chunk (choices:[]). vLLM emits this
                                # when stream_options.include_usage is set; forward it so
                                # the proxy can emit usage to clients.
                                yield ChatCompletionResponse(
                                    message=ChatMessage(role="assistant", content=None),
                                    provider=self._CREDGOO_SERVICE,
                                    model=data.get("model", request.model),
                                    usage=data["usage"],
                                    raw_response=data,
                                    finish_reason=None,
                                    thinking=None,
                                )
                        except json.JSONDecodeError:
                            continue
                finally:
                    _TU_TELEMETRY.unregister(sid)

            except StreamStalledError as e:
                last_stall = e
                if chunks_yielded > 0 or attempt >= max_retries:
                    # Already streamed data to the caller (can't replay without
                    # duplicating the prefix) or out of attempts: clear the
                    # wedged connection for concurrent requests and surface the
                    # stall as an error.
                    if not self._owns_client:
                        client = self._replace_pooled_client()
                    raise map_provider_error(
                        self._CREDGOO_SERVICE,
                        Exception(f"TU stream stalled after {chunks_yielded} chunks on {request.model}"),
                    ) from e
                # Nothing emitted yet → safe to replay the whole stream on a
                # fresh connection (fresh LB routing) instead of erroring out.
                _TU_TELEMETRY.stall_retries += 1
                if not self._owns_client:
                    client = self._replace_pooled_client()
                await asyncio.sleep(min(2.0 * (attempt + 1), 8.0))
                continue
            except Exception as e:
                if isinstance(e, UniInferError):
                    raise
                raise map_provider_error(self._CREDGOO_SERVICE, e)
            finally:
                if cm is not None:
                    try:
                        await cm.__aexit__(None, None, None)
                    except Exception:
                        pass

            # Stream ended: run the (unchanged) completeness guards.
            # Detect incomplete stream (preemption) - stream ended without proper completion
            if chunks_yielded == 0:
                # Empty stream: replay while the budget lasts. vLLM's generation
                # halt is transient per-request (the same payload succeeds on a
                # fresh route), and nothing has been emitted, so the replay is
                # duplication-free. Counted either way so /health shows whether
                # the healing actually works.
                if attempt < empty_stream_retries and not received_payload:
                    _TU_TELEMETRY.note_empty_stream_retry(request.model)
                    logger.info(
                        "[tu] empty stream (0 chunks) on %s — replaying on a fresh "
                        "connection (attempt %d/%d)",
                        request.model, attempt + 1, empty_stream_retries + 1,
                    )
                    log_raw_response(
                        provider=self._CREDGOO_SERVICE,
                        operation="chat.completions.stream",
                        raw_response={"error": "Empty stream - no chunks received (possible preemption)",
                                      "healing": {"action": "replay", "attempt": attempt + 1,
                                                  "budget": empty_stream_retries + 1}},
                        log_file=os.path.join(os.getcwd(), "logs", "tu_raw_chat.log"),
                    )
                    if not self._owns_client:
                        client = self._replace_pooled_client()
                    await asyncio.sleep(min(2.0 * (attempt + 1), 8.0))
                    continue
                if attempt > 0:
                    _TU_TELEMETRY.note_empty_stream_unhealed(request.model)
                    logger.warning(
                        "[tu] empty stream on %s persisted across %d attempts — "
                        "upstream is genuinely failing",
                        request.model, attempt + 1,
                    )
                log_raw_response(
                    provider=self._CREDGOO_SERVICE,
                    operation="chat.completions.stream",
                    raw_response={"error": "Empty stream - no chunks received (possible preemption)",
                                  "healing": {"action": "give_up", "attempts": attempt + 1,
                                              "budget": empty_stream_retries + 1}},
                    log_file=os.path.join(os.getcwd(), "logs", "tu_raw_chat.log"),
                )
                # Yield error response instead of raising - exception would be swallowed by StopAsyncIteration
                yield ChatCompletionResponse(
                    message=ChatMessage(role="assistant", content=""),
                    provider=self._CREDGOO_SERVICE,
                    model=request.model,
                    usage={},
                    raw_response={"error": "TU API returned empty stream - model may have preempted"},
                    finish_reason="error",
                    thinking=None
                )
                return  # Exit generator cleanly

            # Detect premature stream termination - stream had chunks but no finish_reason or [DONE]
            if not received_done and not received_finish_reason:
                log_raw_response(
                    provider=self._CREDGOO_SERVICE,
                    operation="chat.completions.stream",
                    raw_response={"error": f"Stream terminated prematurely - {chunks_yielded} chunks but no finish_reason or [DONE] (possible preemption)"},
                    log_file=os.path.join(os.getcwd(), "logs", "tu_raw_chat.log"),
                )
                # Yield error response instead of raising - exception would be swallowed by StopAsyncIteration
                yield ChatCompletionResponse(
                    message=ChatMessage(role="assistant", content=""),
                    provider=self._CREDGOO_SERVICE,
                    model=request.model,
                    usage={},
                    raw_response={"error": f"TU API stream terminated prematurely after {chunks_yielded} chunks - model may have preempted"},
                    finish_reason="error",
                    thinking=None
                )
                return  # Exit generator cleanly

            # Stream completed (finish_reason/[DONE]) but never carried
            # content, reasoning, or tool calls — TU's silent rate-limit shadow
            # (200, empty). Surface it as an error marker (same pattern as
            # preemption above) instead of an empty "success" the caller
            # would retry blindly.
            if not received_payload:
                # Completed stream, zero payload — the silent rate-limit shadow
                # (200, empty). Same healing shape as the 0-chunk case above:
                # replay while the budget lasts, then surface the error.
                if attempt < empty_stream_retries:
                    _TU_TELEMETRY.note_empty_stream_retry(request.model)
                    logger.info(
                        "[tu] stream completed with empty content on %s — replaying "
                        "on a fresh connection (attempt %d/%d)",
                        request.model, attempt + 1, empty_stream_retries + 1,
                    )
                    log_raw_response(
                        provider=self._CREDGOO_SERVICE,
                        operation="chat.completions.stream",
                        raw_response={"error": "Stream completed with empty content (suspected rate-limit shadow)",
                                      "healing": {"action": "replay", "attempt": attempt + 1,
                                                  "budget": empty_stream_retries + 1}},
                        log_file=os.path.join(os.getcwd(), "logs", "tu_raw_chat.log"),
                    )
                    if not self._owns_client:
                        client = self._replace_pooled_client()
                    await asyncio.sleep(min(2.0 * (attempt + 1), 8.0))
                    continue
                if attempt > 0:
                    _TU_TELEMETRY.note_empty_stream_unhealed(request.model)
                    logger.warning(
                        "[tu] empty content on %s persisted across %d attempts — "
                        "upstream is genuinely failing",
                        request.model, attempt + 1,
                    )
                log_raw_response(
                    provider=self._CREDGOO_SERVICE,
                    operation="chat.completions.stream",
                    raw_response={"error": "Stream completed with empty content (suspected rate-limit shadow)",
                                  "healing": {"action": "give_up", "attempts": attempt + 1,
                                              "budget": empty_stream_retries + 1}},
                    log_file=os.path.join(os.getcwd(), "logs", "tu_raw_chat.log"),
                )
                yield ChatCompletionResponse(
                    message=ChatMessage(role="assistant", content=""),
                    provider=self._CREDGOO_SERVICE,
                    model=request.model,
                    usage={},
                    raw_response={"error": "TU API stream completed with empty content (suspected rate-limit shadow)"},
                    finish_reason="error",
                    thinking=None
                )
                return  # Exit generator cleanly

            # Reached here with payload: if this attempt followed empty-stream
            # replays, the healing worked — record it so /health shows a rate.
            if attempt > 0 and received_payload:
                _TU_TELEMETRY.note_empty_stream_healed(request.model)
                logger.info(
                    "[tu] empty stream on %s healed on attempt %d — payload arrived",
                    request.model, attempt + 1,
                )

            return
        raise map_provider_error(
            self._CREDGOO_SERVICE,
            last_stall or Exception("TU stream exhausted retries"),
        )

    @classmethod
    def list_models(cls, api_key: str | None = None, **kwargs) -> list[ModelInfo]:
        """List available models for TU.
        
        Args:
            api_key: API key if needed for listing models.
            **kwargs: Additional parameters (e.g. base_url).
            
        Returns:
            list[str]: A list of model identifiers.
        """
        if not api_key:
            api_key = os.getenv("TU_API_KEY")
        
        if not api_key:
            try:
                from credgoo import get_api_key
                api_key = get_api_key(cls._CREDGOO_SERVICE)
            except (ImportError, Exception):
                pass
        
        if not api_key:
            return []
            
        base_url = kwargs.get("base_url") or cls._DEFAULT_BASE_URL
        
        try:
            import requests
            response = requests.get(
                f"{base_url}/models",
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=10
            )
            if response.status_code == 200:
                data = response.json()
                group_info = (
                    fetch_model_group_info(base_url, api_key)
                    if cls.MODEL_GROUP_INFO
                    else {}
                )
                results = []
                for model in data.get("data", []):
                    mid = model["id"]
                    m = ModelInfo(id=mid, owned_by=model.get("owned_by"), created=model.get("created"), access="granted", raw=model)
                    m.type = m.derive_type()
                    apply_model_info(m, group_info.get(mid))
                    results.append(m)
                return results
        except Exception:
            pass
            
        return []


class TUStagingProvider(TUProvider):
    """TU Staging provider — uses staging base URL and staging API key."""

    _CREDGOO_SERVICE = "tu-staging"
    _DEFAULT_BASE_URL = TU_STAGING_BASE_URL
