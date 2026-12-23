"""Generate models.json by calling list_models() on all installed providers."""

import json
import sys
import enum
import dataclasses
import os
import time
import fcntl
import tempfile
from uniinfer.core import ModelInfo
import logging
from datetime import datetime, timezone
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("generate_models")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "uniinfer" / "models" / "models.json"
MODELS_DEV_CACHE = PROJECT_ROOT / "scripts" / "_models_dev_cache.json"
MODELS_DEV_URL = "https://models.dev/api.json"
MODEL_HISTORY_PATH = PROJECT_ROOT / "uniinfer" / "models" / "_model_history.json"
SPEED_RESULTS_PATH = PROJECT_ROOT / "uniinfer" / "models" / "_speed_results.json"
PROBE_RESULTS_PATH = PROJECT_ROOT / "uniinfer" / "models" / "_probe_results.json"

UNIINFER_TO_MODELS_DEV = {
    "openai": "openai",
    "anthropic": "anthropic",
    "gemini": "google",
    "mistral": "mistral",
    "groq": "groq",
    "cohere": "cohere",
    "openrouter": "openrouter",
    "ollama": "ollama-cloud",
    "chutes": "chutes",
    "cloudflare": "cloudflare-ai-gateway",
    "minimax": "minimax",
    "upstage": "upstage",
    "stepfun": "stepfun",
    "moonshot": "moonshotai",
    "huggingface": "huggingface",
    "zai": "zai",
    "zai-code": "zai",
    "sambanova": "nova",
    "ngc": "nvidia",
}


def discover_providers():
    """Return list of (provider_id, provider_class, credgoo_service)."""
    from uniinfer import ProviderFactory, EmbeddingProviderFactory
    from uniinfer.core import TTSProvider, STTProvider
    from uniinfer.config.providers import PROVIDER_CONFIGS
    import uniinfer.providers as mod

    entries = []

    # Chat providers
    for name, cls in ProviderFactory._providers.items():
        svc = PROVIDER_CONFIGS.get(name, {}).get("credgoo_service", name)
        entries.append((name, cls, svc, "chat"))

    # Lazy-registered chat providers (e.g. gemini via the 'gemini' extra):
    # resolve them so the refresh sees them too. A missing extra or a broken
    # import just skips the provider (logged at fetch time).
    for name in sorted(ProviderFactory._lazy_providers):
        if name in ProviderFactory._providers:
            continue
        try:
            cls = ProviderFactory.get_provider_class(name)
        except Exception:
            continue
        svc = PROVIDER_CONFIGS.get(name, {}).get("credgoo_service", name)
        entries.append((name, cls, svc, "chat"))

    # Embedding providers
    for name, cls in EmbeddingProviderFactory._providers.items():
        svc = PROVIDER_CONFIGS.get(name, {}).get("credgoo_service", name)
        entries.append((name, cls, svc, "embed"))

    # TTS/STT providers — not in factories, scan module
    for attr_name in sorted(dir(mod)):
        cls = getattr(mod, attr_name, None)
        if cls is None or not isinstance(cls, type):
            continue
        if not issubclass(cls, (TTSProvider, STTProvider)):
            continue
        if cls in (TTSProvider, STTProvider):
            continue
        # Deduplicate (don't re-add if already in chat/embed factories)
        provider_id = getattr(
            cls,
            "PROVIDER_ID",
            attr_name.lower().replace("provider", "").replace("_", "-"),
        )
        existing_ids = {e[0] for e in entries}
        if provider_id in existing_ids:
            continue
        svc = PROVIDER_CONFIGS.get(provider_id, {}).get("credgoo_service", provider_id)
        kind = (
            "tts"
            if issubclass(cls, TTSProvider) and not issubclass(cls, STTProvider)
            else "stt"
        )
        entries.append((provider_id, cls, svc, kind))

    return entries


def _json_safe(obj):
    """Recursively coerce to JSON-serializable primitives.

    Provider list_models() can leak non-primitive objects into ModelInfo fields
    (e.g. the anthropic SDK's ThinkingCapability in capabilities.thinking). Left
    raw, such objects crash json.dump mid-stream and truncate the catalog.
    """
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(v) for v in obj]
    if dataclasses.is_dataclass(obj):
        return {
            f.name: _json_safe(getattr(obj, f.name)) for f in dataclasses.fields(obj)
        }
    # Pydantic / arbitrary objects: best-effort dict of public attrs, else str().
    attrs = {
        k: v for k, v in getattr(obj, "__dict__", {}).items() if not k.startswith("_")
    }
    if attrs:
        return {k: _json_safe(v) for k, v in attrs.items()}
    return str(obj)


def carry_forward_empty_providers(
    result: dict, existing_providers: dict, empty_providers: set
) -> int:
    """Keep last catalog entries for providers that came up empty this run.

    A transient provider failure (SDK exception caught to [], rate-limited
    empty list) must not drop the provider from the listing for 24h — same
    protection the --provider filter gives non-updated providers. Genuine
    model death decays via the history/stale system (last_seen, PRUNE_DAYS);
    this only prevents listing flap. Returns the number of carried entries.
    """
    carried = 0
    for pid, entry in existing_providers.items():
        if pid in empty_providers and pid not in result:
            result[pid] = entry
            carried += 1
    return carried


def model_info_to_dict(m, default_access: str = "") -> dict:
    """Serialize a ModelInfo to a JSON-safe dict."""
    d = {"id": m.id}
    for field in dataclasses.fields(m):
        val = getattr(m, field.name)
        if val is None or field.name == "id":
            continue
        if field.name == "raw":
            continue
        d[field.name] = _json_safe(val)
    # Access tier precedence: explicit model.access > cost-derived > provider
    # ACCESS_TIER default > "" (unknown).
    if not d.get("access"):
        d["access"] = m.derive_access() or default_access
    return d


def _provider_models_to_dicts(models, cls, provider_id: str) -> list[dict]:
    """Serialize list_models() output, skipping anything that is not a
    ModelInfo so one misbehaving provider can't kill the whole refresh."""
    out = []
    for m in models:
        if not hasattr(m, "id"):
            log.warning("  %s: list_models returned non-ModelInfo entry %r — skipped",
                        provider_id, m)
            continue
        out.append(model_info_to_dict(m, getattr(cls, "ACCESS_TIER", "")))
    return out


def fetch_provider_models(provider_id, cls, credgoo_service, kind):
    """Call list_models() on a provider, return list of dicts."""
    kwargs = {}
    try:
        from credgoo import get_api_key

        api_key = get_api_key(credgoo_service)
        kwargs["api_key"] = api_key
    except Exception:
        log.warning("  %s: no API key via credgoo '%s'", provider_id, credgoo_service)
        try:
            models = cls.list_models()
        except Exception as e:
            log.warning("  %s: failed without key: %s", provider_id, e)
            return []
        return _provider_models_to_dicts(models, cls, provider_id)

    # Provider-specific extra params for list_models (only infra params, not chat params)
    from uniinfer.config.providers import PROVIDER_CONFIGS

    extra = PROVIDER_CONFIGS.get(provider_id, {}).get("extra_params", {})
    list_models_params = {
        k: v for k, v in extra.items() if k in ("base_url", "account_id", "api_key")
    }
    kwargs.update(list_models_params)

    try:
        models = cls.list_models(**kwargs)
    except Exception as e:
        log.warning("  %s: list_models() failed: %s", provider_id, e)
        import traceback

        traceback.print_exc()
        return []

    return _provider_models_to_dicts(models, cls, provider_id)


def load_type_overrides() -> dict:
    """Load curated type overrides from type_overrides.json."""
    overrides_path = PROJECT_ROOT / "uniinfer" / "models" / "type_overrides.json"
    if not overrides_path.exists():
        return {}
    try:
        with open(overrides_path) as f:
            data = json.load(f)
        return data.get("models", {})
    except Exception:
        return {}


MODELS_DEV_TTL_SECONDS = 7 * 24 * 3600


def fetch_models_dev() -> dict:
    """Load models.dev data: fresh cache > refetch > stale cache > empty.

    The cache used to be write-once-forever: enrichment (pricing,
    context_window, modalities) silently froze at the first-ever fetch (prod
    was 4 months stale). Now the cache has a TTL — on refetch failure or a
    corrupt cache the stale copy is served (stale beats none, same pattern as
    the opencode docs tables). The write is atomic so a crash mid-write can
    never leave a truncated cache that bricks every future run.
    """
    data = None
    if MODELS_DEV_CACHE.exists():
        try:
            with open(MODELS_DEV_CACHE) as f:
                data = json.load(f)
        except Exception as e:
            log.warning("models.dev cache unreadable (ignored, refetching): %s", e)
            data = None

    age = None
    if data is not None and MODELS_DEV_CACHE.exists():
        age = time.time() - MODELS_DEV_CACHE.stat().st_mtime
    if data is not None and age is not None and age < MODELS_DEV_TTL_SECONDS:
        log.info("Using cached models.dev data")
        return data

    reason = f"stale ({age / 86400:.0f}d old)" if data is not None else "missing/unreadable"
    log.info("Fetching models.dev ... (cache %s)", reason)
    import urllib.request

    try:
        req = urllib.request.Request(
            MODELS_DEV_URL, headers={"User-Agent": "uniinfer-generate/1.0"}
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
        parsed = json.loads(raw)  # validate before replacing the good copy
        tmp = MODELS_DEV_CACHE.with_suffix(".json.tmp")
        tmp.write_bytes(raw)
        os.replace(tmp, MODELS_DEV_CACHE)
        return parsed
    except Exception as e:
        if data is not None:
            log.warning("models.dev fetch failed (%s); serving stale cache", e)
            return data
        log.warning(
            "models.dev fetch failed and no usable cache: %s — continuing "
            "without enrichment (live provider APIs carry the catalog)", e
        )
        return {}


import re


def _normalize_model_id(mid: str) -> str:
    """Strip date suffixes and prefixes for fuzzy matching.

    Examples:
        gpt-5.4-nano-2026-03-17 → gpt-5.4-nano
        step-2-16k-202411 → step-2-16k
        @cf/baai/bge-m3 → baai/bge-m3
    """
    # Strip @cf/ or workers-ai/@cf/ prefix
    mid = re.sub(r"^(?:workers-ai/)?@cf/", "", mid)
    # Strip date suffixes like -2026-03-17, -202411, -20250605
    mid = re.sub(r"-\d{4}(?:-\d{2}(?:-\d{2})?)?$", "", mid)
    return mid


def _build_dev_lookup(dev_models: dict) -> dict[str, dict]:
    """Build a lookup dict keyed by normalized model ID."""
    lookup = {}
    for mid, data in dev_models.items():
        norm = _normalize_model_id(mid)
        if norm not in lookup:
            lookup[norm] = data
    return lookup


PRUNE_DAYS = 90


def load_model_history() -> dict[str, dict]:
    """Load model history via the Catalog (owns _model_history.json).

    Thin wrapper kept so the generator can import it at module level without
    a circular dependency on proxy_services.
    """
    from uniinfer.proxy_services.models_registry import Catalog

    return Catalog().load_history()


def save_model_history(history: dict[str, dict]) -> None:
    from uniinfer.proxy_services.models_registry import Catalog

    Catalog().save_history(history)


def merge_speed_results(models: list[dict], provider_id: str) -> list[dict]:
    """Merge speed test results from _speed_results.json into model dicts."""
    if not SPEED_RESULTS_PATH.exists():
        return models
    with open(SPEED_RESULTS_PATH) as f:
        speed_data = json.load(f)
    if not speed_data:
        return models
    enriched = 0
    for m in models:
        key = f"{provider_id}/{m['id']}"
        if key in speed_data:
            sr = speed_data[key]
            m["speed"] = sr
            enriched += 1
    if enriched:
        log.info("  speed: merged results for %d/%d models", enriched, len(models))
    return models


def merge_probe_results(models: list[dict], provider_id: str) -> list[dict]:
    """Deprecated no-op: probe results are no longer merged into models.json.

    Kept (unused) for backward-compat with any external callers; the live probe
    data lives in _probe_results.json, read by the /capabilities dashboard.
    """
    return models


def _days_between(d1: str, d2: str) -> int:
    """Days between two YYYY-MM-DD strings."""
    from datetime import datetime

    a = datetime.strptime(d1, "%Y-%m-%d")
    b = datetime.strptime(d2, "%Y-%m-%d")
    return abs((a - b).days)


def update_model_history(
    history: dict[str, dict],
    current_providers: dict[str, dict],
    today: str,
) -> tuple[dict[str, dict], list[dict], list[dict]]:
    """Update history with current models.

    Returns (history, stale_models, pruned_models).

    - Models seen today: last_seen = today
    - New models: first_seen = last_seen = today
    - Models not seen today but seen before: last_seen unchanged (stale)
    - Models not seen for > PRUNE_DAYS: pruned (removed from history)
    """
    current_keys = set()
    for pid, pdata in current_providers.items():
        for m in pdata["models"]:
            key = f"{pid}/{m['id']}"
            current_keys.add(key)
            if key not in history:
                history[key] = {"first_seen": today, "last_seen": today}
            else:
                history[key]["last_seen"] = today

    stale = []
    pruned = []
    for key, entry in list(history.items()):
        if key not in current_keys:
            days_missing = _days_between(entry["last_seen"], today)
            pid, mid = key.split("/", 1)
            if days_missing >= PRUNE_DAYS:
                pruned.append(
                    {
                        "id": mid,
                        "provider": pid,
                        "first_seen": entry["first_seen"],
                        "last_seen": entry["last_seen"],
                        "days_missing": days_missing,
                    }
                )
                del history[key]
            else:
                stale.append(
                    {
                        "id": mid,
                        "provider": pid,
                        "first_seen": entry["first_seen"],
                        "last_seen": entry["last_seen"],
                        "days_missing": days_missing,
                    }
                )

    return history, stale, pruned


def merge_models_dev(
    models: list[dict], dev_provider: dict, type_overrides: dict = None
) -> list[dict]:
    """Enrich models with models.dev data.

    Priority: live API data wins over models.dev.
    models.dev fills: name, context_window, max_output, cost, modalities,
    capabilities, dimensions (for embed), release_date, knowledge_cutoff.

    Matching: exact ID first, then normalized (strip date suffixes, @cf/ prefix).
    """
    dev_models = dev_provider.get("models", {})
    dev_lookup = _build_dev_lookup(dev_models)
    enriched = 0
    fuzzy_matched = 0

    for m in models:
        dev = dev_models.get(m["id"])
        if not dev:
            norm = _normalize_model_id(m["id"])
            dev = dev_lookup.get(norm)
            if dev:
                fuzzy_matched += 1
        if not dev:
            continue

        if not m.get("name") and dev.get("name"):
            m["name"] = dev["name"]

        if not m.get("description") and dev.get("description"):
            m["description"] = dev["description"]

        if not m.get("context_window"):
            ctx = dev.get("limit", {}).get("context")
            if ctx and ctx > 0:
                m["context_window"] = ctx

        if not m.get("max_output"):
            out = dev.get("limit", {}).get("output")
            if out and out > 0:
                m["max_output"] = out

        if not m.get("cost") and dev.get("cost"):
            m["cost"] = dev["cost"]

        if not m.get("modalities") and dev.get("modalities"):
            m["modalities"] = dev["modalities"]

        dev_caps = {}
        for key in ("reasoning", "tool_call", "structured_output", "vision"):
            if dev.get(key) is not None:
                dev_caps[key] = dev[key]
        if isinstance(dev.get("reasoning_options"), list) and dev["reasoning_options"]:
            dev_caps["reasoning_options"] = list(dev["reasoning_options"])
        if dev_caps:
            existing = m.get("capabilities") or {}
            merged = {**dev_caps, **existing}
            m["capabilities"] = merged

        if m.get("type") == "embed" and not m.get("dimensions"):
            dim = dev.get("limit", {}).get("output")
            if dim and dim > 0:
                m["dimensions"] = dim
        # Also check type_overrides for embed detection
        if (
            not m.get("dimensions")
            and type_overrides
            and type_overrides.get(m["id"]) == "embed"
        ):
            dim = dev.get("limit", {}).get("output")
            if dim and dim > 0:
                m["dimensions"] = dim

        if dev.get("release_date"):
            m["release_date"] = dev["release_date"]
        if dev.get("knowledge"):
            m["knowledge_cutoff"] = dev["knowledge"]

        enriched += 1

    if enriched:
        log.info(
            "  models.dev: enriched %d/%d models (exact: %d, fuzzy: %d)",
            enriched,
            len(models),
            enriched - fuzzy_matched,
            fuzzy_matched,
        )
    return models


def probe_ollama_show_metadata(base_url, api_key, model_ids):
    """Probe Ollama /api/show for context_length and embedding_length.

    Returns dict mapping model_id -> {context_window, dimensions}.
    Only fills values that are missing (zero/None) from live API.
    """
    metadata = {}
    import requests

    show_url = base_url.rstrip("/") + "/api/show"
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    for mid in model_ids:
        try:
            resp = requests.post(
                show_url, json={"model": mid}, headers=headers, timeout=15
            )
            if resp.status_code != 200:
                log.debug("    %s: /api/show returned %d", mid, resp.status_code)
                continue
            mi = resp.json().get("model_info", {})
            if not mi:
                continue
            arch = mi.get("general.architecture", "")
            ctx = mi.get(f"{arch}.context_length") or mi.get("general.context_length")
            dims = mi.get(f"{arch}.embedding_length") or mi.get(
                "general.embedding_length"
            )
            entry = {}
            if ctx and ctx > 0:
                entry["context_window"] = ctx
            if dims and dims > 0:
                entry["dimensions"] = dims
            if entry:
                metadata[mid] = entry
                log.info(
                    "    %s: ctx=%s dims=%s",
                    mid,
                    entry.get("context_window", "-"),
                    entry.get("dimensions", "-"),
                )
        except Exception as e:
            log.debug("    %s: /api/show failed: %s", mid, e)

    return metadata


_run_lock_fd = None


def _acquire_run_lock() -> None:
    """Single-flight guard: only one generate_models.py may run at a time.

    Prevents the daily systemd timer and the proxy's on-demand refresh from
    overlapping. Each run peaks ~211 MiB; two concurrent runs on the 951 MiB
    amd box trigger swap thrash (load spike, SSH crawl). If the lock is already
    held, exit 0 immediately so the overlapping run is a harmless no-op.
    """
    global _run_lock_fd
    lock_path = os.path.join(tempfile.gettempdir(), "uniinfer_generate_models.lock")
    _run_lock_fd = open(lock_path, "w")
    try:
        fcntl.flock(_run_lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        log.info("generate_models.py already running (lock held); skipping refresh.")
        sys.exit(0)


def refresh_custom_aliases(only: set[str] | None = None) -> dict[str, int]:
    """Refetch every custom (non-builtin) instance that declares its own base_url.

    Until 2026-12-09 the daily sweep only carried custom-alias entries over from the
    previous catalog and left them to the lazy /v1/models/{alias} route — ubu sat 14
    days stale until a client happened to call that route. This runs the SAME code
    path as the lazy refresh (list_models_for_provider → Catalog.upsert_provider), so
    first_seen/last_seen and the history bookkeeping are identical for both.

    Keys come from credgoo like the built-in sweep's (get_api_key(credgoo_service)),
    passed as the instance's provider key. A dead fleet member is logged and skipped —
    its carried-over catalog entry stays; the sweep never aborts on it.

    Addressing aliases of a provider class whose list_models takes no base_url
    (CloudflareProvider: clef, cfrun — they route one model each, they never list)
    are carried over as before, one info line each.

    Returns {alias: model_count} for every instance that answered.
    """
    import inspect

    from uniinfer import ProviderFactory
    from uniinfer.config.instances import get_instances
    from uniinfer.provider_access import list_models_for_provider

    def lists_via_base_url(cls) -> bool:
        try:
            params = inspect.signature(cls.list_models).parameters
        except (TypeError, ValueError):
            return False
        return "base_url" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())

    counts: dict[str, int] = {}
    for alias, spec in sorted(get_instances().items()):
        if spec.is_builtin or not spec.base_url or not spec.enabled:
            continue
        if only and alias not in only:
            continue
        if not lists_via_base_url(ProviderFactory.get_provider_class(spec.provider)):
            log.info("  %-20s custom   carried over ('%s' lists not via base_url)", alias, spec.provider)
            continue
        api_key = ""
        if spec.requires_api_key:
            try:
                from credgoo import get_api_key

                api_key = get_api_key(spec.credgoo_service or alias) or ""
            except Exception as e:  # noqa: BLE001 — credgoo outage: skip this member, keep sweeping
                log.warning("  %s: credgoo '%s' failed: %s", alias, spec.credgoo_service or alias, e)
                continue
            if not api_key:
                log.warning("  %s: no API key via credgoo '%s'", alias, spec.credgoo_service or alias)
                continue
        try:
            models_list = list_models_for_provider(alias, api_key)
        except Exception as e:  # noqa: BLE001 — one dead fleet member must not abort the sweep
            log.warning("  %-20s custom   refetch failed: %s", alias, e)
            continue
        counts[alias] = len(models_list)
        log.info("  %-20s custom   %6d  (refetched)", alias, len(models_list))
    return counts


def main():
    _acquire_run_lock()
    import argparse
    ap = argparse.ArgumentParser(
        description="Regeneriert den Modelle-Katalog (models.json).")
    ap.add_argument(
        "--provider", action="append", metavar="ID",
        help="Nur diese Provider aktualisieren (wiederholbar, z.B. --provider groq "
             "--provider gemini). Alle übrigen Katalog-Einträge bleiben "
             "unangetastet erhalten.")
    ap.add_argument(
        "--softprobe", action="store_true",
        help="NUR auf Wunsch: nach dem Katalog-Refresh zusätzlich den Capability-"
             "Softprobe laufen lassen (Metadaten lokal; mit UNIINFER_EMPIRICAL_TOOLS "
             "(Default an) zusätzlich EIN Verify-Request pro stalem freien "
             "Chat-Modell — dauert Minuten). Der Daily-Timer läuft OHNE diesen "
             "Flag und bleibt schnell: nur die /models-Endpoints.")
    args = ap.parse_args()
    only = {p.lower() for p in args.provider} if args.provider else None

    log.info("Discovering providers...")
    providers = discover_providers()
    if only:
        providers = [p for p in providers if p[0] in only]
        unknown = only - {p[0] for p in providers}
        if unknown:
            log.warning("Unbekannte Provider im Filter ignoriert: %s",
                        ", ".join(sorted(unknown)))
        if not providers:
            log.error("Keiner der gefilterten Provider ist bekannt — Abbruch.")
            sys.exit(1)
        log.info("Provider-Filter aktiv: %s", ", ".join(sorted(only)))
    log.info("Found %d providers\n", len(providers))

    type_overrides = load_type_overrides()
    log.info("Loaded %d type overrides", len(type_overrides))

    models_dev = fetch_models_dev()
    dev_providers_used = set()

    model_history = load_model_history()
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    new_models_count = 0

    result = {}
    empty_providers: set[str] = set()
    total_models = 0

    for provider_id, cls, credgoo_service, kind in providers:
        log.info("Fetching %s (%s) ...", provider_id, kind)
        # One misbehaving provider (dead endpoint, malformed payload, …) must
        # never abort the whole refresh — log and continue with the rest.
        try:
            models = fetch_provider_models(provider_id, cls, credgoo_service, kind)
        except Exception as e:
            log.warning("  %s: fetch crashed, skipped: %s", provider_id, e)
            models = []
        if models:
            # Apply type overrides (always wins), then derive_type as fallback
            for m in models:
                mid = m["id"]
                if mid in type_overrides:
                    m["type"] = type_overrides[mid]
                elif m.get("type", "chat") == "chat":
                    mi = ModelInfo(id=mid, modalities=m.get("modalities"))
                    derived = mi.derive_type()
                    if derived != "chat":
                        m["type"] = derived

            # Merge models.dev enrichment
            dev_pid = UNIINFER_TO_MODELS_DEV.get(provider_id)
            if dev_pid and dev_pid in models_dev:
                models = merge_models_dev(
                    models, models_dev[dev_pid], type_overrides=type_overrides
                )
                dev_providers_used.add(dev_pid)
                # Re-run derive_type for models still at 'chat' now that
                # models.dev may have supplied modalities.
                for m in models:
                    mid = m["id"]
                    if mid not in type_overrides and m.get("type", "chat") == "chat":
                        mi = ModelInfo(id=mid, modalities=m.get("modalities"))
                        derived = mi.derive_type()
                        if derived != "chat":
                            m["type"] = derived

            # Probe Ollama embed models via /api/show for ctx + dims
            embed_ids = [m["id"] for m in models if m.get("type") == "embed"]
            if embed_ids and provider_id == "ollama":
                from uniinfer.config.providers import PROVIDER_CONFIGS

                ollama_base = (
                    PROVIDER_CONFIGS.get("ollama", {})
                    .get("extra_params", {})
                    .get("base_url")
                )
                ollama_key = None
                try:
                    from credgoo import get_api_key

                    ollama_key = get_api_key(credgoo_service)
                except Exception:
                    pass
                if ollama_base:
                    meta = probe_ollama_show_metadata(
                        ollama_base, ollama_key, embed_ids
                    )
                    for m in models:
                        if m["id"] in meta:
                            entry = meta[m["id"]]
                            if (
                                not m.get("context_window")
                                and "context_window" in entry
                            ):
                                m["context_window"] = entry["context_window"]
                            if not m.get("dimensions") and "dimensions" in entry:
                                m["dimensions"] = entry["dimensions"]

            # Merge speed test results
            models = merge_speed_results(models, provider_id)
            # NOTE: capability-probe results are NOT merged into models.json —
            # they live in _probe_results.json (read by the /capabilities
            # dashboard). models.json stays lean; the per-model `probed` field
            # was 57% of the file and never consumed.

            if provider_id in result:
                # Merge models from a second factory (e.g. embed) for the same provider.
                # Deduplicate by model ID, preferring the first (chat) entry.
                existing_ids = {m["id"] for m in result[provider_id]["models"]}
                added = 0
                for m in models:
                    if m["id"] not in existing_ids:
                        result[provider_id]["models"].append(m)
                        existing_ids.add(m["id"])
                        added += 1
                total_models += added
                log.info(
                    "  → merged %d new models (total %d)",
                    added,
                    len(result[provider_id]["models"]),
                )
            else:
                result[provider_id] = {
                    "provider_class": cls.__name__,
                    "kind": kind,
                    "models": models,
                }
                total_models += len(models)
                log.info("  → %d models", len(models))
        else:
            log.info("  → 0 models (skipped)")
            empty_providers.add(provider_id)

    # Track first_seen / last_seen, detect stale and pruned models
    model_history, stale_models, pruned_models = update_model_history(
        model_history, result, today
    )

    # Apply first_seen + last_seen to all models
    for pid, pdata in result.items():
        for m in pdata["models"]:
            key = f"{pid}/{m['id']}"
            entry = model_history.get(key)
            if entry:
                m["first_seen"] = entry["first_seen"]
                m["last_seen"] = entry["last_seen"]
            else:
                m["first_seen"] = today
                m["last_seen"] = today

    # Check for newly seen models
    new_models = [
        k
        for k in {
            f"{pid}/{m['id']}" for pid, pd in result.items() for m in pd["models"]
        }
        if model_history[k]["first_seen"] == today
    ]
    new_models_count = len(new_models)
    if new_models:
        log.info("\nNew models (%d):", new_models_count)
        for k in sorted(new_models)[:20]:
            log.info("  + %s", k)
        if new_models_count > 20:
            log.info("  ... and %d more", new_models_count - 20)

    # Report stale models (missing from provider but within prune window)
    if stale_models:
        log.info(
            "\nStale models (%d, will be pruned after %d days):",
            len(stale_models),
            PRUNE_DAYS,
        )
        for sm in sorted(stale_models, key=lambda x: -x["days_missing"])[:20]:
            log.info(
                "  ~ %s/%s (last_seen: %s, %d days ago)",
                sm["provider"],
                sm["id"],
                sm["last_seen"],
                sm["days_missing"],
            )
        if len(stale_models) > 20:
            log.info("  ... and %d more", len(stale_models) - 20)

    # Report pruned models (gone for > PRUNE_DAYS, removed from history)
    if pruned_models:
        log.info("\nPruned models (%d, removed from catalog):", len(pruned_models))
        for pm in pruned_models[:20]:
            log.info(
                "  x %s/%s (last_seen: %s, %d days ago)",
                pm["provider"],
                pm["id"],
                pm["last_seen"],
                pm["days_missing"],
            )
        if len(pruned_models) > 20:
            log.info("  ... and %d more", len(pruned_models) - 20)

    # Write stale models list (for /v1/models/stale endpoint)
    stale_output_path = PROJECT_ROOT / "uniinfer" / "models" / "_stale_models.json"
    _stale_tmp = stale_output_path.with_suffix(".json.tmp")
    _stale_tmp.write_text(json.dumps(stale_models, indent=2, ensure_ascii=False))
    os.replace(_stale_tmp, stale_output_path)

    save_model_history(model_history)
    log.info("Saved model history (%d entries)", len(model_history))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Preserve custom-alias (fleet) catalog entries across the daily rebuild —
    # they're refreshed lazily via /v1/models/{alias}, not by this built-in sweep.
    # Without this, generate_models.py would wipe every fleet member's models
    # from the catalog once a day.
    try:
        from uniinfer.config.instances import get_instances, merge_custom_aliases

        existing_providers = {}
        if OUTPUT_PATH.exists():
            try:
                existing_providers = json.loads(OUTPUT_PATH.read_text()).get("providers", {})
            except Exception:
                existing_providers = {}
        before = len(result)
        result = merge_custom_aliases(result, existing_providers, get_instances())
        preserved = len(result) - before
        if preserved:
            log.info("Preserved %d custom-alias catalog entries", preserved)
        # Gefilterter Lauf: die Katalog-Einträge aller NICHT aktualisierten
        # Provider unverändert übernehmen, statt sie zu verwerfen.
        if only:
            for pid, entry in existing_providers.items():
                if pid not in only:
                    result.setdefault(pid, entry)
        # Voll-Run: Provider mit transientem Ausfall (leerer Fetch) aus dem
        # bestehenden Katalog übernehmen statt für 24h aus dem Listing zu
        # werfen — Listing-Flap-Schutz, symmetrisch zum --provider-Fall.
        elif empty_providers:
            carried = carry_forward_empty_providers(result, existing_providers, empty_providers)
            if carried:
                log.info(
                    "Carried %d empty-fetch providers from previous catalog: %s",
                    carried, ", ".join(sorted(empty_providers & set(existing_providers))),
                )
        total_models = sum(len(v.get("models", [])) for v in result.values())
    except Exception as e:
        log.warning("Could not preserve custom-alias entries: %s", e)

    output = {
        "_meta": {
            "version": "1.0.0",
            "generated": datetime.now(timezone.utc).isoformat(),
            "source": "live provider APIs + models.dev",
            "models_dev_providers": sorted(dev_providers_used),
            "total_models": total_models,
            "total_providers": len(result),
            "new_models": new_models_count,
            "stale_models": len(stale_models),
            "pruned_models": len(pruned_models),
            "prune_after_days": PRUNE_DAYS,
        },
        "providers": result,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Catalog.write_all handles the atomic tmp+rename AND the flock that
    # serializes against concurrent upsert_provider / backfill_fields.
    from uniinfer.proxy_services.models_registry import Catalog

    Catalog().write_all(output)

    log.info(
        "\nWrote %s (%d models across %d providers)",
        OUTPUT_PATH,
        total_models,
        len(result),
    )

    # Summary table
    log.info("\n{'Provider':<20} {'Kind':<8} {'Models':>6}")
    log.info("-" * 36)
    for pid, pdata in sorted(result.items()):
        log.info("%-20s %-8s %6d", pid, pdata["kind"], len(pdata["models"]))

    # Custom-alias (fleet) instances with their own endpoint: refetch them in this sweep
    # as well — carried-over entries alone age between lazy /v1/models/{alias} calls
    # (ubu: 14 days stale, 2026-12-09). Runs after write_all so the upsert is the final
    # state of models.json; a --provider run touches only the named aliases.
    refreshed = refresh_custom_aliases(only)
    if refreshed:
        log.info(
            "Refetched %d custom-alias instance(s): %s",
            len(refreshed),
            ", ".join(f"{a}={n}" for a, n in sorted(refreshed.items())),
        )

    # Capability softprobe — NUR auf Befehl (--softprobe): kostet Zeit (und
    # mit empirischen Verify Requests), gehört nicht in den täglichen
    # schnellen Katalog-Refresh. Metadaten kommen lokal aus dem Katalog, nur
    # Ollama /api/show geht ins Netz; UNIINFER_EMPIRICAL_TOOLS (Default an)
    # verifizert das tool_call-Bit empirisch — EIN kurzer Request pro stalem
    # freien Chat-Modell, Write-Back via model_overrides.json.
    if args.softprobe:
        try:
            import asyncio

            from uniinfer.capabilities import softprobe_catalog
            from uniinfer.config.providers import PROVIDER_CONFIGS as _PC

            try:
                from credgoo import get_api_key as _get_key

                _ollama_key = _get_key("ollama")
            except Exception:  # noqa: BLE001
                _ollama_key = None
            _ollama_url = _PC.get("ollama", {}).get("extra_params", {}).get("base_url")
            _interval = int(os.environ.get("UNIINFER_SOFTPROBE_INTERVAL_DAYS", "7"))
            _emp = os.environ.get("UNIINFER_EMPIRICAL_TOOLS", "1").strip().lower()
            _empirical = _emp not in ("0", "false", "no", "off")
            _emp_paid = _emp in ("paid", "all")
            log.info(
                "Softprobing catalog (0 tokens; reprobe interval %dd; empirical tool-verify %s%s)…",
                _interval,
                "on" if _empirical else "off",
                ", incl. paid" if _emp_paid else " (free only)",
            )
            _summ = asyncio.run(
                softprobe_catalog(
                    stale_days=_interval,
                    ollama_key=_ollama_key,
                    ollama_url=_ollama_url,
                    empirical_tools=_empirical,
                    empirical_include_paid=_emp_paid,
                )
            )
            log.info("Softprobe: %s", _summ)
        except Exception as e:  # noqa: BLE001
            log.warning("Softprobe step skipped: %s", e)


if __name__ == "__main__":
    main()
