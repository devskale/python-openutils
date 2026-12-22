"""Canonical model config — registry loading + resolution.

The deep module behind ``resolve_model``. Loads the shipped catalog
(``models.yml``, packaged) + the optional box overlay (``<box>/models.yml``,
gitignored, mtime-hot-reload), deep-merges them per the models.yml-hierarchy
contract (issue llminvoke-models-hierarchy; ADR 0004 amendment in progress),
filters DSGVO-incompatible backups, and returns a ``ResolvedConfig`` ready
for the retry/backup loop.

Precedence (high → low)::

    env (caller prefix)  >  box overlay (default/package/task)  >  catalog (default/package/task)

The overlay carries the box's CHOICE (base_url, bearer, model, task routing);
engineering sampling (temperature, max_tokens, backups, retry) lives in the
catalog — a true overlay may still override it deliberately (deep-merge).
(Legacy clients.yml support was REMOVED 2026-11-20, Issue
llminvoke-clients-yml-auslaufen — the WP4 transition ended.)

Merge semantics: dicts deep-merge (overlay wins), lists/scalars replace
wholesale. Only the ``default`` + ``packages`` subtrees merge — ``providers``
(picker list, overlay-only) and ``models`` (catalog-only) never mix.

This module is intentionally free of LLM-call logic — it only *resolves*. The
retry/backup loop lives in ``__init__.call_llm`` and consumes ``ResolvedConfig``.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover — pyyaml is a declared dep
    yaml = None

try:  # credgoo resolves `credgoo:<service>` bearer refs (a declared dep)
    from credgoo import get_api_key as _credgoo_get_api_key
except ImportError:  # pragma: no cover
    _credgoo_get_api_key = None

__all__ = [
    "ModelRef",
    "RetryPolicy",
    "DecisionPolicy",
    "ResolvedConfig",
    "resolve_model",
    "rollen",
    "resolve_decision_policy",
    "resolve_outage_policy",
    "get_model_info",
    "is_dsgvo_provider",
    "classify_error",
    "ALARM",
    "HINWEIS",
    "alarm_stufe",
]

_logger = logging.getLogger("llminvoke.config")

# ── paths ──────────────────────────────────────────────────────────────
_PACKAGE_DIR = Path(__file__).parent
_REGISTRY_PATH = _PACKAGE_DIR / "models.yml"

# ── caches ─────────────────────────────────────────────────────────────
_registry_cache: dict[str, Any] | None = None
_overlay_cache: dict[str, Any] | None = None
_overlay_mtime: float | None = None
_flotte_cache: tuple[Path, float, dict[str, Any]] | None = None
_ROLLEN_DATEI = "rollen.yml"  # Flottendatei der Rollen, neben dem echten Pfad des Box-Overlays (ADR 0024)


# ════════════════════════════════════════════════════════════════════════
# Data shapes
# ════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class ModelRef:
    """A provider@model pair — one slot in a resolution chain."""
    provider: str
    model: str

    def __str__(self) -> str:
        return f"{self.provider}@{self.model}"

    @classmethod
    def parse(cls, spec: str) -> "ModelRef":
        """Parse ``provider@model`` (model may itself contain ``@``)."""
        if "@" not in spec:
            raise ValueError(f"model spec must be 'provider@model', got: {spec!r}")
        provider, model = spec.split("@", 1)
        return cls(provider=provider.strip(), model=model.strip())


@dataclass(frozen=True)
class RetryPolicy:
    """How a single model is retried before escalating to the next backup."""
    attempts: int = 3
    backoff: str = "exponential"       # exponential | fixed
    base_delay: float = 2.0            # seconds
    max_delay: float = 30.0
    honor_retry_after: bool = True

    def delay_for(self, attempt: int, retry_after: float | None = None) -> float:
        """Compute the sleep before ``attempt`` (0-indexed). 0 = no wait."""
        if retry_after is not None and self.honor_retry_after:
            return min(retry_after, self.max_delay)
        if attempt <= 0:
            return 0.0
        if self.backoff == "exponential":
            return min(self.base_delay * (2 ** attempt), self.max_delay)
        return min(self.base_delay, self.max_delay)  # fixed


@dataclass(frozen=True)
class DecisionPolicy:
    """Takt und 429-Cooldown der Decisions (``default.decision`` in models.yml).

    Der Backoff des EINEN Aufrufs ist die RetryPolicy; hier steht, was ALLE
    Caller der Box teilen: der Mindestabstand und die Cooldown-Leiter.
    """
    min_interval: float = 0.25          # s — Mindestabstand zweier Decisions (Prozess und Box)
    jitter: float = 0.05                # s — zufälliger Zusatzabstand
    cooldowns: tuple[float, ...] = (4.0, 8.0, 16.0, 32.0, 60.0)  # s — je weitere 429 in Folge; letzter Wert = Deckel
    cooldown_reset_after: float = 60.0  # s — keine 429 so lange nach Cooldown-Ende → Leiter wieder vorn
    max_wait: float = 30.0              # s — Warte-Budget EINES Aufrufs (Takt, Cooldown, Backoff); dann rate_limited


@dataclass(frozen=True)
class OutagePolicy:
    """Wann und wie lange ein ausgefallenes Modell übersprungen wird (``default.outage`` in models.yml)."""
    after: int = 2                                           # Ausfälle in Folge, ab denen die ganze Box es überspringt
    pauses: tuple[float, ...] = (300.0, 900.0, 1800.0)       # s — je weiterer Ausfall nach Pausenende; letzter Wert = Deckel
    wait_max: float = 600.0                                  # s — so lange sitzt ein Hintergrundlauf einen Ausfall aus (ausfall.mit_ausdauer)
    wait_step: float = 20.0                                  # s — erste Pause (dann doppelt) und Takt, in dem er die Sperre liest


@dataclass(frozen=True)
class ProbePolicy:
    """Aktive Offline-Probe (``default.probe`` in models.yml, ADR 0024): je Box jedes Modell der Rollen und Pins."""
    timeout: float                   # s je Modell — wer länger schweigt, gilt als ausgefallen
    chat: str                        # Nachricht an Chat-Modelle
    entscheidung: dict               # {state, questions} an Entscheidungsmodelle (surface: systemone)
    verlauf_stunden: float           # so lange bleibt der Verlauf (Zeitdiagramm) je Box erhalten
    diagramm_stunden: float          # Zeitdiagramm: gezeigter Zeitraum
    diagramm_spalten: int            # Zeitdiagramm: Zeichen je Zeile


@dataclass(frozen=True)
class RepetitionPolicy:
    """Umgang mit Endlosschleifen (``default.repetition`` in models.yml)."""
    retry_temperature: float = 0.7   # Mindesttemperatur des nächsten Versuchs
    json_hint: str = ""              # Zusatz an Anfragen mit JSON-Vertrag (vermeidet Leerraum-Schleifen)


@dataclass(frozen=True)
class TurnPolicy:
    """Schrittbudget der Agenten (``default.turns`` in models.yml), siehe ``llminvoke.turns``."""
    start: int = 12       # freie Schritte; danach sagt das Modell, wie viele es noch braucht
    ceiling: int = 100    # Ende für jeden Lauf
    repeats: int = 3      # so oft derselbe Aufruf mit demselben Ergebnis = Endloslauf
    ask: str = ""         # Rückfrage nach den freien Schritten ({used}, {left})
    hint: str = ""        # Zusatz zum Ergebnis eines wiederholten Aufrufs


@dataclass(frozen=True)
class OvertakePolicy:
    """Stille Anfragen überholen (``default.overtake`` in models.yml), siehe ``llminvoke._overtake``."""
    providers: tuple[str, ...] = ()  # nur diese Anbieter
    after: float = 2.0               # s ohne erstes Zeichen, dann geht dieselbe Anfrage noch einmal los
    max_open: int = 3                # so viele höchstens zugleich


REPETITION_LOOP = "repetition_loop"  # Fehlercode des Gateways und Fehlerart hier


class RepetitionLoop(RuntimeError):
    """Das Modell wiederholte ein Muster endlos (z. B. Leerzeichen); das Gateway hat abgebrochen.

    Die Antwort ist unbrauchbar. ``retry_temperature``: Mindesttemperatur für den nächsten Versuch.
    """

    def __init__(self, model: str) -> None:
        super().__init__(f"{REPETITION_LOOP}: {model} wiederholte sich endlos, Antwort verworfen")
        self.retry_temperature = resolve_repetition_policy().retry_temperature


@dataclass
class ResolvedConfig:
    """Everything the retry/backup loop needs, DSGVO-filtered at resolve time.

    ``chain`` is ``[primary] + backups`` — already filtered so a DSGVO-bound
    client never has a non-DSGVO backup. The loop walks it in order.
    """
    primary: ModelRef
    backups: list[ModelRef] = field(default_factory=list)
    temperature: float = 0.7
    max_tokens: int = 4096
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    dsgvo_required: bool = False
    request_kwargs: dict = field(default_factory=dict)  # e.g. chat_template_kwargs
    # OpenAI-compatible endpoint (the gateway). None = use the provider's own endpoint.
    base_url: str | None = None
    # Lokaler OpenAI-kompatibler Server (z.B. vLLM auf der Box): model-id BARE
    # senden — das provider@model-format ist das UNII-GATEWAY-routing, ein lokaler
    # vllm kennt nur die nackte model-id (dgx 2026-09-22). clients.yml: bare_model: true
    bare_model: bool = False
    bearer: str | None = None          # resolved key (credgoo/env/inline), not the ref
    # Absicht der Aufgabe (off|minimal|low|…|on), wenn das Primärmodell seine Schalter im
    # Katalog trägt (`thinking_knobs`) — übersetzt wird JE GLIED im Aufruf
    # (:func:`thinking_kwargs`). None: kein Denken-Schalter oder schon Legacy-mapped
    # in ``request_kwargs``.
    thinking: str | None = None
    # Rolle, aus der die Kette stammt (ADR 0024); None = eigenes model/backups
    rolle: str | None = None
    # Absicht der Aufgabe für das Sampling: "praezise" wählt auf der Modellkarte das präzise Profil, wo der
    # Hersteller eines empfiehlt (Qwen mit Denken: 0.6 statt 1.0). None = das allgemeine Profil.
    stil: str | None = None
    # Der Aufruf hat die Temperatur ausdrücklich gesetzt: sie geht dem Profil der Modellkarte vor.
    temperatur_fest: bool = False

    @property
    def chain(self) -> list[ModelRef]:
        """Ordered: primary first, then backups."""
        return [self.primary, *self.backups]

    @property
    def provider(self) -> str:
        """Convenience — the primary provider (for create_provider)."""
        return self.primary.provider

    @property
    def model(self) -> str:
        """Convenience — the primary model."""
        return self.primary.model


# ════════════════════════════════════════════════════════════════════════
# Registry + clients loading
# ════════════════════════════════════════════════════════════════════════

def _load_registry() -> dict[str, Any]:
    """Load + cache the shipped models.yml (catalog + default profile)."""
    global _registry_cache
    if _registry_cache is not None:
        return _registry_cache
    if yaml is None:
        raise ImportError("pyyaml is required: uv add pyyaml")
    with open(_REGISTRY_PATH, encoding="utf-8") as f:
        _registry_cache = yaml.safe_load(f) or {}
    return _registry_cache


def _box_path() -> Path | None:
    """Locate the box overlay: ``KONTEXT_MODELS_YML`` or ``<data-dir>/models.yml``.

    The only overlay — legacy clients.yml support was REMOVED 2026-11-20
    (Issue llminvoke-clients-yml-auslaufen): the WP4 transition ended; every
    box carries a models.yml (versioniert: configs/box-models/<host>.yml).
    """
    explicit = os.environ.get("KONTEXT_MODELS_YML", "").strip()
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else None
    data_dir = os.environ.get("KONTEXT_DATA_DIR", "").strip()
    if data_dir:
        p = Path(data_dir) / "models.yml"
        if p.is_file():
            return p
    return None


def _load_overlay() -> dict[str, Any]:
    """Load + cache the box overlay, reloading on mtime change.

    The overlay is editable without redeploy — cheap stat per resolve, re-read
    on mtime change (unchanged behavior inherited from the clients.yml era).
    """
    global _overlay_cache, _overlay_mtime
    path = _box_path()
    if path is None:
        return {}
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return {}
    if _overlay_cache is not None and _overlay_mtime == mtime:
        return _overlay_cache
    if yaml is None:
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        _overlay_cache = cfg
        _overlay_mtime = mtime
    except (OSError, yaml.YAMLError) as exc:
        _logger.warning("Failed to load overlay (%s): %s", path, exc)
        _overlay_cache = {}
    return _overlay_cache


def reload_config() -> None:
    """Force a reload of registry, overlay and fleet-role caches."""
    global _registry_cache, _overlay_cache, _overlay_mtime, _flotte_cache
    _registry_cache = None
    _overlay_cache = None
    _overlay_mtime = None
    _flotte_cache = None


# ── Rollen (ADR 0024): ein Ort für den Modellwechsel ───────────────────

def _rollen_pfad() -> Path | None:
    """Die Flottendatei: ``KONTEXT_ROLLEN_YML`` oder ``rollen.yml`` neben dem echten Pfad des Box-Overlays
    (das Overlay ist ein Link auf ``configs/box-models/<box>.yml``, die Flottendatei liegt daneben)."""
    explicit = os.environ.get("KONTEXT_ROLLEN_YML", "").strip()
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else None
    box = _box_path()
    if box is None:
        return None
    p = box.resolve().parent / _ROLLEN_DATEI
    return p if p.is_file() else None


def _load_flotte() -> dict[str, Any]:
    """Flottendatei laden, bei mtime-Änderung neu — wirkt ohne Deploy und ohne Restart."""
    global _flotte_cache
    path = _rollen_pfad()
    if path is None or yaml is None:
        return {}
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return {}
    if _flotte_cache is not None and _flotte_cache[0] == path and _flotte_cache[1] == mtime:
        return _flotte_cache[2]
    try:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError) as exc:
        _logger.warning("Failed to load fleet roles (%s): %s", path, exc)
        data = {}
    _flotte_cache = (path, mtime, data if isinstance(data, dict) else {})
    return _flotte_cache[2]


def rollen() -> dict[str, list[str]]:
    """Rollentabelle ``{rolle: [erstes, ersatz, …]}``: Katalog ← Flottendatei ← Box-Overlay,
    je Rolle ersetzt die spätere Schicht die ganze Liste."""
    out: dict[str, list[str]] = {}
    for quelle in (_load_registry(), _load_flotte(), _load_overlay()):
        for name, kette in ((quelle or {}).get("rollen") or {}).items():
            out[str(name)] = [str(m) for m in (kette or [])]
    return out


def _ebene(out: dict[str, Any], schicht: dict[str, Any]) -> None:
    """Eine Schicht auflegen. Eine ``rolle`` verdrängt ``model``/``backups`` der Schichten darunter;
    ein späteres ``model`` gewinnt über die Rolle, die dann nur noch den Ersatz liefert (``_rolle_aufloesen``)."""
    if "rolle" in schicht:
        out.pop("model", None)
        out.pop("backups", None)
    out.update(schicht)


def _rolle_aufloesen(eff: dict[str, Any]) -> str | None:
    """``rolle`` → ``model`` + ``backups`` aus der Rollentabelle; unbekannte Rolle = Config-Fehler, laut.

    Steht nach der Rolle noch ein ``model`` (eine spätere Schicht nennt ein eigenes), gewinnt es; ohne
    eigenes ``backups`` liefert die Rolle den Ersatz — so behält auch ein abweichendes Modell eine Kette.
    Rückgabe: die Rolle, wenn die Kette ganz aus ihr stammt."""
    rolle = eff.get("rolle")
    if not rolle:
        return None
    tabelle = rollen()
    kette = tabelle.get(str(rolle))
    if not kette:
        raise ValueError(
            f"resolve_model: Rolle {rolle!r} hat keine Kette (bekannt: {', '.join(sorted(tabelle)) or '–'}) — "
            "rollen: im Katalog, in configs/box-models/rollen.yml oder im Box-Overlay ergänzen"
        )
    if eff.get("model"):
        if "backups" not in eff:
            eff["backups"] = [m for m in kette if m != eff["model"]]
        return None
    eigene_backups = "backups" in eff  # eine spätere Schicht nennt nur den Ersatz
    eff["model"] = kette[0]
    if not eigene_backups:
        eff["backups"] = kette[1:]
        return str(rolle)
    return None


# ── catalog queries ────────────────────────────────────────────────────

def get_model_info(spec: str) -> dict[str, Any]:
    """Look up a model's metadata from the catalog (context_window, etc.).

    ``spec`` is ``provider@model``. Returns ``{}`` if unknown (best-effort —
    callers fall back to conservative defaults).
    """
    models = _load_registry().get("models", {})
    # try exact key, then the model-only suffix
    if spec in models:
        return models[spec]
    if "@" in spec:
        _, model = spec.split("@", 1)
        return models.get(model, {})
    return {}


def is_dsgvo_provider(provider: str) -> bool:
    """Whether a provider is DSGVO-approved (from the registry)."""
    providers = _load_registry().get("providers", {})
    return bool(providers.get(provider, {}).get("dsgvo", False))


# ════════════════════════════════════════════════════════════════════════
# Resolution
# ════════════════════════════════════════════════════════════════════════

def _parse_retry(raw: dict | None, fallback: RetryPolicy) -> RetryPolicy:
    """Build a RetryPolicy from a config dict, inheriting unset fields."""
    if not raw:
        return fallback
    return RetryPolicy(
        attempts=int(raw.get("attempts", fallback.attempts)),
        backoff=str(raw.get("backoff", fallback.backoff)),
        base_delay=float(raw.get("base_delay", fallback.base_delay)),
        max_delay=float(raw.get("max_delay", fallback.max_delay)),
        honor_retry_after=bool(raw.get("honor_retry_after", fallback.honor_retry_after)),
    )


def _parse_outage(raw: Any) -> OutagePolicy:
    """``default.outage`` → OutagePolicy. Fehlt der Abschnitt: Defaults; fehlerhafte Werte LAUT melden."""
    if raw is None:
        return OutagePolicy()
    try:
        wait = raw.get("wait") or {}
        policy = OutagePolicy(after=int(raw.get("after", OutagePolicy.after)),
                              pauses=tuple(float(p) for p in raw.get("pauses", OutagePolicy.pauses)),
                              wait_max=float(wait.get("max", OutagePolicy.wait_max)),
                              wait_step=float(wait.get("step", OutagePolicy.wait_step)))
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"models.yml: default.outage unlesbar: {exc}") from exc
    if policy.after < 1 or not policy.pauses or min(policy.pauses) <= 0:
        raise ValueError("models.yml: default.outage — after ≥ 1, pauses nicht leer und jede > 0")
    if policy.wait_max < 0 or policy.wait_step <= 0:
        raise ValueError("models.yml: default.outage.wait — max ≥ 0, step > 0")
    return policy


def _parse_decision(raw: Any) -> DecisionPolicy:
    """``default.decision`` → DecisionPolicy. Fehlt der Abschnitt: Defaults.

    Fehlerhafte Werte werden LAUT gemeldet — ein Takt mit Tippfehler darf
    nicht still auf Defaults weiterlaufen.
    """
    if raw is None:
        return DecisionPolicy()
    if not isinstance(raw, dict):
        raise ValueError(f"models.yml: default.decision muss ein Mapping sein (ist {type(raw).__name__})")
    try:
        cooldowns = tuple(float(c) for c in raw.get("cooldowns", DecisionPolicy.cooldowns))
        policy = DecisionPolicy(
            min_interval=float(raw.get("min_interval", DecisionPolicy.min_interval)),
            jitter=float(raw.get("jitter", DecisionPolicy.jitter)),
            cooldowns=cooldowns,
            cooldown_reset_after=float(raw.get("cooldown_reset_after", DecisionPolicy.cooldown_reset_after)),
            max_wait=float(raw.get("max_wait", DecisionPolicy.max_wait)),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"models.yml: default.decision unlesbar: {exc}") from exc
    if not cooldowns or any(c <= 0 for c in cooldowns):
        raise ValueError("models.yml: default.decision.cooldowns — nicht leer, jede Stufe > 0")
    if min(policy.min_interval, policy.jitter, policy.cooldown_reset_after, policy.max_wait) < 0:
        raise ValueError("models.yml: default.decision — keine negativen Werte")
    return policy


def resolve_decision_policy() -> DecisionPolicy:
    """Takt + Cooldown der Decisions: ``default.decision`` aus der Registry, das Box-Overlay hat Vorrang."""
    catalog = _load_registry().get("default") or {}
    overlay = _load_overlay().get("default") or {}
    return _parse_decision(_deep_merge(catalog, overlay).get("decision"))


def resolve_outage_policy() -> OutagePolicy:
    """Pausen ausgefallener Modelle: ``default.outage`` aus der Registry, das Box-Overlay hat Vorrang."""
    catalog = _load_registry().get("default") or {}
    overlay = _load_overlay().get("default") or {}
    return _parse_outage(_deep_merge(catalog, overlay).get("outage"))


def resolve_probe_policy() -> ProbePolicy:
    """Aktive Offline-Probe: ``default.probe`` aus der Registry, das Box-Overlay hat Vorrang; unvollständig = laut."""
    catalog = _load_registry().get("default") or {}
    overlay = _load_overlay().get("default") or {}
    raw = _deep_merge(catalog, overlay).get("probe") or {}
    try:
        policy = ProbePolicy(timeout=float(raw["timeout"]), chat=str(raw["chat"]),
                             entscheidung=dict(raw["entscheidung"]),
                             verlauf_stunden=float(raw["verlauf_stunden"]),
                             diagramm_stunden=float(raw["diagramm"]["stunden"]),
                             diagramm_spalten=int(raw["diagramm"]["spalten"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"models.yml: default.probe unvollständig ({exc}) — timeout, chat, entscheidung, "
                         "verlauf_stunden, diagramm.stunden, diagramm.spalten") from exc
    if policy.timeout <= 0 or policy.diagramm_spalten <= 0 or not {"state", "questions"} <= set(policy.entscheidung):
        raise ValueError("models.yml: default.probe — timeout > 0, entscheidung mit state und questions")
    return policy


def resolve_repetition_policy() -> RepetitionPolicy:
    """Umgang mit Endlosschleifen: ``default.repetition`` aus der Registry, das Box-Overlay hat Vorrang."""
    catalog = _load_registry().get("default") or {}
    overlay = _load_overlay().get("default") or {}
    return RepetitionPolicy(**(_deep_merge(catalog, overlay).get("repetition") or {}))


def resolve_turn_policy() -> TurnPolicy:
    """Schrittbudget der Agenten: ``default.turns`` aus der Registry, das Box-Overlay hat Vorrang."""
    catalog = _load_registry().get("default") or {}
    overlay = _load_overlay().get("default") or {}
    policy = TurnPolicy(**(_deep_merge(catalog, overlay).get("turns") or {}))
    if not 1 <= policy.start <= policy.ceiling or policy.repeats < 2:
        raise ValueError("models.yml: default.turns — 1 ≤ start ≤ ceiling, repeats ≥ 2")
    return policy


def resolve_overtake_policy() -> OvertakePolicy:
    """Überholen stiller Anfragen: ``default.overtake`` aus der Registry, das Box-Overlay hat Vorrang."""
    catalog = _load_registry().get("default") or {}
    overlay = _load_overlay().get("default") or {}
    policy = OvertakePolicy(**(_deep_merge(catalog, overlay).get("overtake") or {}))
    if policy.after <= 0 or policy.max_open < 1:
        raise ValueError("models.yml: default.overtake — after > 0, max_open ≥ 1")
    return policy


def _filter_dsgvo(refs: list[ModelRef], dsgvo_required: bool) -> list[ModelRef]:
    """Drop non-DSGVO providers when the client is DSGVO-bound."""
    if not dsgvo_required:
        return refs
    kept = [r for r in refs if is_dsgvo_provider(r.provider)]
    if len(kept) < len(refs):
        dropped = [str(r) for r in refs if r not in kept]
        _logger.info("DSGVO filter dropped non-DSGVO backups: %s", ", ".join(dropped))
    return kept


# bearer ref forms: credgoo:<service> | ${ENV}/$ENV | inline string
_ENV_REF_RE = re.compile(r"^\$\{?([A-Z_][A-Z0-9_]*)\}?$")


# Standard-Gateway: löst provider@model auf (hab→dgx-vLLM, tu→Aqueduct) — Instanz-
# Aliase, die die lokale ProviderFactory nicht kennt, werden so von JEDE Box aus
# streambar (Vorfall 2026-11-20: Primary hab@ verbrannte überall mit "not
# registered", jeder Call lief still aufs Backup tu@; bearer via credgoo
# Service "uniinfer"). Explizite base_url (models.yml/clients.yml/env) gewinnt.
DEFAULT_GATEWAY_URL = "https://uniinfer.skale.dev/v1"
_GATEWAY_BEARER_SERVICE = "uniinfer"


def _gateway_default_bearer() -> str | None:
    """Gateway-Token via credgoo (Service uniinfer) — gecacht, fail-open None."""
    if not _credgoo_get_api_key:
        return None
    try:
        return _credgoo_get_api_key(_GATEWAY_BEARER_SERVICE) or None
    except Exception:
        return None


def _resolve_bearer(ref: str | None) -> str | None:
    """Resolve a bearer ref to the actual key: credgoo:svc / ${ENV} / inline.

    None/empty → None. credgoo caches lookups internally. A `credgoo:` ref when
    credgoo isn't installed, or a missing key, raises (fail loud — no silent
    anonymous calls).
    """
    if not ref:
        return None
    ref = ref.strip()
    if ref.startswith("credgoo:"):
        svc = ref[len("credgoo:"):].strip()
        if not _credgoo_get_api_key:
            raise RuntimeError(f"bearer ref {ref!r} needs credgoo, which isn't installed")
        key = _credgoo_get_api_key(svc)
        if not key:
            raise RuntimeError(f"credgoo returned no key for service {svc!r}")
        return key
    m = _ENV_REF_RE.match(ref)
    if m:
        return os.environ.get(m.group(1))
    return ref  # inline literal


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Merge overlay into base: dicts merge recursively (overlay wins),
    lists and scalars replace wholesale — a backup chain is replaced, never
    concatenated (contract: issue llminvoke-models-hierarchy)."""
    out = dict(base)
    for k, v in overlay.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


# ── Denken: die Aufgabe nennt die Absicht, das Modell kennt seinen Schalter ──
# Der Schalter gehört zum Chat-Template, nicht zur Aufgabe (pi-ai löst es genauso:
# `thinkingFormat` + `thinkingLevelMap` je Modell in models.json). Gemessen 2026-12-03
# am TU-Gateway (denk-schalter-sonde, 66 Aufrufe):
#   Qwen3        `chat_template_kwargs.enable_thinking: false`         schaltet aus
#   DeepSeek-V4  `chat_template_kwargs.thinking: false`                schaltet aus (0 Denk-Tokens);
#                ohne Schalter oder nur `reasoning_effort` denkt es weiter (≥ 1.000 Tokens)
#   GLM-5.3      KEIN Ausschalter (`thinking` wird ignoriert); nur die Stufe wirkt:
#                low (36–125 Denk-Tokens) < high < max (lang). `enable_thinking: false`
#                dreht ins Gegenteil: 4 von 5 Aufrufe denken bis zur Token-Grenze.
# Das HF-Template von GLM-5.3 nimmt nur low/high, alles andere wird still zu max —
# deshalb werden Stufen hier explizit auf die bekannten des Modells abgebildet.
DENK_STUFEN = ("minimal", "low", "medium", "high", "xhigh", "max")


def normalize_thinking(value: Any) -> str | None:
    """`off|none|minimal|low|medium|high|xhigh|max|on` — YAML liest `off`/`on` als bool."""
    if value is None:
        return None
    if isinstance(value, bool):
        return "on" if value else "off"
    return str(value).strip().lower()


#: Profilnamen auf der Modellkarte (``sampling``): je Denk-Modus, optional mit Zusatz für präzise Aufgaben.
DENKEN, OHNE_DENKEN = "denken", "ohne_denken"
SAMPLING_FELDER = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty")


def denk_modus(ref: ModelRef, thinking: str | None, request_kwargs: dict | None) -> str:
    """Denkt dieses Glied bei dieser Anfrage? Die Absicht (``thinking``) oder der Schalter in den request_kwargs
    entscheidet; ein Modell ohne Ausschalter (``thinking_knobs.switch: null``, GLM) denkt auch bei „aus“ auf der
    niedrigsten Stufe. Ohne Absicht gilt der Server-Standard: ``thinking_default`` der Karte, sonst denkt, wer es
    kann (``supports_thinking``)."""
    kw = request_kwargs or {}
    ctk = kw.get("chat_template_kwargs") or {}
    aus = thinking in ("off", "none") or ctk.get("enable_thinking") is False or ctk.get("thinking") is False
    if aus:
        knobs = thinking_knobs_for(ref)
        return DENKEN if knobs is not None and knobs["switch"] is None else OHNE_DENKEN
    if thinking is not None or ctk.get("enable_thinking") is True:
        return DENKEN
    karte = (_load_registry().get("models") or {}).get(str(ref)) or {}
    if normalize_thinking(karte.get("thinking_default")) in ("off", "none"):
        return OHNE_DENKEN
    return DENKEN if karte.get("supports_thinking") else OHNE_DENKEN


def sampling_profil(ref: ModelRef, modus: str, stil: str | None = None) -> dict[str, Any] | None:
    """Das Sampling-Profil der Modellkarte (``sampling``) für Denk-Modus und Stil — die Empfehlung des Herstellers.
    ``<modus>_<stil>`` vor ``<modus>``; None, wenn die Karte für den Modus nichts empfiehlt."""
    profile = ((_load_registry().get("models") or {}).get(str(ref)) or {}).get("sampling") or {}
    for name in ([f"{modus}_{stil}"] if stil else []) + [modus]:
        if isinstance(profile.get(name), dict):
            return {k: v for k, v in profile[name].items() if k in SAMPLING_FELDER}
    return None


def thinking_knobs_for(ref: ModelRef) -> dict[str, Any] | None:
    """Katalog-Eintrag ``thinking_knobs`` eines Modells oder None (kein Wissen → Legacy-Pfad).

    ``switch``: Name des Ein/Ausschalters im Chat-Template (null = das Template kennt
    keinen); ``efforts``: die Stufen, die das Template kennt, aufsteigend.
    """
    k = ((_load_registry().get("models") or {}).get(str(ref)) or {}).get("thinking_knobs")
    if not k:
        return None
    switch = k.get("switch") or None
    efforts = sorted({e for e in (k.get("efforts") or []) if e in DENK_STUFEN}, key=DENK_STUFEN.index)
    return {"switch": switch, "efforts": efforts}


def thinking_kwargs(intent: str | None, knobs: dict[str, Any] | None) -> dict[str, Any]:
    """Übersetzt die Absicht in ``request_kwargs`` für EIN Modell.

    Ohne Modell-Wissen (``knobs`` None) gilt das bisherige Mapping für alle
    (aus → ``enable_thinking: false``; Stufe → ``reasoning_effort`` oben).
    Mit Tabelle: aus → der Schalter des Modells, oder — ohne Schalter — die niedrigste
    Stufe; Stufe → Schalter ein plus die nächsthöhere bekannte Stufe (nie still zu max).
    """
    if intent is None:
        return {}
    if knobs is None:
        if intent in ("off", "none"):
            return {"chat_template_kwargs": {"enable_thinking": False}}
        return {"reasoning_effort": intent} if intent in DENK_STUFEN else {}
    ctk: dict[str, Any] = {}
    if intent in ("off", "none"):
        if knobs["switch"]:
            return {"chat_template_kwargs": {knobs["switch"]: False}}
        intent = "minimal"  # kein Ausschalter: die niedrigste Stufe ist das Minimum
    if intent != "on":
        if knobs["efforts"]:
            i = DENK_STUFEN.index(intent) if intent in DENK_STUFEN else 0
            ctk["reasoning_effort"] = next(
                (e for e in knobs["efforts"] if DENK_STUFEN.index(e) >= i), knobs["efforts"][-1]
            )
        if knobs["switch"]:
            ctk[knobs["switch"]] = True
    return {"chat_template_kwargs": ctk} if ctk else {}


def catalog_thinking_violations(registry: dict[str, Any] | None = None) -> list[str]:
    """Aufgaben mit von Hand gesetztem ``enable_thinking``, obwohl ihr Modell einen
    anderen (oder keinen) Schalter trägt — die Verstoßform vom 2.12.2026: GLM +
    ``enable_thinking: false`` ließ das Modell in 4 von 5 Aufrufen lang denken.
    Aufgaben ohne Schalter-Wissen ihres Modells bleiben legitim (Legacy-Pfad)."""
    registry = registry if registry is not None else _load_registry()
    models = registry.get("models") or {}
    funde: list[str] = []
    for package, pkg in (registry.get("packages") or {}).items():
        for task, profil in ((pkg or {}).get("tasks") or {}).items():
            rolle = (registry.get("rollen") or {}).get(str(profil.get("rolle") or ""), [])
            modell = str(profil.get("model") or (rolle[0] if rolle else ""))
            knobs = (models.get(modell) or {}).get("thinking_knobs")
            if not modell or not knobs or knobs.get("switch") == "enable_thinking":
                continue  # Legacy-Pfad (kein Wissen) oder der Schalter passt
            schalter = knobs.get("switch")
            ctk = (profil.get("request_kwargs") or {}).get("chat_template_kwargs") or {}
            if "enable_thinking" in ctk:
                funde.append(
                    f"{package}.{task}: {modell} schaltet über {schalter or 'nur die Stufe'}, "
                    f"die Aufgabe schickt enable_thinking={ctk['enable_thinking']}"
                )
    return funde


def _chain(cfg: dict[str, Any], package: str | None, task: str | None) -> dict[str, Any]:
    """Flatten one file's default ← package ← task into a single dict
    (task most specific wins). The ``tasks`` container itself never leaks out."""
    out: dict[str, Any] = dict(cfg.get("default", {}))
    if package:
        pkg = cfg.get("packages", {}).get(package, {})
        _ebene(out, {k: v for k, v in pkg.items() if k != "tasks"})
        if task:
            _ebene(out, pkg.get("tasks", {}).get(task, {}) or {})
    return out


def _blanket_yields_to_catalog_pin(
    catalog_src: dict[str, Any],
    overlay_src: dict[str, Any],
    overlay: dict[str, Any],
    package: str | None,
    task: str | None,
) -> dict[str, Any]:
    """Ein Overlay-Blankett (nur ``default.model``) schlägt keinen Katalog-Pin.

    Owner 2026-11-02 („AAB → Großmodell, per Default einstellbar, OHNE
    overrides“), umgesetzt in 0.3.5 — damals nur für das Legacy-clients.yml;
    mit dessen Ende ging die Regel still verloren (2026-12-03 wiederhergestellt:
    der GLM-Pin für strukt2meta.kriterien wirkte auf keiner Box). Regel:

    - nennt der Katalog für Paket/Aufgabe ein Modell und das Overlay dort KEINS
      (weder ``packages.<p>.model`` noch ``tasks.<t>.model``), fallen das
      Blankett-``model`` und seine ``backups`` weg — Modell und Kette kommen
      aus dem Katalog; ``base_url``/``bearer`` bleiben Overlay-Domäne;
    - ein ausdrücklicher Overlay-Eintrag auf Paket-/Aufgabenebene gewinnt;
    - ``bare_model``-Overlays (eigener Einzelmodell-Endpoint, z. B. lokaler
      vLLM auf der dgx) behalten ihr Blankett: ein ``tu@…``-Pin ist dort nicht
      routbar.
    """
    if not package or not (overlay.get("model") or overlay.get("rolle")) or overlay.get("bare_model"):
        return overlay
    cat_pkg = (catalog_src.get("packages") or {}).get(package) or {}
    ov_pkg = (overlay_src.get("packages") or {}).get(package) or {}
    def pin(pkg: dict[str, Any]) -> bool:  # Modell oder Rolle auf Paket- bzw. Aufgabenebene (ADR 0024)
        t = ((pkg.get("tasks") or {}).get(task) or {}) if task else {}
        return any(k in pkg or k in t for k in ("model", "rolle"))

    if not pin(cat_pkg) or pin(ov_pkg):
        return overlay
    out = dict(overlay)
    out.pop("model", None)
    out.pop("rolle", None)
    out.pop("backups", None)  # Blankett-Ausweiche passt nicht zum Katalog-Pin
    return out


def resolve_model(
    package: str | None = None,
    client: str | None = None,
    task: str | None = None,
    env_prefix: str | None = None,
) -> ResolvedConfig:
    """Resolve the effective model config per the models.yml hierarchy.

    Layers (low → high): catalog (default/package/task) ← box overlay
    (default/package/task — the overlay beats the catalog at the same or a
    more specific level, deep-merged; an overlay BLANKET ``default.model``
    does not beat a catalog package/task pin, see
    ``_blanket_yields_to_catalog_pin``), then the caller's env prefix pins
    the primary on top.
    Team settings (DB) sit above the overlay in klark0's TS port; llminvoke
    itself sees files + env only.

    Args:
        package: package name (pdf2md, strukt2meta, ...) — applies package defaults.
        client: DEPRECATED — the per-client business layer (ADR 0004) died with
            the clients.yml; accepted for signature compatibility, ignored.
        task: task-type within a package (e.g. strukt2meta's ``kriterien``).

    Returns a DSGVO-filtered ``ResolvedConfig`` ready for the retry/backup loop.
    """
    catalog_src = _load_registry()
    overlay_src = _load_overlay() or {}
    catalog = _chain(catalog_src, package, task)
    overlay = _chain(overlay_src, package, task)
    # Overlays: Box-models.yml (voller Vorrang, WP4) oder deprecatete
    # clients.yml (bereits auf Endpoint-Domain reduziert — kann Routing
    # prinzipbedingt nicht mehr übersteuern). Modus-Defaults leben in der
    # Registry (User 2026-11-02), ein 0.3.5-Blankett-Sonderrecht gibt es
    # nicht mehr.
    overlay = _blanket_yields_to_catalog_pin(catalog_src, overlay_src, overlay, package, task)
    # eine Rolle im Overlay verdrängt model/backups des Katalogs (wie zwischen den Ebenen einer Datei)
    if "rolle" in overlay:
        catalog = {k: v for k, v in catalog.items() if k not in ("model", "backups")}
    eff = _deep_merge(catalog, overlay)
    rolle = _rolle_aufloesen(eff)

    # Owner 2026-11-16 („alles via config"): KEIN hartkodierter Code-Default
    # mehr — fehlt der model-Key in JEDER Config-Schicht (Registry default/
    # packages/tasks UND Box-Overlay), ist das ein Config-Fehler → fail loud.
    # Der frühere stille Fallback „tu@qwen-3.6-35b" verdeckte kaputte Configs.
    primary_spec = eff.get("model")
    if not primary_spec:
        raise ValueError(
            "resolve_model: kein model-Key in irgendeiner Config-Schicht "
            "(Registry models.yml default/packages/tasks, Box-Overlay via "
            "KONTEXT_MODELS_YML) — Code-Default bewusst entfernt (Owner "
            "2026-11-16). Config reparieren: default.model in models.yml setzen."
        )
    temperature = float(eff.get("temperature", 0.7))
    max_tokens = int(eff.get("max_tokens", 4096))
    retry = _parse_retry(eff.get("retry"), RetryPolicy())
    backups_raw: list[str] = list(eff.get("backups", []))
    dsgvo_required = bool(eff.get("dsgvo_required", False))

    # ── endpoint triple: env is the fallback, the overlay overrides ──
    base_url = eff.get("base_url") or (os.environ.get("OPENAI_BASE_URL", "").strip() or None)
    gateway_default = False
    if not base_url:
        # Standard-Routing über den uniinfer-Gateway (auflöst provider@model,
        # auch Alias-Instanzen wie hab). Ohne Default bleibt der Direkt-Pfad,
        # der für Factory-unbekannte Provider mit "not registered" stirbt.
        base_url = DEFAULT_GATEWAY_URL
        gateway_default = True
    bare_model = bool(eff.get("bare_model", False))
    bearer_ref: str | None = eff.get("bearer") or (
        os.environ.get("OPENAI_API_KEY", "").strip() or None
    )
    thinking = normalize_thinking(eff.get("thinking"))   # off|none|minimal|low|medium|high|xhigh|max|on
    task_kwargs: dict = dict(eff.get("request_kwargs") or {})
    stil = eff.get("stil") or None

    # ── build refs + DSGVO-filter backups ──
    primary = ModelRef.parse(primary_spec)
    backup_refs = [ModelRef.parse(s) for s in backups_raw]
    backup_refs = _filter_dsgvo(backup_refs, dsgvo_required)

    # ── env pin (highest): primary only — backups still flow from config so a
    # container pinning its primary doesn't lose fallback protection. ──
    if env_prefix:
        ep = os.environ.get(f"{env_prefix}_PROVIDER", "").strip()
        em = os.environ.get(f"{env_prefix}_MODEL", "").strip()
        if ep and em:
            primary = ModelRef(provider=ep, model=em)

    # ── GLOBAL process pin (2026-10-22, User: „Standard-Pfad-Steps auch fixen,
    #    smart und dauerhaft"): LLMINVOKE_PIN_PROVIDER + LLMINVOKE_PIN_MODEL
    #    pinnen den Primary für JEDE resolve_model-Auflösung dieses Prozesses —
    #    der eine Haken für Replay-/A-B-Läufe (CLI -m), statt je Callsite.
    #    Übersteuert auch env_prefix-Pins; Task-Profile (temperature,
    #    request_kwargs wie no-think) und Backups bleiben erhalten. ──
    gp = os.environ.get("LLMINVOKE_PIN_PROVIDER", "").strip()
    gm = os.environ.get("LLMINVOKE_PIN_MODEL", "").strip()
    if gp and gm:
        primary = ModelRef(provider=gp, model=gm)

    # ── `thinking` → der Schalter des Modells ──
    # Kennt das Primärmodell seine Schalter (Katalog `thinking_knobs`), bleibt die
    # Absicht in ``cfg.thinking`` stehen und wird JE Kettenglied im Aufruf
    # übersetzt (ein Backup mit anderem Template bekommt seinen eigenen Schalter).
    # Sonst das bisherige Mapping für alle Glieder: 'off'/'none' →
    # chat_template_kwargs.enable_thinking=false (TU-Modelle 400ten 2026-09-09 auf
    # reasoning_effort OBEN, der Template-Schalter ward gehorsam); Stufe →
    # reasoning_effort oben; 'on' = Server-Standard. 2026-12-03 (Owner: „minimales
    # Denken"): ein Schalter für alle Modelle war falsch — GLM drehte damit auf lang.
    je_glied = thinking is not None and thinking_knobs_for(primary) is not None
    if thinking is not None and not je_glied:
        if thinking in ("off", "none"):
            ctk = dict(task_kwargs.get("chat_template_kwargs") or {})
            ctk.setdefault("enable_thinking", False)
            task_kwargs["chat_template_kwargs"] = ctk
        elif thinking in DENK_STUFEN:
            task_kwargs["reasoning_effort"] = thinking

    bearer = _resolve_bearer(bearer_ref)
    if not bearer and gateway_default:
        bearer = _gateway_default_bearer()
    return ResolvedConfig(
        primary=primary,
        backups=backup_refs,
        temperature=temperature,
        max_tokens=max_tokens,
        retry=retry,
        dsgvo_required=dsgvo_required,
        request_kwargs=task_kwargs,
        base_url=base_url,
        bare_model=bare_model,
        bearer=bearer,
        thinking=thinking if je_glied else None,
        rolle=rolle,
        stil=stil,
    )


# ════════════════════════════════════════════════════════════════════════
# Error classification (for the retry loop)
# ════════════════════════════════════════════════════════════════════════

# Permanent errors escalate to the next backup immediately (no retry).
PERMANENT_ERRORS = frozenset({"auth_error", "context_window_exceeded", "not_found", "bad_request"})

_CONTEXT_KEYWORDS = (
    "context window",
    "context_length_exceeded",
    "token limit",
    "max_tokens",
    "too long",
)

_TIMEOUT_TYPE_NAMES = frozenset({
    "apitimeouterror",
    "timeoutexception",
    "timeouterror",
    "readtimeout",
    "connecttimeout",
    "writetimeout",
    "pooltimeout",
})

_NETWORK_TYPE_NAMES = frozenset({
    "apiconnectionerror",
    "networkerror",
    "connecterror",
    "readerror",
    "writeerror",
    "remoteprotocolerror",
    "proxyerror",
    "connectionerror",
})

_STATUS_TO_KIND = {
    401: "auth_error",
    403: "auth_error",
    404: "not_found",
    408: "timeout",
    413: "context_window_exceeded",
    429: "rate_limited",
}

_EXCEPTION_NAME_TO_KIND = {
    "authenticationerror": "auth_error",
    "permissiondeniederror": "auth_error",
    "notfounderror": "not_found",
    "ratelimiterror": "rate_limited",
    "internalservererror": "server_error",
}


def _has_context_keyword(text: str) -> bool:
    return any(k in text for k in _CONTEXT_KEYWORDS)


def _extract_status_code(exc: BaseException) -> int | None:
    """Read HTTP status code from SDK / httpx / urllib exceptions."""
    for attr in ("status_code", "status"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and 100 <= val < 600:
            return val
    resp = getattr(exc, "response", None)
    val = getattr(resp, "status_code", None)
    if isinstance(val, int) and 100 <= val < 600:
        return val
    # urllib.error.HTTPError uses int .code; OpenAI APIError uses str .code
    code = getattr(exc, "code", None)
    if isinstance(code, int) and 100 <= code < 600:
        return code
    return None


def _classify_typed_exception(exc: BaseException, text: str) -> str | None:
    """Classify by structured status code or exception MRO before text heuristics."""
    if isinstance(exc, RepetitionLoop) or getattr(exc, "code", None) == REPETITION_LOOP:
        return REPETITION_LOOP  # transient: anderer Versuch oder anderes Modell
    if getattr(exc, "code", None) == "context_length_exceeded":
        return "context_window_exceeded"
    status = _extract_status_code(exc)
    if status is not None:
        if status in _STATUS_TO_KIND:
            return _STATUS_TO_KIND[status]
        if status in (400, 422):
            return "context_window_exceeded" if _has_context_keyword(text) else "bad_request"
        if 500 <= status < 600:
            return "server_error"
    mro_names = {cls.__name__.lower() for cls in type(exc).__mro__}
    if mro_names & _TIMEOUT_TYPE_NAMES:
        return "timeout"
    if mro_names & _NETWORK_TYPE_NAMES:
        return "network_error"
    for name, kind in _EXCEPTION_NAME_TO_KIND.items():
        if name in mro_names:
            return kind
    if mro_names & {"badrequesterror", "unprocessableentityerror"}:
        return "context_window_exceeded" if _has_context_keyword(text) else "bad_request"
    return None


def classify_error(error: BaseException) -> str:
    """Classify an exception into a short tag for retry decisions.

    Checks structured status codes and exception types first, falling back to
    message substring matching for untyped errors. Mirrors agentos'
    ``circuit_breaker.classify_error`` taxonomy so the two tiers agree.
    """
    chain: list[BaseException] = []
    seen: set[int] = set()
    cause: BaseException | None = error
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        chain.append(cause)
        cause = cause.__cause__

    combined = " ".join(f"{str(c).lower()} {type(c).__name__.lower()}" for c in chain)

    for c in chain:
        typed = _classify_typed_exception(c, combined)
        if typed is not None:
            return typed

    if _has_context_keyword(combined):
        return "context_window_exceeded"
    if any(k in combined for k in ("429", "rate limit", "too many requests")):
        return "rate_limited"
    if any(k in combined for k in ("timeout", "timed out", "deadline")):
        return "timeout"
    if any(k in combined for k in ("connection", "network", "dns", "refused", "unreachable", "eof")):
        return "network_error"
    if any(k in combined for k in ("401", "403", "unauthorized", "forbidden", "authentication", "api key")):
        return "auth_error"
    if any(k in combined for k in ("404", "not found", "model not")):
        return "not_found"
    if ("empty_response" in combined or "empty stream" in combined
            or "no chunks" in combined or "empty content" in combined):
        return "empty_response"  # 200-Stream ohne Token (Präemption/Shadow) — transient per Design
    if any(k in combined for k in ("400", "bad request", "invalid")):
        return "bad_request"
    if any(k in combined for k in ("500", "502", "503", "504", "internal", "server error")):
        return "server_error"
    if "providererror" in combined:
        return "provider_error"
    return type(error).__name__.lower()


def _extract_retry_after(error: BaseException) -> float | None:
    """Best-effort: Wartezeit (Sekunden) aus einem Fehler holen — Attribut,
    ``Retry-After``-Header (auch in der Ursachen-Kette) oder Meldung."""
    cause: BaseException | None = error
    while cause is not None:
        for attr in ("retry_after", "retryAfter"):
            val = getattr(cause, attr, None)
            if val is not None:
                try:
                    return float(val)
                except (TypeError, ValueError):
                    pass
        for headers in (getattr(cause, "headers", None), getattr(getattr(cause, "response", None), "headers", None)):
            seconds = _retry_after_from_headers(headers)
            if seconds is not None:
                return seconds
        cause = cause.__cause__
    # parse from message: "retry after 5" / "retry-after: 5"
    msg = str(error).lower()
    m = re.search(r"retry[- ]after[:\s]+(\d+(?:\.\d+)?)", msg)
    if m:
        return float(m.group(1))
    return None


def _retry_after_from_headers(headers: Any) -> float | None:
    """``Retry-After`` nach RFC 9110 §10.2.3: Sekunden oder HTTP-Datum → Sekunden.

    Dazu das nicht standardisierte ``retry-after-ms`` (Millisekunden-genau).
    Kein Header → None.
    """
    get = getattr(headers, "get", None)
    if get is None:
        return None
    for name, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        raw = get(name)
        if raw is None and isinstance(headers, dict):
            raw = get(name.title())  # plain dict in anderer Schreibweise ("Retry-After")
        if raw is None:
            continue
        try:
            return max(0.0, float(raw) * scale)
        except (TypeError, ValueError):
            if name == "retry-after":
                try:
                    return max(0.0, parsedate_to_datetime(str(raw)).timestamp() - time.time())
                except (TypeError, ValueError, OverflowError):
                    pass
    return None


# ════════════════════════════════════════════════════════════════════════
# Alarm emission (structured log — the worker endpoint reads these)
# ════════════════════════════════════════════════════════════════════════

# Stufen eines Alarms (Owner 2026-12-18): fällt ein Glied aus und ein Ersatz übernimmt, ist für den Nutzer alles
# in Ordnung — HINWEIS, nur im Status sichtbar (health, /mon, Alarm-Log). ALARM nur, wenn kein Ersatz mehr folgt.
ALARM = "alarm"
HINWEIS = "hinweis"


def alarm_stufe(ersatz_folgt: bool) -> str:
    """HINWEIS, wenn nach dem Ausfall noch ein Glied der Kette übernimmt, sonst ALARM."""
    return HINWEIS if ersatz_folgt else ALARM


def emit_alarm(
    severity: str,
    provider: str,
    model: str,
    error_type: str = "",
    message: str = "",
    *,
    package: str | None = None,
    client: str | None = None,
) -> None:
    """Emit a structured alarm log entry (JSON).

    ``severity``: ``ALARM`` (kein Ersatz mehr, der Aufruf scheitert — die App zeigt es) oder ``HINWEIS``
    (ein Ersatz übernimmt — nur im Status). Der Worker sammelt beide (ADR 0004 §6); ``alarm_stufe`` wählt.
    """
    entry = {
        "ts": time.time(),
        "severity": severity,
        "provider": provider,
        "model": model,
        "error_type": error_type,
        "message": message[:500],
        "package": package,
        "client": client,
    }
    _logger.warning("ALARM %s", json.dumps(entry, ensure_ascii=False))
