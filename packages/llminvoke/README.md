# llminvoke

Shared LLM invocation layer for kontext.one. Bridges uniinfer (inference) + credgoo (API keys) behind a config-aware interface with retry, backup chains, and DSGVO enforcement.

## Quick start

```python
from llminvoke import call_llm, stream_llm, resolve_model

# Recommended: resolve from package (catalog + box overlay + env)
text = call_llm("Summarize this", package="pdf2md")

# Streaming (before-first-token retry + backup; after first token, no backup)
for chunk in stream_llm("Write a haiku", package="md2blank"):
    print(chunk, end="")

# Explicit model/provider (backward compat)
text = call_llm("prompt", model="qwen-3.6-35b", provider="tu")

# Pre-resolve and inspect
cfg = resolve_model(package="strukt2meta", task="kriterien")
print(cfg.primary, cfg.backups, cfg.temperature, cfg.retry)
text = call_llm("prompt", config=cfg)
```

## Three invocation levels

| function | returns | retry | backup | use when |
|---|---|---|---|---|
| `call_llm` | `str` | ✅ backoff | ✅ chain | **default** — most callers |
| `call_llm_with_meta` | `(str, meta)` | ✅ backoff | ✅ chain | need to know WHICH model served |
| `call_llm_with_usage` | `(str, usage)` | ✅ backoff | ✅ chain | token accounting |
| `stream_llm` | `Iterator[str]` | before first token (or `replay_on_error`) | before first token (or `replay_on_error`) | streaming output (`include_reasoning=True` for `StreamPiece`) |
| `iter_llm_events` | `Iterator[(kind, payload)]` | before first token | before first token | structured stream events (`reasoning`, `content`, `finish`, `usage`, `tool_calls`) |
| `decide` | `{answers}` with probabilities | ✅ backoff (Retry-After) | ❌ (specialist by design) | **decisions/classification** — System-One models (LiquidAI d1 etc.), no token generation |
| `invoke_llm` | raw response | ❌ | ❌ | escape hatch (tool-calling, custom loops) |
| `create_provider` | `ChatProvider` | — | — | raw provider (tool-calling, custom loops) |

### Decisions: `decide` (System-One)

Classification/routing/triage questions go to decision models — typed
questions with **probabilities per label** instead of begging a completion
model for JSON (measured: ~0.2 s, no token generation, calibrated scores):

```python
from llminvoke import decide

answers = decide(
    page_text,
    {"garbling": {"type": "choice",
                  "instructions": "Ist dieser PDF-Text verstümmelt/garbled?",
                  "criteria": {"fully": "unlesbar", "partially": "Teile", "no": "lesbar"}}},
    model="hab@LiquidAI/d1-2B", package="pdf2md",
)
# → {"garbling": {"choice": "partially", "probabilities": {"fully": 0.32, …}}}
```

Routes via the gateway (`{base_url}/systemone`); endpoint contract:
uniinfer `docs/systemone.md` (decision/extraction dialects).

### Which model served the call

`call_llm_with_meta` returns the served model alongside the text — relevant
when the chain resolves through a gateway: the proxy echoes the concrete
model in the response body (a virtual `auto@free` resolves proxy-side; a
fallback that served from a backup is visible too).

```python
text, meta = call_llm_with_meta(package="pdf2md", prompt="...")
# meta = {"requested": "hab@qwen3.6-35b",      # chain member the call landed on
#         "model": "mistral@codestral-2508",    # echoed by the gateway (else = requested)
#         "provider": "mistral",                # parsed from the echo (else = requested's)
#         "usage": {"prompt_tokens": ..., ...}} # None if unavailable
```

To preview what a virtual auto model would serve RIGHT NOW (no call, no
token cost), the gateway exposes `GET /v1/routing/auto` — chosen target,
fallback chain, filter breakdown, active cooldowns.

## Denken schalten: Absicht je Aufgabe, Schalter je Modell

Der Ein-/Ausschalter gehört zum Chat-Template des Modells, nicht zur Aufgabe. Eine Aufgabe
(oder Paket-/Default-Ebene in `models.yml` bzw. im Box-Overlay) nennt deshalb nur die Absicht:

```yaml
tasks:
  kriterien: {model: tu@glm-5.3-744b-experimental, thinking: off}   # off | minimal | low | medium | high | xhigh | max | on
```

llminvoke übersetzt sie **je Kettenglied** im Aufruf (`thinking_kwargs`) über die Tabelle des
Modells im Katalog (`thinking_knobs`: `switch` = Name des Schalters im Template, `efforts` =
die Stufen, die es kennt). Unbekannte Stufen werden auf die nächsthöhere bekannte abgebildet,
nie still auf `max`. Modelle ohne Eintrag behalten das bisherige Mapping
(`off` → `enable_thinking: false`, Stufe → `reasoning_effort`).

Nennt eine Aufgabe keine Absicht, gilt der Standard des Servers. Denkt ein Modell dann nicht, obwohl es
kann, steht `thinking_default: off` auf seiner Karte: Danach richtet sich das Sampling-Profil.

| Modell | `thinking_knobs` | `thinking: off` sendet | Gemessen 2026-12-03 (TU-Gateway) |
|---|---|---|---|
| `tu@qwen-3.8-27b` | `{switch: enable_thinking, efforts: [low, medium, xhigh]}` | `enable_thinking: false` | aus |
| `tu@deepseek-v4-vision-exp-284b` | `{switch: thinking, efforts: [low, high, max]}` | `thinking: false` | aus (0 Denk-Tokens); ohne Schalter denkt es auch auf `low` weiter |
| `tu@glm-5.3-744b-experimental` | `{switch: null, efforts: [low, high, max]}` | `reasoning_effort: low` | kein Ausschalter; `enable_thinking: false` ließ es in 4 von 5 Aufrufen lang denken |

## Config resolution (ADR 0004)

Model config — which model, params, backups, retry, DSGVO — resolves through `resolve_model` per a strict precedence chain:

```
env  >  team-settings (DB)  >  <box>/models.yml (overlay)  >  catalog
```

- **`models.yml`** (ships with the package): the catalog — providers (DSGVO-flagged), models (context windows, capabilities), global default profile, per-package/task engineering defaults.
- **`<box>/models.yml`** (overlay, gitignored, mtime-hot-reload): the box's choice
  (endpoints, model, task routing). Deep-merges over the catalog — dicts merge,
  lists replace. Sampling lives catalog-side. Legacy `clients.yml` files load
  via `KONTEXT_CLIENTS_YML` with sampling keys stripped (WP4 bridge, removable).
- **Team settings** (klark0 DB): override for app-driven jobs.
- **Env**: pins primary only (`PDF2MD_VLM_MODEL` etc.); backups still flow from config.

```python
cfg = resolve_model(package="pdf2md", client="default", task="assess")
# → ResolvedConfig(
#     primary=ModelRef("tu", "qwen-3.6-35b"),
#     backups=[...],               # DSGVO-filtered
#     temperature=0.2,
#     max_tokens=4096,
#     retry=RetryPolicy(attempts=3, backoff="exponential", ...),
#     dsgvo_required=False,
#   )
```

### DSGVO enforcement

A client declaring `dsgvo_required: true` gets its backup chain filtered at resolve time — non-DSGVO providers are silently dropped. The loop never sees them.

### Backend-only operation

CLI/backend-only runs pick their client via `KONTEXT_CLIENT` env (default `"default"`). No app/DB required.

## Retry + fail-over model

```
transient (429/timeout/network) → retry same model with backoff
                                   3 attempts · exponential 2s→4s→8s · cap 30s · honor Retry-After
                                 → exhausted → escalate to backup
permanent (auth/context-exceeded) → escalate immediately
fail_fast=True (opt-in param)     → skip retry, immediate escalation
empty response                    → treated as failure → backup
```

429 means "slow down" — retry with delay (lowers rate), not "switch models".

### Ausfall des Dienstes: warten statt Lücken

Antwortet kein Modell der Kette, ist das ein `KiAusfall`, nie ein Ergebnis. Der Typ erbt von `BaseException`, damit kein
`except Exception` unterwegs eine Ersatzantwort daraus baut (`llminvoke.ausfall`).

- `ausfall_grenze()` / `mit_grenze(strom)`: um den Aufruf; Dienstfehler werden `KiAusfall`, Programmfehler bleiben.
- `mit_ausdauer(aufruf, cfg, melden=…)`: für Hintergrundläufe. Sitzt den Ausfall aus (`default.outage.wait` in
  `models.yml`); solange die Box die ganze Kette sperrt, geht keine Anfrage hinaus, die Probe gibt sie wieder frei.
- `iter_llm_events(vollstaendig=True)`: ein toter oder abgerissener Strom wirft, statt still zu enden.

Wo ein Lauf anhält und wovon er fortsetzt, entscheidet der Aufrufer. Eine schlechte Antwort (`RepetitionLoop`, falsches
Format) ist kein Ausfall.

### Decision-Takt (`decide` only)

Decisions are fast (~0.2 s), so batch parallelism outruns the shared gateway
bucket (incident 2026-11-21). Three brakes, three jobs — values live in
`models.yml` → `default.decision`:

```
Takt      min spacing between two decisions, per process AND box-wide
          (flock file — pdf2md jobs are separate processes)        0.25 s
Backoff   waits only the ONE call that got the 429 (RetryPolicy)   4s→8s, cap 30s
Cooldown  shared pause for every caller on the box after a 429; each
          further 429 in a row takes the next step (last = cap)    4s→8s→16s→32s→60s
          60 s quiet after a cooldown → the ladder starts over
Budget    one call waits at most this long in total (takt, cooldown and
          backoff together) — beyond that it fails as rate_limited  30 s
```

A call waits the **maximum** of its backoff and the remaining cooldown, never
the sum — and never more than its wait budget (`max_wait`): beyond it the call
fails fast as `rate_limited` instead of blocking, taking no slot. A
`Retry-After` header raises the cooldown (capped at the ladder's last step).
Process and box slot are reserved in one atomic step — no thread can overtake
another between the two levels.


## Stille Anfragen überholen

Bleibt bei einem Anbieter aus `default.overtake.providers` das erste Zeichen `after` Sekunden aus, geht dieselbe Anfrage parallel
noch einmal los (höchstens `max_open` zugleich). Die schnellere zählt, die übrigen Verbindungen werden geschlossen; auf stderr steht je
Überholung eine Zeile. Gilt für `stream_llm` und `iter_llm_events`, nicht für `call_llm` (ohne Strom ist nicht zu erkennen, ob das
Modell hängt oder noch schreibt) und nicht für `decide`.

## Schrittbudget für Agenten

Schleifen aus Modell und Werkzeugen führen ein `TurnBudget` (`llminvoke.turns`; Regeln und Texte: `default.turns`
in `models.yml`). Nach den freien Schritten sagt das Modell, wie viele es noch braucht (Werkzeug `more_turns`), bis zur
Obergrenze. Wiederholt es denselben Aufruf mit demselben Ergebnis, bekommt es einen Hinweis, danach endet der Lauf mit
`TurnLoop`; ohne Antwort an der Obergrenze mit `TurnLimit`.

## Alarms

Empty responses and hard failures emit structured alarms (`emit_alarm`) — the worker surfaces recent alarms via an endpoint for healthcheck/UI.

## Migration status

| package | resolution | notes |
|---|---|---|
| **pdf2md** | `call_llm(package="pdf2md", env_prefix="PDF2MD_VLM")` | assess, vlm, nail_vlm, visual_verify all migrated |
| **strukt2meta** | `call_llm(package="strukt2meta", task=task_type)` | manual retry loop absorbed; verbose streaming kept (raw thinking display) |
| **md2blank** | `stream_llm(package="md2blank")` | CLI model/provider still override |
| **agentos** | `call_llm_with_usage(package="agentos", task=step_name)` | resolver+breaker+caller DELETED (~1500 LOC); all via llminvoke. Token/JSON utilities kept locally. |

## Adding a provider (e.g. wwhb)

1. Add a row to `providers:` in `models.yml` (with `dsgvo: true/false`)
2. Add model entries to `models:` if new
3. Set the box's choice in `<box>/models.yml` (or team settings)

No package code changes. Deploy openutils to ship the catalog edit.

## See also

- [ADR 0003](../../../docs/adr/0003-shared-llm-invocation-layer.md) — the invocation seam (call_llm / invoke_llm / stream_llm)
- [ADR 0004](../../../docs/adr/0004-canonical-model-config.md) — canonical model config (registry + resolve_model + retry/backup)
