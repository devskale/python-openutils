# Changelog

All notable changes to **uniinfer** are documented in this file.
Versions follow [Semantic Versioning](https://semver.org/); this file
adheres to [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- **Endlosschleifen erkennen** (Issue `uniinfer-endlosschleifen-erkennen`): Wiederholt ein Modell endlos
  dasselbe Muster (Antwort, Denken, Werkzeug-Argumente), beendet das Gateway die Anfrage beim Anbieter und
  meldet `code: repetition_loop`. Schaltbar je Anfrage (`x-repetition-mode: stop|report|off`) und für das
  Gateway (`UNIINFER_REPETITION_MODE`); sichtbar als `ALARM`-Zeile und Spalte *Loops* der Statistik.
  Auch ganze Absätze als Muster, bis 800 Zeichen (`UNIINFER_REPETITION_MAX_PATTERN`, vorher 400).
- **Client weg → Anbieter-Anfrage endet** auch bei ganzen Antworten (bisher nur im Strom): das Modell rechnete weiter.

- **LiteLLM-router model metadata (`providers/model_group_info.py`):** `list_models()` kann für Gateways auf LiteLLM-Router-Basis (TU Aqueduct) `GET /model_group/info` lesen — ein `model_info`-Block je Modell mit Kontext-/Output-Limits, `mode` und `supports_*`-Flags — und legt ihn fill-only über die kahlen `/models`-Ids (die provider-eigene Dialektik behält den Vorrang). Opt-in per `MODEL_GROUP_INFO = True` auf `OpenAICompatibleChatProvider`; TU hat es an. Non-200, Transportfehler und kaputtes JSON lassen das `/models`-Ergebnis unverändert. Live-Befund: `notes.md` 2026-12-14.
- **`scripts/thinking-probe.py`:** die dauerhafte Messung für die Denk-Schalter-
  Logik (Issue uniinfer-tu-nothink-pin-schadet-glm-5-3, befördert aus den
  Sonden des Briefings). Eine Frage mit bekannter Antwort, je Modell ×
  Schalter-Variante Denk-Tokens/Dauer/Ende/Richtigkeit über den PROXY-Pfad
  (dort lebt die Logik: Union-Injektion + Pin-Allowlist). Inkrementelles
  `logs/thinking-probe.jsonl`; llminvoke-frei (httpx + UNII_GRANT). Unter
  paralleler Last gemessene Ausreißer sind Messwerte, keine Fehler — jede
  Zeile landet im JSONL.

### Deprecated

- **`--pi-models`** (interaktiver pi-Metaprovider-Builder): No-op mit Exit-Code 2,
  schreibt `~/.pi/agent/models.json` nicht mehr. Die Datei hat genau einen Writer
  (One-Writer-Regel): `modelupdater` im pis-Workspace (`python -m modelupdater`
  zeigt den Plan, `--write --yes` wendet ihn an). `pi_export.py` war seit
  2026-09-09 unberührt; beim Schreiben hätte der Builder einen ganzen
  Provider-Block durch die handverlesene Auswahl ersetzt. Betroffen ist nur die
  Richtung Katalog → pi; `--import-pi` (pi → Katalog-Backfill) bleibt unverändert.
  Die Builder-Funktionen in `pi_export.py` und das nur von ihm genutzte
  `pi_tui.py` tragen den Deprecation-Hinweis („since 2026-12-10“) und bleiben für
  die Import-Kompatibilität bis zur Entfernung beim nächsten Minor.

## [0.9.28] — 2026-12-03

### Fixed

- **TU-Denk-Schalter: Pin auf Allowlist, Union immer vervollständigt** (Issue
  `uniinfer-tu-nothink-pin-schadet-glm-5-3`): Der automatische ``-Pin vor der
  ersten User-Message lief für ALLE `glm-5*`-Modelle, sobald ein Denk-Schalter
  auf „aus" stand — an `glm-5.3-744b-experimental` trieb er das Modell in
  8/12 Aufrufen denkend in die Token-Grenze (13–27 s; ohne Pin 3/3 richtig in
  3–6 s). Das Template von GLM-5.3 liest weder `enable_thinking`/`thinking`
  noch einen Soft-Switch (vLLM #54744). Der Pin greift jetzt nur für Modelle
  aus der neuen shipped Config `config/thinking_switches.json` (initial:
  `glm-5.2-744b-preview`, dort live verifiziert) — Modellspezifika in Config,
  nicht im Code.
- **Union-Injektion bei „aus" immer vollständig:** Setzte der Aufrufer eine
  Schreibweise selbst (`enable_thinking` oder `thinking`), ergänzte der
  Provider die andere nicht mehr — ein „aus" per Qwen-Schreibweise kam bei
  DeepSeek ohne `thinking: false` an (98 s Denk-Loop statt 5–8 s). Beide
  Schreibweisen werden jetzt per `setdefault` ergänzt; der Wert des Aufrufers
  gewinnt für seinen eigenen Key.


### Added

- **Key-agnostischer Katalog (Adressierungs-Modell final):** Hauptliste zeigt
  jede Entity einmal — Pool-Key-Aliasse (Overlay `entity` gesetzt und !=
  alias, z.B. tu-klark→tu, novita-2→novita) erscheinen NICHT mehr in
  `/v1/models` (kein Re-Listing pro Key; SOTA: OpenRouter/LiteLLM listen
  Modelle, nie Keys). Per-Alias-Endpoint (`/v1/models/tu-klark`) bleibt.
  Adressierung: `tu@x` = key-agnostisch (Pool, Router wählt — Slice B),
  `tu-klark@x` = bewusstes Key-Pinning.

### Changed

- **`zai-code` → `zaicode` umbenannt:** zai-code ist ein ANDERER Anbieter
  (eigene URL `api/coding/paas/v4`, bezahlter Plan) — das Namens-Pattern
  `zai-<suffix>` sah aber wie ein zai-Pool-Key aus. Keine Pattern-Logik im
  Code (nur explizites `entity`-Feld), aber der Name löscht die Verwechslung
  aus. Airtable-Service-Pendant wird analog umbenannt. Modelle heißen jetzt
  `zaicode@…`.

- **Entity-Feld für Custom-Aliasse** (Issue uniinfer-entity-field-novita-pool):
  optionales Overlay-Feld `entity` gruppiert Custom-Aliasse über generischen
  Klassen (openai-compat) für Usage-Pools, Token-Scopes und Attribution —
  novita + novita-2 → Entity `novita`, statt auf die Klasse zu kollabieren.
  Fallback `spec.provider` (Builtins: Klasse == Entity). Berührpunkte:
  `InstanceSpec.entity`, `entity_model()`, `_pool_labels()`,
  Token-Constraint-Kandidaten. Tests: +3 (Entity-Gruppierung, Ketten-
  Normalisierung, Fallback).

- **Multi-Key-Konzept Slice A — Upstream-Key-Attribution + eigene Keys von
  außen (Issue uniinfer-multi-key-concept, Q4–Q10 SOTA-abgeleitet).**
  - **`X-Provider-Key`-Header (M3):** authentifizierte Caller können ihren
    eigenen Upstream-Key pro Request mitgeben — der Key fährt auf IHR Kontingent,
    Pool-Keys bleiben unberührt. Auth (Allowlist/Combo/Constraints) bleibt
    vollständig scharf; nur die Key-Auflösung wird übersprungen. Config-getrieben:
    `UNIINFER_OWN_KEY_PROVIDERS` (Default `tu`). 429-Relais unverändert
    transparent — nie Failover zwischen Caller- und Team-Keys.
  - **Counter auf 3 Dimensionen** (Caller × Upstream-Key-Hash × provider@model):
    `key_usage.note()` nimmt den RESOLVEDEN Upstream-Key (Pool- oder Caller-
    Key), hasht ihn sofort (nie Key-Material speichern/loggen). Snapshot v2
    (v1-Ära ohne Key-Dim wird verworfen — max. 1 Tag Day-Window-Daten).
    Views sind provider-agnostisch: `usage_view(provider=…)` scope-t,
    `provider_pool_view()` aggregiert proxy-weit per Key-Hash,
    `active_providers()`. Kein Provider-Hardcode mehr — Multiplikatoren und
    Limits kommen pro Provider aus `provider_limits.json`.
  - **`/v1/usage` neu:** `providers.<p>.pool` (Keys aus dem Instances-Overlay:
    Label = Alias, Hash-Vergleich via credgoo-Auflösung; `used`/`limits =
    n_keys × dokumentierte Quote`/`worst` = höchster Key×Window), `mine`
    (Caller-Attribution inkl. eigener Keys), Legacy-`windows` unverändert
    (Primary-Provider via `UNIINFER_USAGE_PRIMARY_PROVIDER`, Default `tu`).
    Nicht auflösbare Hashes (Caller-eigene Keys) erscheinen NICHT in der
    Pool-Sicht — private Kontingente ≠ Team-Kapazität.
  - **Overlay-Alias `tu-klark`** (amd, deploy-seitig): `tu-klark@…`-Modelle
    adressier- und sichtbar (Fan-out via Custom-Alias-SWR, live verifiziert:
    10 Modelle). Airtable-Rename `tu-2` → `tu-klark` (Quota dediziert für
    klark0-App-Traffic).
  - Tests: +17 neue/umgeschriebene (`test_key_usage.py`: 3-Dim-Counting,
    Provider-Scoping, Pool-/own-Trennung, Snapshot v2/v1-Drop, Endpoint-
    Shape inkl. Legacy + Env-Primary) + 4 own_key-Seam-Tests (`test_auth.py`).
  - Slice B (Router-Failover: jede 429 hoppt bei gesundem Sibling, Cooldown
    Retry-After+Jitter, temporär mit Rückkehr) folgt als eigenes Issue.

- **`GET /v1/usage` — maschinenlesbare Quota-Attribution pro Key (Statusline-
  Issue uniinfer-usage-endpoint-for-statusline).** Der Proxy führt jetzt
  per-Key-/per-Model-Zähler in drei kalenderalignten UTC-Fenstern (Minute/
  Stunde/Tag — exakt die Aqueduct-Reset-Grenzen: volle Minute, volle Stunde,
  Mitternacht UTC). Multiplikatoren (Aqueduct "Limits 2x" — qwen-3.8-27b und
  seine Aliase vision/ocr zählen 0.5) werden zur Lesezeit aus
  `provider_limits.json` angewendet, Konfig-Änderungen wirken also rück-
  wirkend auf Rohzahlen. Antwort: `key` (gekürzt, kein Secret), `windows`
  (used/limit/proxy_total/reset_at je Fenster), `models` (Day-Breakdown mit
  requests/multiplier/weighted), `upstream` (Shared-Key-Note + Source).
  Bearer-Auth wie die Chat-API; unbekannte/revoked Tokens → 401. **Read-only
  Reporting, kein Limiter** (0.8.38-Lektion: die AIMD-Infrastruktur bleibt
  gelöscht). Wichtig: Aqueduct-Limits binden den EINEN gemeinsamen Upstream-
  TU-Key — `used` ist die Attribution des Aufrufers, `proxy_total` das
  Aggregat. Zähler gecoleted in `proxy_services/key_usage.py` (nur aktuelle
  Buckets im RAM, Snapshot `logs/key_usage.json`, Restart-stabil), hooked in
  chat (alle 6 Record-Sites + Embeddings), images, audio (TTS + STT; dort
  success-only). `provider_limits.json` tu-Eintrag aktualisiert (50/1500/
  15000 + Multiplikatoren, ersetzt die stale AIMD-Note); `get_window_limits`
  + `get_request_multipliers` Accessors in providers.py. Nebeneffekt:
  `_provider_utilization_pct` aktiviert für TU (Skip erst ab 80% — Routing
  unverändert bei realer Last). Live-Sonde vor dem Bau: Aqueduct sendet
  KEINE X-RateLimit-Header (200s geprüft von amd) — Counter selbst führen
  war also zwingend. Tests: +18 hermetisch (UTC-Floors, Multiplikator-
  Gewichtung inkl. Aliase, Key-Isolation, Rollover-Pruning, Snapshot-
  Roundtrip, Cap-Eviction, Endpoint-Vertrag).

- **Exploration für `auto@free` (optional, Default off).** `UNIINFER_AUTO_
  EXPLORE=on|least-served|random` rotiert den "egal"-Pool (Plain-Tier) statt
  immer denselben Kopf zu bedienen — least-served first (7d-Beobachtungs-
  zähler, Random-Tiebreak) oder uniform random INNERHALB der Pool-Zone
  (`UNIINFER_AUTO_EXPLORE_POOL`, Default 50 — die K am wenigsten beobachteten
  Kandidaten; stark genutzte kehren nie in die Ziehung zurück). **Smart
  Randomness / Cache-Schutz:** das Erkundungsziel wird pro Fenster gehalten
  (`UNIINFER_AUTO_EXPLORE_HOLD_S`, Default 900s) — aufeinanderfolgende
  Requests treffen dasselbe Modell, Provider-Prompt-Caches bleiben warm
  (naive Per-Request-Rotation würde sie thrashen) und der Health-Index
  bekommt kohärente Samples; Hold invalidiert sich selbst (Park/Degrade/
  Exclude/avoid lässt das Ziel fallen). Pin + persönliches `prefer`
  übersteuern Exploration, `avoid` filtert weiter; reason="explore" im
  Journal, Preview zeigt `{mode, pool, held_s}` und setzt niemals einen Hold
  (auch die Kettenkonstruktion nicht). Bogen: explore → measure → exploit
  (v1-Score-Ordering löst least-served natürlich ab). Sicherheit für die
  Erkundung: Stream-only-400er ("stream:true is required" / "stream:false is
  not supported") klassifizieren jetzt als dead-upstream — Request fällt
  durch die Kette, Modell parkt 1h + auto-excludet nach 3 Parks (direkte
  Streaming-Calls unberührt). Tests: +13 (Hold/Stickiness, Rotation, Pool-
  Bound, Pin/Prefer-übersteuern, Seiteneffekt-Freiheit, Marker, E2E).

## [0.9.1] - 2026-10-24

### Added

- **Model-Usability-Index (`GET /v1/health/models`).** Eine Zahl (0..1) pro
  Modell, beantwortet „wie benutzbar ist dieses Modell wirklich" aus den
  geloggten Request-Outcomes — SOTA-gegroundet (Recherche 2026-10-24):
  **Apdex**-TTFT-Zonen (satisfied <5s, tolerating <20s, frustrated darüber —
  Zonen-Counter werden bereits beim Ingest in StatsCollector geschrieben),
  **Laplace-Glättung** gegen das Low-Traffic-Problem (1/1 Erfolge = 0.67,
  kein Traffic = neutral 0.5 statt fake 0/1), **429 zählt halb** (Rate-Limit
  ist keine Unzuverlässigkeit — LiteLLM/OpenRouter-Konsens), und ein
  **Confidence-Tier** (hot ≥20 req/1h = 1.0, warm ≥20/7d = 0.9, kalt = 0.5 +
  `insufficient_data`). Ein vom ReliabilityMonitor als degraded markiertes
  Modell wird auf halben Score gekappt (Incident outvotet geglättete
  Counter). Alle Komponenten bleiben einzeln sichtbar
  (availability/latency/trust/tier/n) — ein schlechter Score ist erklärbar;
  Verdict-Buckets A ≥0.95 / B ≥0.85 / C ≥0.7 / D. `/v1/models`-Einträge
  tragen einen kompakten `health: {score, verdict}`-Block (nur bei
  beobachtetem Traffic). Read-only-Telemetrie v0 — Router-Ordering per Score
  bleibt die separate v1-Entscheidung (docs/routing.md). Counter überleben
  Restarts (persistiertes stats.json); alte Snapshots ohne die neuen Keys
  laden als Nullen (Schema-Drift-sicher). Endpunkt in `/v1`-Discovery
  verlinkt (`model_health`).

- **Persönliche Routing-Präferenzen pro Caller (routing_preferences.json).**
  `prefer`/`avoid` für Provider und Modelle, als Datei (Default
  `~/.config/uniinfer/routing_preferences.json`, Env
  `UNIINFER_ROUTING_PREFS_FILE`, mtime-hot-reload). Caller-Identifikation
  über den Bearer: sha256 → Token-NAME via Auth-Token-Metadaten-Sidecar;
  anonyme/unbekannte Token bekommen die `default`-Sektion, Token-Sektionen
  addieren (Union) darauf. Semantik: `avoid` = harter persönlicher Filter mit
  eigenem Skip-Grund `avoided` (gilt für die ganze Fallback-Kette; alles
  vermieden → 503 mit `avoided: N`), `prefer` = Boost-Tier zwischen
  Operator-Pin und weight (Pin bleibt darüber). Modell-Einträge matchen bare
  + `provider@model`; Provider case-insensitiv; model-level avoid schlägt
  provider-level prefer. Unbekannte Modell-Einträge warnen einmal pro
  Datei-Revision (Typo-Schutz). Direkte Calls unberührt — steuert nur
  Auto-Routing. `GET /v1/routing/auto` wendet mit Authorization-Header DIESE
  Caller-Sicht an und berichtet `preferences: {caller, active, avoided}`.
  Hermetisch getestet (test_routing_prefs.py + E2E mit zwei Callern).

- **Routing-Preview `GET /v1/routing/auto`.** Trockene Sicht auf den
  Auto-Router: welches konkrete Modell `auto@free` JETZT bedienen würde
  (chosen + reason), die geordnete Fallback-Kette, der Filter-Breakdown
  (excluded/degraded/quota/parked) und die aktiven Cooldowns (Rest-Sekunden
  pro geparktem Modell + Dead-Park-Streaks) — ohne Upstream-Call und ohne
  Token-Kosten. `resolved: null` berichtet einen unbenutzbaren Router (200
  mit Grund statt 503); Nicht-Auto-Modelle/unbekannte Selektoren → 400. Ein
  leerer Kandidaten-Pool zeigt den vollen Skipped-Breakdown (die Aufteilung
  des Filter-Loops in `_rank_candidates` macht den Grund sichtbar, nicht nur
  das Resultat). Endpoint ist in `/v1`-Discovery verlinkt.

- **Leerstrom-Erkennung (Guard am Relay-Seam).** Upstreams, die unter Last
  SSE-Streams mit HTTP 200 und NULL Content beenden (vLLM instant-EOS,
  2026-10-22: Synthese-Payloads 52 kB endeten nach ~2 s leer — Clients
  verbrannten Retries auf einen maskierten Provider-Fehler), werden am Proxy
  erkannt und behandelt: `uniinfer/proxy_services/stream_guard.py` wrappt den
  Streaming-Relay ohne dessen Interna zu berühren (`astream_guarded`, im Chat-
  Router eingesetzte Stelle). Eine Relay-Passage ohne ein einziges contentful
  Event (content/reasoning/tool_calls) ⇒ 1 interner Retry gegen denselben
  Provider, danach Error-Chunk `empty_stream`/502 — oder eine ECHTE HTTP 502
  (ProviderError), solange noch nichts Richtung Client ging (der Guard hält
  First-Event und `[DONE]` zurück, bis die Passage Leben zeigt; das Fenster
  überlebt damit auch die Prime-Phase des Relays). Ergänzend: First-Token-
  Stall (`UNIINFER_FIRST_TOKEN_STALL_S`, Default 30 s — serverseitige Sicht
  neben agentos' 20-s-Client-Watchdog) ⇒ Pass-Abbruch + Retry/502. Nicht-
  Stream-Pfad: leere Completion ohne tool_calls/thinking ⇒ Retry, dann echte
  HTTP 502 (llminvoke-Backup-Kette hab→tu→gemini sieht den Fehler endlich).
  Telemetrie je Detektion: `ALARM {json}`-Zeile im robotni-alarms-Schema
  (`error_type: empty_stream`/`first_token_stall`). Env:
  `UNIINFER_EMPTY_STREAM_DETECT` (Default an), `UNIINFER_EMPTY_STREAM_RETRIES`
  (Default 1), `UNIINFER_FIRST_TOKEN_STALL_S` (Default 30, 0=aus). Hermetisch
  getestet (`test_stream_guard.py`, 14 Fälle inkl. Router-E2E über HTTP).
  Issue: `uniinfer-proxy-leerstrom-erkennung`.

- **Auto-Routing `auto@free` (v0).** Virtual model id for chat completions:
  resolves to a concrete free `provider@model` at request time (chat router,
  before dispatch — stats/reliability/response see the concrete model; the
  chosen target is echoed in the response `model` field + `x-routed-model`
  header, every decision logged as `[auto-route]`). Candidate filter: active
  free chat models from the catalog, minus operator-excluded, minus degraded
  (ReliabilityMonitor), minus providers ≥ 80% of their documented free-tier
  request quota. Ordering: `pin` > `weight` > catalog order — both new operator
  override fields on the existing `model_overrides.json` seam
  (`PUT /v1/models/overrides/{id}` accepts `weight`/`pin`/`exclude`). Design:
  `docs/routing.md`; stats-based scoring + judged quality are v1/v2
  (kanban `auto-free-router`).
- **Quota cooldown for auto-routed models.** When an auto-routed model answers
  429/quota-spent, it is parked for 15 min (upstream `Retry-After` extends up
  to 6h, never shortens) and the request falls through to the next candidate
  (up to 3 fallbacks, re-resolved live so parked models drop out of the
  chain). Non-routed requests keep the original single-target behavior.
- **`auto@free` in `/v1/models`.** The virtual model is listed like a concrete
  one (`provider: auto`, `type: chat`) with a description — clients that
  discover models via the OpenAI listing see and can pick it. Type filters
  apply (chat: yes, embedding: no).
- **Model deprecation, manuell + auto.** `POST /v1/models/deprecate/{id}`
  (body `{"reason": …}`) / `POST /v1/models/undeprecate/{id}` markieren ein
  Modell deprecated über den Override-Seam (status + deprecation_date/
  reason/source) — es verschwindet aus aktiven Listen und Router-Kandidaten,
  bleibt aber mit Grund unter `/v1/models/deprecated` sichtbar. Auto: ein
  geroutetes Modell mit wiederholtem dead-upstream ("Model is unavailable"/
  404) wird je 1h geparkt und nach 3 aufeinanderfolgenden Parks mit einem
  routing-scoped `routing_exclude`-Override aus NUR dem Routing genommen
  (Katalog + direkte Calls unberührt); der Streak resettet bei erfolgreichen
  Requests; dead-upstream-Fälle fallen sofort auf den nächsten Kandidaten
  durch.

### Changed

- **`x-routed-model` auch auf Streaming-Antworten.** Der SSE-Pfad des Chat-
  Routers schickte den Resolve bisher nur im Body (`chunk.model`) — der
  Header existierte nur non-stream. Streaming-Clients (klark0
  `/api/ai/uniinfer/stream`) können den Resolve jetzt header-seitig lesen,
  bevor der erste Chunk ankommt.

## [0.8.61] - 2026-09-27

### Fixed

- **Tool calls on strict-grammar Kilo models (`pattern` rejection).** Kilo routes
  several free models — notably the ModelRun family serving `qwen/*:free` — through
  a grammar-constrained tool decoder that refuses the whole request with
  `failed to translate request: folding the request grammar: tool "herdr_agent"
  parameter schema: parameter "name": unsupported schema keyword "pattern"`.
  The offender is the `pattern` keyword in pi's tool schemas (e.g.
  `@ogulcancelik/pi-herdr`'s `herdr_agent.name`), so every pi turn carrying that
  tool 400s and tool calling is unusable on those models.
  `_sanitize_tools_schema` already neutralized object-or-scalar unions for this
  class of backend; it now also drops validation-only keywords when a provider
  sets the new opt-in `STRICT_GRAMMAR_SCHEMAS` flag. `KiloProvider` opts in.
  `pattern` carries no type information, so grammar and tool semantics are
  unchanged; lenient backends keep `pattern` and lose no client-side validation.

## [0.8.60] - 2026-09-25

### Fixed

- **Scope enforcement on live model listings.** `/v1/models/{provider}` and
  `/v1/embedding/models/{provider}` now run the same allowlist/TTL/provider-scope
  gate as chat, images, audio, capabilities, smoke, and SystemOne. Found by the
  0.8.59 deploy smoke (a groq-scoped token could list `tu`).

## [0.8.59] - 2026-09-25


### Fixed

- **`unii-token` startup**: load the standalone registry module directly instead
  of importing the full provider package. Mint/list/revoke now respond in
  seconds on amd instead of waiting through the proxy import spike.

## [0.8.58] - 2026-09-24


### Added

- **Operator token minting.** `scripts/unii-token.py mint|list|revoke|prune`
  issues named gateway tokens, prints plaintext once, stores only SHA-256, and
  supports TTLs (`30d`, `12h`, `never`) plus optional exact provider/instance
  scopes.
- **Token metadata enforcement.** A hot-reloaded `auth_tokens.meta.json`
  sidecar enforces expiry and provider scopes for bearer requests. Malformed
  metadata fails closed for bearer tokens; keyless routes remain available.

## [0.8.57] - 2026-09-24


### Added

- **Progressive agent discovery.** `GET /v1` returns a secret-free manifest
  with auth shape and follow-up links. `GET /v1/providers` lists enabled
  builtin/fleet instances from the local registry and cached catalog — no auth,
  no upstream calls, and no `base_url`/credgoo leakage. `GET /` returns the same
  manifest under `Accept: application/json` while preserving the browser UI.
- **Slim model discovery.** `/v1/models?fields=id,type,context_window,...`
  projects catalog entries to an explicit allowlisted subset while retaining the
  `id/object/provider` navigation core. Live `/v1/models/{instance}` remains
  authenticated.

### Changed

- `/v1/providers` changed from an authenticated list of provider classes to a
  public discovery list of enabled *instances*. Custom aliases are addressable
  via the reported `/v1/models/{instance}` live-models URL.

## [0.8.40] - 2026-08-09

### Fixed — memory stability (the wedge)

- **HTTP/2 on all clients** (`http2=True`, `h2>=4.1.0`) — root cause of the
  12h RSS wedge was httpcore #1093 (HTTP/1.1 connection-pool slots orphaned
  under request cancellation). HTTP/2 multiplexes all streams over one
  connection per host, eliminating pool contention. 17/18 upstreams speak h2.
- **Pure-ASGI middleware** (`LeanHTTPMiddleware`) — replaced BaseHTTPMiddleware
  (2 `@app.middleware` + SlowAPIMiddleware) which leaked under SSE (Starlette
  #1012). Stack is now CORSMiddleware + LeanHTTPMiddleware, both pure-ASGI.
- **Transparent 429 relay** — TU no longer throttles internally (was: up-to-120s
  backoff-retry that stalled streams). Upstream 429s are relayed immediately as
  real HTTP 429. Streaming SSE is primed before committing so open-time 429s
  surface as HTTP 429.
- **slowapi removed entirely** — its ASGI middleware corrupted multi-chunk
  responses (webdemo truncated at 64KB). Never fired; real rate limiting is
  upstream + bearer auth.
- **`/v1/models` cached** (mtime-keyed Catalog) — was spawning
  `generate_models.py` subprocess per request, stalling the event loop 15–30s.

### Added — architecture deepening

- **`ImageTarget`** (`uniinfer/images.py`) — deep image-dispatch module with 3
  dialect adapters (generic OpenAI-compatible, cloudflare, pollinations) behind
  one interface (`agenerate`). Analogous to `Target` (chat).
- **`TTSTarget` / `STTTarget`** (`uniinfer/audio.py`) — audio dispatch modules
  with lazy provider registries. Router is a thin HTTP adapter.
- **`proxy_middleware.py`** — extracted ASGI plumbing (LeanHTTPMiddleware,
  tracer, system readers) from proxy_app.py (756→419 LOC).
- **`proxy_routers/system.py`** — extracted webdemo/perf/capabilities/guide/
  root endpoints from proxy_app.py.
- **`/health` endpoint** — status (ok/warn/crit), RSS/headroom, page-fault rate,
  event-loop latency, jemalloc live-vs-retained split.
- **`/v1/models` default = accessible only** (free/granted, ~314 models /
  ~119KB). `?all=true` for everything; `?provider=X`, `?type=X` filters.

### Changed — leanness

- **~830 lines of dead code removed**: slowapi remnants, `ratelimit.py`
  (395 LOC adaptive limiter), dead rate-limit functions + tests.
- **`media.py` split** → `images.py` + `audio.py` (locality by modality).
- **Image detection unified** — catalog `type` as primary signal + one shared
  marker list (was: two drifting lists). Better coverage (cloudflare 5→13).
- **Streaming image response** — halved peak RSS per image request.
- **Image generation opened to all providers** (tu, openai, openrouter, kilo,
  stepfun, cloudflare, pollinations) via generic relay + dedicated dialects.

### Changed — deps + testing

- `h2>=4.1.0` added (HTTP/2 support). `slowapi` removed.
- Upgraded: starlette 1.6.0, openai 2.53.0, uvicorn 0.52.1.
- Live-API TTS/STT integration tests env-gated (`RUN_INTEGRATION_TESTS=1`).
- `CONTEXT.md` updated: `ImageTarget`, `TTSTarget`/`STTTarget`.

## [0.8.2] - 2026-08-02

### Changed — architecture deepening (review candidates A + B)

- **`Catalog.resolve_for_instance`** — the per-instance model-resolution
  pipeline (provider+model overrides → selective/only access filter)
  consolidated into one module. Both the live `/v1/models/{provider}` path and
  the SWR-cached alias response route through it; `list_resolved` (global)
  stays on `apply_overrides`. Provider overrides are keyed by the instance's
  *underlying provider*, so a custom alias inherits its provider's curated
  override.
- **Template-method `list_models` on `OpenAICompatibleChatProvider`** — the
  credgoo-key / GET / parse / error-map mechanics consolidated onto the base;
  11 OpenAI-compat providers (ngc, chutes, openrouter, internlm, stepfun,
  upstage, sambanova, moonshot, mistral, kilo, arli) now declare only their
  dialect via a `_model_info(raw)` hook (plus optional `_models_url` /
  `_extra_request_headers`). SDK / non-`data[]` providers (groq, cloudflare,
  ollama, tu, zai, opencode, pollinations) keep a custom `list_models`.

### Fixed

- SWR-cached alias responses now apply provider-level overrides (previously
  filtered but skipped `apply_overrides` — e.g. arli's served-ctx cap vanished
  from the cached path).
- internlm: a 401 (invalid key) previously masked by silent `except: return []`
  is now surfaced.

### Docs

- `CONTEXT.md`: *Model resolution* + *Model-listing dialect hook* terms.
- `AGENTS.md`: "Adding a New Provider" — OpenAI-compat providers override
  `_model_info`, not `list_models`.
- `docs/provider-instances-design.md`: `resolve_for_instance` + CLI tagging
  flags (`--keytype`/`--only`/`--tag`).

## [0.8.1] - 2026-08-02

### Added

- **`granted` access tier** — a third access value (free / **granted** / paid) for
  key-accessible providers (you hold a key → access granted; not a public free
  tier, not paid-$). TU Wien Aqueduct (`tu`) tagged `granted`; webapp shows a blue
  badge + treats it as accessible.
- **CLI instance tagging** — `--keytype` / `--only` / `--tag` flags (create+tag
  or update an existing instance, incl. built-ins via overlay); `--show-provider`
  prints the resolved access tags.

### Changed — provider accessibility sweep (web-grounded + real-life probed)

Each provider's models now carry a verified `access` tag derived from its
*reliable* signal (not cost-zero — a trap). See `docs/models.md` §Access tiers.

- **kilo**: gateway `isFree` flag (cost-zero is a trap — `google/lyria-3-*`).
- **openrouter**: `:free` suffix + `openrouter/free` virtual tier.
- **pollinations**: switched to the rich `gen.pollinations.ai/models` endpoint;
  access from the `pricing` field (free = no positive cost field; the `∞` tier).
- **groq, ngc, mistral, cloudflare**: universally free → `access="free"` (was
  `None`); cloudflare also enriched `type` from the API `task.name`.
- **sambanova**: corrected `paid` → `free` (free tier, balance-unit-budgeted;
  the API `pricing` is the paid tier, not an access signal).
- **chutes**: `access="paid"` + cost from `price.usd` (PAYG, no free tier).
- **stepfun, openai**: `access="paid"`.
- **ollama**: `access="free"` (self-hosted).
- **tu**: `access="granted"` (university-hosted, key-accessible).

### Fixed

- **huggingface**: documented — old `api-inference.huggingface.co` endpoint is
  dead (DNS removed); use the Router (`router.huggingface.co`), 129 deployed
  models usable within a ~$0.10/mo credit budget. No code change.
- `_model_info_to_dict` dropped `access` on serialization (live
  `/v1/models/{provider}` reported null) — now included.

### Docs

- `docs/models.md`: consolidated *Access tiers & per-provider signals* section —
  3-tier taxonomy (free/granted/paid) + an 18-provider signal table + rules of
  thumb.

## [0.8.0] - 2026-08-02

### Added

- **Per-instance access surfacing** — `InstanceSpec.access` (open dict:
  `keytype` label + selective `models` list) now actually *restricts* what an
  instance lists, not just decorates it. `selective_ids()` is wired into both
  the live `/v1/models/{provider}` fetch (`list_models_for_provider`) and the
  SWR-cached alias response (`_cached_alias_response`), so a free-key instance
  shows only its reachable models. **Use case:** multiple same-tier keys as
  *separate* instances (no pooling/bending into each other) — e.g. `opencode` +
  `zenfg`, both free opencode keys, each tagged `keytype: "Free key"` + the
  selective 7-model list.
- **Provider-level catalog overrides** — shipped `provider_overrides.json`
  (`{pid: {field: val}}` applies to all of a provider's models; mirrors
  `type_overrides.json`). Carries curated served realities. Applied in
  `Catalog.list_resolved` (curated < runtime `_providers` < per-model) and the
  live path via `Catalog.apply_overrides`.
- **`access.only` instance filter** — restrict an instance to a given access tag
  (`"free"`/`"paid"`), auto-tracking the provider's current free/paid set so a
  no-budget or free-key instance stays correct as the catalog changes (no stale
  enumerated list). Unified helper `instance_allows(spec, model)` (selective ids
  + `only` tag) wired into both the live fetch and the SWR cache. Powers
  openrouter (no-budget key), opencode + zenfg (free keys).

### Changed

- **opencode enrichment from pi.dev** — pi.dev exposes flat fields
  (`reasoning`, `input`, `cost`) rather than a `capabilities` dict, so we now
  translate: `reasoning:true` → `capabilities.reasoning`, `input:['image']` →
  `capabilities.vision`. Access is **cost-driven** (`cost.input == 0` → `free`),
  retiring the `-free`/`big-pickle` name heuristic (per-provider code → data).
- **kilo + openrouter access from the reliable signal, not cost** — cost-zero is
  a trap (`google/lyria-3-*` reports pricing `0/0` but serves paid, verified via
  a no-budget/no-credits key). Kilo access now from the gateway `isFree` flag;
  openrouter from the `:free` suffix / `openrouter/free` virtual tier. Both
  verified against actual serving.

### Fixed

- `_model_info_to_dict` dropped `access` on serialization, so the live
  `/v1/models/{provider}` path reported `null` (the catalog path kept it via
  `read_nested`). Now included.
- arli served-context corrected to 12K (catalog was reporting the model's
  native advertised 262144; arli serves 12K per providers.md).

## [0.7.0] - 2026-08-01

### Added

- **Web app redesign** (served at `/`, live on `uniinfer.skale.dev`):
  - **Login gate** (bearer token; validates via `/v1/providers`; remember /
    logout) over the existing client-side auth.
  - **Intent-grouped sidebar** shell — Playground (Chat/Images/Audio) · Models
    (Browse/Test) · Ops (Dashboard) — klark0/shadcn pattern, with branding,
    version, links + theme/settings/logout in the footer.
  - **Design system** — shadcn-structure tokens (neutral monochrome + uniinfer
    blue as `--ring`/`--brand`), **light/dark + toggle** (system default),
    spacing scale + content gutter. Legacy token names bridged.
  - **Dashboard mode** — Usage (24h per-model + totals), Provider limits
    (free-tier vs live + utilization bars), Rate limiter (AIMD state), **Fleet
    instances** (the named-instances overlay, now with a UI), Catalog
    (new/deprecated/stale).
  - **Test Models mode** — configurable probe (Alive/Performance/Capability ×
    one provider / All), per-call timeout, Stop, live results table.
  - Chat: quick-unselect **×** on the model bar.
- **`GET /v1/system/instances`** — read-only overlay (alias → spec), no secrets
  (keys stay in credgoo). Powers the dashboard fleet panel.

### Fixed

- **`init()` crashed on the model-clear button** — it reused the `.search-clear`
  class without a `data-target`, so the generic clear-button loop did
  `querySelector('#undefined').addEventListener` → `null` → the page stuck on
  "Loading…" forever. Guarded the loop.
- **Model-type icon leaked as literal text** — `updateModelInfoBar` set the icon
  via `.textContent` on an HTML string; now `.innerHTML` + `lucide.createIcons()`.

## [0.6.30] - 2026-08-01

### Added

- **Named provider instances (fleet support).** A gitignored
  `provider_instances.json` overlay (cwd, or `$UNIINFER_INSTANCES_FILE`)
  declares named instances for any provider type — multiple Ollama endpoints,
  a fleet of OpenAI-compatible/vLLM servers, combined Z.AI — addressable as
  `<alias>@<model>`. The registry stays the source of truth (drift-free
  upgrades); the file adds aliases, overrides built-ins, and toggles `enabled`.
  See `docs/provider-instances-design.md`.
  - `resolve_instance(alias)` — the one alias→spec seam (completion,
    embeddings, models router, key resolution).
  - Generic config-driven `OpenAICompatProvider` (`openai-compat`) for any
    `/v1` endpoint (vLLM, Ollama-compat, LM Studio, local servers).
  - Per-instance `credgoo_service` + `requires_api_key` (replaces the
    hardcoded `provider_name == "ollama"` auth special-case).
  - mtime-reload: config edits take effect with no proxy restart
    (graceful-degrade to last-good on a botched reload).
  - CLI: `--init`, smart `--add-provider` (probe + anonymous-detect +
    `--key` stored via credgoo), `--remove-provider`,
    `--enable/--disable/--reset/--show-provider`.
  - Per-instance `/v1/models/{alias}` with stale-while-revalidate
    (`UNIINFER_ALIAS_REFRESH_TTL`, default 300s).

### Changed

- `generate_models.py` preserves custom-alias catalog entries across the
  daily rebuild (built-ins still win).
- `OllamaProvider.REQUIRES_API_KEY = False` (localhost default); a
  bearer-protected deployment declares `requires_api_key: true` on its
  instance entry.

### Fixed

- Don't forward an inherited class `BASE_URL` to providers that reject it
  (pollinations, mistral, openrouter, …).

## [0.6.26] - 2026-07-22

### Added

- **bench_realworld.py: configurable per-call timeout** (--timeout / env
  TIMEOUT, default 1800s = 30 min). The httpx read timeout was hardcoded;
  now exposed for extreme slow-model cases. The default is generous (a model
  must be very slow or generate enormous output to hit it); for slow local
  models pair with --streams strm so the timeout applies per-chunk.

## [0.6.25] - 2026-07-22

### Changed

- **bench_realworld.py: lean display + fast-run params.** Table now shows only
  the key facts — `tok/s`, `ttft`, `total` (+ model/document/mode). Dropped
  the noisy `dec/s` (was `-` on most rows), `finish` (=stop is the normal
  case), and the redundant `x` flag from the display. The full metric set
  (reasoning_tokens, content_tokens, tok_per_s_decode, check, finish_reason)
  is still recorded in the JSONL log. New `--max-cases N` caps cases per doc
  for fast runs (with `--limit` and `--reasonings nothink`).

## [0.6.24] - 2026-07-22

### Changed

- **bench_realworld.py: one run = multiple ö-Vergaberecht tests.**
  load_cases_for_docs now returns a *list* per doc and the main loop runs every
  case (Gesamtbetrag / günstigste Position / Kategorien / größte Menge) per doc,
  not just one. So a single invocation exercises the whole realistic
  Austrian-procurement query space on the fictional PII-free LV fixtures, with
  the ground-truth `check` column scoring each. Also: think-mode max_tokens
  floor raised to 32768 (`_THINK_MIN_TOKENS`) so reasoning tasks complete
  instead of truncating at finish=length (the measured duration is then
  time-to-task, not time-to-cap). README documents bench_realworld.py.

## [0.6.23] - 2026-07-22

### Changed

- **bench_realworld.py: collapse two _call functions into one (candidate C).**
  _call and _call_stream were shallow and duplicated (headers, body, the
  _result+extract_usage wrapping all twice). Unified into one _call(stream=)
  that owns the shared request; two thin collectors (_collect_nonstream,
  _collect_stream) own only the HTTP-shape difference (single read vs SSE
  iteration). Bugs (the dropped reasoning_tokens, the tok/s conflation) now
  live in one place, not two copies. main() calls _call(stream=do_stream).

## [0.6.22] - 2026-07-22

### Added

- **bench_realworld.py: decode tok/s split (candidate B).** New
  `compute_throughput` seam splits throughput into `effective` (incl prefill,
  the existing tok/s) and `decode` (generation phase only:
  completion/(latency-ttft)). decode is reported only when the decode phase is
  >= 1.0s — below that it is measurement noise (lat ≈ ttft for short outputs
  → divide by ~0, e.g. nothink rows that previously implied 800-2900 tok/s).
  New `dec/s` column in the live print + Results table; `avg dec/s` in the
  summary; `tok_per_s_decode` in JSONL. Also fixes shifted tuple indices in the
  summary after the dec_tps insertion.

## [0.6.21] - 2026-07-22

### Changed

- **bench_realworld.py: exact reasoning tokens (candidate A).** New
  `extract_usage` seam reads `completion_tokens_details.reasoning_tokens`
  exactly when the server provides it (vLLM stream w/ include_usage, openrouter
  both modes) — previously dropped and estimated via len/3.5. The ÷3.5 heuristic
  is now a fallback only (vLLM non-stream, groq), flagged
  `reasoning_tokens_estimated=True` (`~` marker in the think column). Derives
  `content_tokens = completion − reasoning` (capped so never negative).
  \_call/\_call_stream return a uniform result dict (was a positional tuple);
  JSONL gains `reasoning_tokens`, `reasoning_tokens_estimated`,
  `content_tokens`; drops `think_tokens_est`. Added a `time` (latency)
  column to the Results table. Confirmed vLLM non-stream omits details entirely
  (TU reality, not a proxy bug).

## [0.6.20] - 2026-07-22

### Added

- **Access-tier stamping sweep.** Provider-level ACCESS_TIER class
  attribute stamps a uniform tier without per-model logic. Universally free:
  groq, pollinations, tu, tu-staging, ollama. Uniformly paid (web-grounded):
  moonshot, stepfun, minimax, upstage, ai21. Per-model heuristics: arli
  ((TRIAL) prefix -> paid, else free), opencode (-free/big-pickle ->
  free, else paid), zai (hidden flash -> free, API-listed -> paid).
  model_info_to_dict precedence: explicit model.access > cost-derived
  > provider ACCESS_TIER > "". Cost-derived (openrouter/kilo/ngc) still works
  via derive_access. Catalog gains accurate per-model access tiers on next
  generate_models run.

## [0.6.19] - 2026-07-22

### Changed

- **testsuite/bench_realworld.py**: streaming tok/s is now measured from real
  server-reported completion_tokens (the streaming-usage fix 0.6.17 routes
  the terminal usage chunk through). The ÷3.5 token-count heuristic is now a
  fallback only — for providers that emit no usage chunk at all. Updated the
  inline comment + docstring to reflect this.

## [0.6.18] - 2026-07-21

### Added

- **Model access-tier classification** (, `uv run uniinfer --keys`):
  probes every provider's key (lean: /models only, 0 inference tokens) and
  classifies it free / balance / paid / nokey / invalid. `ModelInfo.access`
  field ("free"/"paid"/"") derives from cost; providers override for
  universally-free tiers.
- **pi metaprovider builder** (`--pi-models`): interactive curses TUI
  (up/down, space toggle, provider-level select-all) to build a pi
  metaprovider entry from accessible catalog models. Maps ModelInfo onto pi's
  schema (id provider@model, reasoning, modalities, contextWindow, cost),
  merges into ~/.pi/agent/models.json with backup. Falls back to number/range
  prompt when non-TTY. Free filter detects free models via access field,
  cost.input==0, or universally-free providers.
- **pi metadata import** (`--import-pi`): backfills context_window /
  modalities / capabilities gaps in the catalog FROM the hand-curated
  ~/.pi/agent/models.json (the bare-API providers tu/opencode expose no ctx).
  Writes persistent model_overrides.json (runtime merge already applies it) +
  backfills models.json immediately.

## [0.6.17] - 2026-07-21

### Fixed

- **Proxy terminal usage chunk was gated on `not sent_finish_reason`** — so it
  only emitted when the provider did NOT send finish_reason, i.e. almost never.
  Moved the terminal `choices:[]`+usage chunk outside that gate so it always
  emits (when include_usage requested). Completes the streaming-usage fix:
  vLLM now emits usage (0.6.16), and the proxy forwards it as a clean
  terminal chunk (this).

## [0.6.16] - 2026-07-21

### Fixed

- **vLLM streaming usage finally reaches clients.** vLLM emits usage on a
  `choices:[{delta:{}}]` chunk (an *empty delta*, not empty choices). Both
  TU and the base OpenAICompatible provider skipped that chunk via their
  "empty delta" guard, silently dropping the usage even after 0.6.14/0.6.15
  forwarded stream_options. The guard now lets usage-carrying chunks through.

## [0.6.15] - 2026-07-21

### Fixed

- **TU `_prepare_payload` passthrough crash** — 0.6.14 referenced
  `self.EXTRA_FORWARD_DENY` which TU (a direct `ChatProvider` subclass, not
  `OpenAICompatibleChatProvider`) did not define, causing `AttributeError` on
  every TU request. Adds `EXTRA_FORWARD_DENY` to `TUProvider` and makes the
  passthrough failsafe via `getattr(..., frozenset())`.

## [0.6.14] - 2026-07-21

### Fixed

- **TU now forwards `stream_options` (and other OpenAI passthrough params) to
  vLLM.** TU's `_prepare_payload` built a curated payload and dropped the
  proxy's OpenAI passthrough extras — so `stream_options.include_usage` never
  reached vLLM, meaning vLLM never emitted the terminal usage chunk that
  0.6.13's proxy fix was waiting for. Streaming usage now flows end-to-end.
  Mirrors the base `OpenAICompatibleChatProvider._build_payload` passthrough
  (respects `EXTRA_FORWARD_DENY`).

## [0.6.13] - 2026-07-21

### Fixed

- **Streaming usage never emitted** — the proxy's streaming `/v1/chat/completions`
  now honors `stream_options.include_usage` and emits a terminal `choices:[]` +
  `usage` chunk before `[DONE]`. Fixes context-% display and token stats
  (`↑↓RW`, `CH`, `$`) for streaming consumers (pi, OpenAI-compatible clients).
  Three-layer fix:
  - `TUProvider.astream_complete`: forward upstream `usage` instead of hardcoding `{}`;
    forward the terminal `choices:[]` usage chunk instead of skipping it.
  - `OpenAICompatibleChatProvider.astream_complete`: forward the terminal
    `choices:[]` usage chunk (was skipped by the `if not choices: continue` gate).
  - Proxy `streaming.py`: attach `usage` to chunks via `format_chunk_to_openai`;
    emit the terminal usage chunk when `include_usage` was requested.

## [0.6.12] - 2026-07-21

### Fixed
- **Vision was broken through uniinfer for all OpenAI-compatible providers.**
  `OpenAICompatibleChatProvider._flatten_messages` silently stripped `image_url`
  parts from multimodal content, collapsing list content to a text-only string —
  so vision models never received the image and hallucinated. Confirmed against
  `kilo@stepfun/step-3.7-flash:free` (raw API returned "sylents" 5/5; via uniinfer
  the image was dropped and the model confabulated). Added an opt-in
  `PRESERVE_MULTIMODAL: bool = False` class flag: when True, list content
  (including image_url parts) is forwarded as-is; when False (default), the
  legacy flatten-to-string behaviour is preserved for text-only backends.
  Enabled on `KiloProvider` and `OpenCodeProvider` (both gateways forward
  native OpenAI multimodal content to vision-capable upstreams).

## [0.6.10] - 2026-07-19

### Added
- **Structured-output probe** (`probe_structured_output`) — sends
  `response_format: {type: json_schema, json_schema: {...}}` and validates the
  response parses as JSON and conforms to the schema (required keys + declared
  types). Closes the gap exposed by Requesty's 244-model structured-output
  matrix: models that *declare* `structured_output` but don't honor it. Skips
  when the catalog declares no `structured_output` capability or the backend
  400s on `response_format`. No `jsonschema` dependency — lightweight structural
  validation only.
- **Tool-calling probe upgrade** — `probe_tool_calling` is no longer boolean
  ("did any tool fire?"). It now scores three facets, matching the ecosystem
  (LLMToolCallingTester / DeepEval ToolCorrectness): **selection** (precision —
  offer 3 tools, ask for one by name, the *correct* tool must fire),
  **parameters** (the called tool's args parse as JSON and carry the required
  key), and **negative** (with tools available but a plain prompt, the model
  must *not* call a tool — catches over-eager callers). Status is `pass` only
  if all three pass; `fail` carries evidence naming the failing facet.
- New fixtures: `tools_multi.json` (3-tool set), `person_schema.json`.
- `structured_output` now added to the declared-capabilities list (was tracked
  in the catalog but not surfaced to probe skip-logic).

## [0.6.9] - 2026-07-19

### Changed
- **Kilo Gateway: credgoo auto-resolution for free models.** `KiloProvider`
  now resolves a key from credgoo (`kilocode` service) in both `__init__` and
  `list_models` when no key is passed. Free models still work anonymously if no
  key is stored, but authenticated free-model requests get higher rate limits
  than the 200 req/hr anonymous tier. Paid models already needed the key; this
  just makes free models use it too when available.

## [0.6.8] - 2026-07-17

### Added
- **Kilo Gateway provider** (`kilo`) — the Kilo AI Gateway
  (OpenAI/OpenRouter-compatible at `https://api.kilo.ai/api/gateway`) aggregates
  300+ models from 60+ providers (Anthropic, OpenAI, Google, xAI, DeepSeek, Qwen,
  NVIDIA, …). The `/models` endpoint is public (no auth) and returns rich
  metadata (pricing, context window, max tokens, modalities, capabilities).
  **Free models work anonymously** — 12+ free models usable with no key at all,
  rate-limited to 200 req/hr per IP (e.g. `tencent/hy3:free`,
  `nvidia/nemotron-3-ultra-550b-a55b:free`, `cohere/north-mini-code:free`,
  `poolside/laguna-m.1:free`). Paid models need a Kilo Gateway API key, stored
  via `credgoo --add kilocode <key>` (credgoo service is `kilocode`). Use as
  `kilo@<model>`; model ids are `provider/model-name` (e.g.
  `kilo@anthropic/claude-sonnet-4.6`). The `kilo-auto/*` tiers
  (`frontier`/`balanced`/`free`/`small`/`efficient`) route server-side. Note:
  `nvidia/*:free` endpoints log prompts/outputs for NVIDIA service improvement —
  do not send confidential data. Tests + docs/providers.md + README.

### Changed
- `OpenAICompatibleChatProvider`: new `REQUIRES_API_KEY` class flag (default
  `True`). When `False`, `acomplete`/`astream_complete` skip the api-key guard,
  so gateways with an anonymous free tier (Kilo) can serve free models without a
  key. No behaviour change for existing providers.
- CLI `_resolve_credgoo_service` now honors a provider's `CREDGOO_SERVICE`
  attribute (was hard-coded to the provider id), so the kilo gateway resolves its
  key from the `kilocode` credgoo service.

## [0.6.7] - 2026-07-17

### Added
- **OpenCode/Zen provider** (`opencode`) — the OpenCode model router
  (OpenAI-compatible at `opencode.ai/zen/v1`) aggregates DeepSeek, GPT, Gemini,
  Qwen, GLM, MiniMax, Kimi, and more. Free models surfaced automatically:
  `deepseek-v4-flash-free`, `big-pickle`, `mimo-v2.5-free`, `hy3-free`,
  `nemotron-3-ultra-free`, `north-mini-code-free` (marked cost 0 in the catalog).
  Use as `opencode@<model>`; pass the Zen key as the Bearer token (or store it
  via `credgoo --add opencode <key>` on the airtable backend for seamless
  resolution). Note: many free models reason — use a generous `max_tokens`.
  Claude models on OpenCode use the Anthropic-messages API (not this OpenAI
  provider). Tests + docs/providers.md + provider_limits entry.

## [0.6.6] - 2026-07-17

### Added
- **OpenAI passthrough** — the proxy forwards unmapped OpenAI params
  (`top_p`, `response_format`, `seed`, `stream_options`, `logprobs`, …) verbatim
  to OpenAI-compatible backends instead of dropping them. New OpenAI features
  reach backends without a per-field code change: the input schema captures
  extras (`extra="allow"`) → flow through `Target` /
  `ChatCompletionRequest.extra` → the OpenAI-compatible provider payload. JSON
  mode (`response_format`), sampling (`top_p`/`seed`), and stream usage
  (`stream_options`) now work against supporting backends (e.g. Mistral JSON mode
  returns clean JSON, no fences). A per-provider `EXTRA_FORWARD_DENY` safety
  valve strips any field that 400s a backend (empty by default). Compat tests + a
  live JSON-mode check.

  This future-proofs the OpenAI-compatible claim: the earlier hard-breaks
  (`developer` role, trailing-assistant prefill) were symptoms of a fixed-field
  whitelist; passthrough makes the proxy absorb new OpenAI features automatically
  instead of one-off patching each.

## [0.6.5] - 2026-07-17

### Fixed
- **Trailing assistant message (prefill) no longer 400s on Mistral.** A
  trailing assistant message is the OpenAI-compatible prefill/continuation
  pattern (force raw JSON, no markdown fences). Mistral requires `prefix=True`
  on it (400 otherwise), but `prefix` isn't an OpenAI field so no client can set
  it. Regression tests cover the prefix logic; live details check validates the
  prefill against Mistral.

### Changed (generalized)
- **OpenAI-compatibility layer is now declarative, not one-off.** A trailing
  assistant prefill is handled by a base `PREFILL_FLAG` on
  `OpenAICompatibleChatProvider`: backends that need a continuation flag declare
  it (`MistralProvider.PREFILL_FLAG = "prefix"`); the base `_flatten_messages`
  applies it to the last assistant turn. Backends that accept a trailing
  assistant natively (Anthropic, Gemini, vLLM, Ollama, …) leave it `None`. The
  `developer`-role normalization stays at the proxy (universal scope).
  Documented in ARCHITECTURE.md ("OpenAI compatibility layer") so the next
  backend quirk lands in the right place.

## [0.6.4] - 2026-07-17

### Fixed
- **`role: "developer"` no longer 422s.** OpenAI's newer `developer` role
  (system instructions for reasoning models; emitted by the official SDKs and
  `@ai-sdk/openai`) was forwarded verbatim and rejected by backends that don't
  accept it (Mistral 422, etc.). The proxy now accepts the full OpenAI role set
  and collapses `developer` → `system` for backends without it (functionally
  equivalent, universally accepted), while preserving it for providers whose API
  accepts it natively (`openai`, `openrouter`). Regression tests cover both
  paths; live details check validates against Mistral.

## [0.6.3] - 2026-07-17

### Fixed
- **Non-streaming `/v1/chat/completions` no longer 400s on nested usage.**
  Providers like Mistral (and OpenAI reasoning models) return
  `prompt_tokens_details` / `completion_tokens_details` as objects; the schemas
  typed `usage: dict[str, int]`, which rejected those objects and made the proxy
  400 its own successful upstream result on non-streaming calls (streaming was
  unaffected). Modeled `CompletionUsage` (+ `PromptTokensDetails` /
  `CompletionTokensDetails`) per the OpenAI spec. Regression tests added.

### Changed
- `uv lock -U`: openai 2.46, anthropic 0.117, fastapi 0.139.2, mistralai 2.7,
  google-genai 2.12.1, huggingface-hub 1.24, others.
- Docs: `ARCHITECTURE.md` gains a crystal-clear **Naming** table
  (`uniioai_proxy.py` → `proxy_app.py`; the `uniioai-proxy` command + logger
  name are intentionally kept); rename notes in `AGENTS.md` and `docs/issues.md`.

## [0.6.2] - 2026-07-17

### Added
- **Unified web app at `/`** — a cohesive, production-grade single-page app
  split into **Chat** (provider/model selectors, streaming + markdown, reasoning
  aside, stop/abort), **Dashboard** (Usage from `/v1/system/stats`, Provider
  limits from `/v1/system/provider-limits`, links to the dedicated dashboards),
  and **Settings** (proxy base URL, API key with remember toggle, default
  temperature/max_tokens/reasoning_effort/system prompt, refresh-models).
  Self-contained (inline CSS/JS, no build), dark theme, responsive. Replaces the
  old root JSON; the legacy `/webdemo`, `/perf`, `/capabilities`, `/guide` pages
  remain.

## [0.6.1] - 2026-07-17

### Added
- **Provider free-tier limits** are now data-driven and queryable:
  `uniinfer/config/provider_limits.json` (24 providers; rpm/rpd/tpm/tpd/monthly/
  concurrent; per-model overrides like gemini-3.5-flash=20 RPD) is loaded into
  `PROVIDER_CONFIGS[*].free_tier_limits`. New `GET /v1/system/provider-limits`
  joins documented limits with live usage (24h/7d) + utilization %;
  `GET /v1/system/provider-limits.html` serves a vanilla-JS dashboard.
- **Live testsuite** (`testsuite/`): tiered smoke → details → perf runner
  (`run.sh`), covering streaming, thinking (on/off), tools, 3-turn (turn-based)
  context carry, error handling, and honest throughput (completion_tokens incl.
  thinking, isolated from prefill). `scripts/test_cli.sh` + `test_proxy.sh` for
  smoke.

### Fixed
- Rate-limit tests no longer hit a live amp ollama behind nginx auth with a
  nonexistent model — they mock the completion path and use fake model sentinels
  (no real model encoded; models are ephemeral).

## [0.6.0] - 2026-07-16

Two architectural deepenings. Each turns a concern smeared across many call
sites into one deep module behind a small interface. Net −614 lines.

### Changed
- **Completion dispatch is now a deep `Target` module**
  (`uniinfer/completion.py`). The six duplicated parse → instantiate →
  request-build → dispatch → access-recording sequences that lived in
  `uniioai.py` and `capabilities` collapse into one `Target` exposing
  `complete / stream_complete / acomplete / astream_complete`. Callers (proxy
  routers, CLI, capabilities, examples) migrate to it. Stream paths yield raw
  `ChatCompletionResponse`; OpenAI/SSE shaping stays at the proxy seam
  (`streaming.py`), fixing the prior sync/async yield-shape asymmetry.
- **Thinking-control translation moved into providers.** A typed
  `reasoning_effort: Literal["none","minimal","low","medium","high"]` is the
  single primary intent on `ChatCompletionRequest`; each reasoning-capable
  provider maps it to its own dialect (ollama `think`, vLLM
  `chat_template_kwargs`, Z.AI `thinking`). Contract: `none`/`minimal`
  disables reasoning everywhere; an explicit `chat_template_kwargs` escape
  hatch wins. The old `if reasoning_effort == "minimal"` translation blocks in
  the router, CLI, and capabilities are gone.
- **`parse_provider_model` is now shared** (`uniinfer.completion`); the HTTP
  adapter translates `ValueError → HTTPException(400)`.
- **Capabilities' config dataclass renamed `Target → ProbeTarget`**
  (`capabilities.Target` remains as a back-compat alias). Its three ollama
  bypass sites collapse onto a non-recording `Target(record_access=False)`.
- `--no-think` now sets `reasoning_effort="none"` (was
  `chat_template_kwargs`). The deprecated HTTP `think` field is shimmed to
  `reasoning_effort="none"` at the proxy boundary.

### Added
- `uniinfer.completion.Target`, `parse_provider_model`, `REASONING_OFF`.
- `CONTEXT.md` domain glossary.
- Tests: `test_completion_target.py` (20), `test_reasoning_effort_contract.py`
  (28) — the thinking-control contract had zero coverage before.

### Removed (breaking)
- `ChatCompletionRequest.enable_thinking` and `.thinking_budget` (both dead —
  no caller set them; vLLM silently ignores the top-level field).
- `uniinfer.uniioai.get_completion / stream_completion / aget_completion /
  astream_completion / format_chunk_to_openai` (moved into `Target` /
  `streaming.py`).
- Ollama's provider-specific `think=` kwarg (now read off the request as
  `reasoning_effort`).

## [0.5.40] - 2026-07-15

### Added
- **CLI thinking-control flags**: `uniinfer --no-think` sets
  `chat_template_kwargs.enable_thinking=false` (for Qwen3.x / GLM-5.x style
  vLLM-served models — handy for A/B comparing thinking vs non-thinking), and
  `--chat-template-kwargs JSON` forwards an arbitrary object to the backend
  chat template (overrides `--no-think`).

## [0.5.39] - 2026-07-15

### Added
- **Adaptive per-model rate limiting for TU.** Replaced the fixed
  25 req/min throttle in the TU provider with a self-tuning AIMD
  (Additive-Increase / Multiplicative-Decrease) controller
  (`uniinfer/ratelimit.py`). TU advertises "25/min" but the real effective
  limit is far lower (especially for heavy models such as
  `glm-5.2-744b-preview`, ~5/min) and changes without notice. The limiter:
  - enforces a sliding-window cap at the *estimated* safe rate per
    `(provider, model)`, with even temporal spacing;
  - on HTTP 429 infers the real limit from the burst that tripped it and
    halves the estimate, applying an exponential cooldown; the failed call
    is retried with backoff instead of erroring straight to the client;
  - nudges the estimate upward on success once a 429-free period elapses;
  - **re-challenges daily**: restores the ceiling and probes higher so a
    silent 25 -> 100 -> 1000/min upgrade is discovered automatically;
  - persists learned limits to `_rate_limits.json` across restarts.
  Configurable via `UNIINFER_RATE_LIMIT_*` env vars.
- **`GET /v1/system/rate-limits`** observability endpoint: returns the live
  per-(provider, model) learned rate, ceiling, active cooldown, 429 streak
  and last re-challenge time so the tracked limits are readable in prod.

### Fixed
- Re-entrant locking in the rate limiter (`RLock`) so persistence writes
  from within `on_429`/`on_success`/`reset` no longer deadlock.
- **TU Staging isolation**: `TUStagingProvider` (a distinct backend,
  `aqueduct-staging`) now resolves its own rate limiter (`tu-staging`)
  instead of sharing production TU's learned limit.
- `_KeyState.from_dict` tolerates corrupt/partial `_rate_limits.json`
  values (falls back to defaults instead of crashing at load).

## [0.5.34] - 2026-06-24

### Fixed
- **Leaked tool-call XML in `reasoning_content`.** The TU Aqueduct vLLM
  `glm47` tool parser intermittently leaks its native
  `<tool_call><arg_key>…<arg_value>…</tool_call>` XML into the
  **thinking** stream, not only into `content`. The GLM leak interceptor
  now also processes `reasoning_content`, stripping leaked XML before it
  reaches OpenAI-compatible clients (pi, klark0, …). Confirmed by
  cross-referencing `logs/tu_raw_chat.log` with pi session logs, which
  showed reasoning streams ending in `</tool_call>` despite clean
  `finish_reason` (no preemption).
- **Stream tail dropped when `finish_reason` is sent.** The leak-repair
  rolling tail buffer (~64 chars) was only flushed in the unreachable
  `if not sent_finish_reason` branch, so any response whose upstream
  signalled `finish_reason` lost its final ≤64 chars of content (and now
  reasoning). Both the content and reasoning tails are flushed before
  emitting the `finish_reason` chunk in both the dict and object code
  paths.

## [0.5.33] - 2026-06-23

### Added
- Public `/v1/catalog` endpoint with provider filtering and optional
  download parameter.

## [0.5.32] - 2026-06-20

### Added
- **GLM-5.x tool-call leak repair** (`GlmLeakInterceptor`): detects
  leaked XML tool-call format in streamed `content` and reconstructs it
  as structured OpenAI `tool_calls` deltas.
- `chat_template_kwargs` passthrough for provider-specific serving
  options (e.g. vLLM tool-parser selection).

## [0.5.21] - 2026-04-21

### Changed
- Internal maintenance release.

## [0.5.20] - 2026-04-21

### Changed
- Internal maintenance release.

## [0.5.19] - 2026-04-21

### Changed
- Version bump.

## [0.5.18] - 2026-04-18

### Added
- `generate_models` script, `models.json`, Ollama updates.

## [0.5.17] - 2026-04-16

### Added
- `ModelInfo` dataclass — rich model metadata harvested from all
  providers (context window, pricing, capabilities, modalities).

## [0.5.16] - 2026-03-15

### Changed
- Bump `credgoo` 0.1.10 → 0.1.11.

## [0.5.15] - 2026-03-13

### Changed
- Bump to align with credgoo release.

## [0.5.12] - 2026-02-26

### Added
- Credgoo auto-invoke in `GeminiProvider`; env-var fallback removed from
  factories.

## [0.5.4] - 2026-02-12

### Added
- Integrate `reasoning_content` across proxy and webdemo.

## [0.5.3] - 2026-02-11

### Added
- Thinking (`reasoning_content`) support for Z.ai and TU providers.
