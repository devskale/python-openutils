# Notes

Findings and discoveries that don't fit elsewhere. Dated, append-only.

---

## 2026-07-17 — OpenCode/Zen: a richer model catalog exists at pi.dev

> **Status: implemented** — `OpenCodeProvider` reichert sein Listing mit
> dem pi.dev-Katalog an (`uniinfer/providers/opencode.py`, `_pi_catalog`).

### Background

`opencode`'s own `GET https://opencode.ai/zen/v1/models` returns a **bare**
catalog — 7 models, fields `id`/`object`/`created`/`owned_by` only. No pricing,
no context window, no max tokens, no reasoning flag, no modalities. Our
`OpenCodeProvider.list_models` uses this endpoint and guesses "free" from the
model id (`-free` suffix, `big-pickle`).

### The pi.dev catalog

While investigating how **pi** (the coding agent) knows the full Zen model list,
its source revealed a richer, public catalog:

```
GET https://pi.dev/api/models/providers/opencode      # no key needed
```

Returns a **dict keyed by model id** — 54 entries, each with rich metadata:

```json
{
  "big-pickle": {
    "id": "big-pickle",
    "name": "Big Pickle",
    "api": "openai-completions",
    "provider": "opencode",
    "baseUrl": "https://opencode.ai/zen/v1",
    "reasoning": true,
    "input": ["text"],
    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
    "compat": {"supportsStore": false, "supportsDeveloperRole": false, "maxTokensField": "max_tokens"},
    "contextWindow": 200000,
    "maxTokens": 32000
  },
  ...
}
```

Fields pi.dev gives us that `/v1/models` doesn't: `name`, `api`, `reasoning`,
`input[]` (modalities), `cost{input,output,cacheRead,cacheWrite}`,
`contextWindow`, `maxTokens`, `compat{}`, `thinkingLevelMap?`.

### How pi uses it

pi's `withRemoteCatalog()` (`remote-catalog-provider.ts`) fetches the catalog,
caches it in `~/.pi/agent/models-store.json` with a **4-hour TTL**
(`REMOTE_CATALOG_REFRESH_INTERVAL_MS = 4 * 60 * 60 * 1000`), and merges it over
the built-in models. Default base URL: `https://pi.dev`.

### The `api` field — which protocol each model speaks

This is the most useful field. The 54 models split across four protocols:

| `api` | count | reachable via our `opencode` provider? |
|---|---|---|
| `openai-completions` | 19 | ✅ yes — DeepSeek, GPT, Qwen, GLM, MiniMax, Kimi, Grok + 6 free |
| `anthropic-messages` | 13 | ❌ no — Claude; needs `https://opencode.ai/zen` (Anthropic API) |
| `google-generative-ai` | 3 | ❌ no — Gemini; Google API |
| `openai-responses` | 19 | ❌ no — GPT responses API |

So our OpenAI-compatible provider can only ever serve the 19
`openai-completions` models. The other 35 (Claude/Gemini/responses-API) would
each need their own provider subclass targeting the right base URL + protocol.

### The 6 free models (cost.input == 0, authoritative — not name-guessed)

`big-pickle`, `deepseek-v4-flash-free`, `hy3-free`, `mimo-v2.5-free`,
`nemotron-3-ultra-free`, `north-mini-code-free`.

### Decision: keep `/v1/models`

We are **not** switching to pi.dev. Rationale:

- `/v1/models` is the provider's **own** API — the canonical source. pi.dev is
  a third-party overlay that could change or disappear without notice.
- Our catalog is regenerated daily (04:00 UTC) by the proxy; the bare metadata
  is acceptable and the free-model heuristic (`-free`/`big-pickle`) has held.
- No new external dependency / cache / TTL to maintain.

If we later want richer metadata (pricing, context window, reasoning flag) in
the opencode catalog, pi.dev is the place to pull it from — filter to
`api == "openai-completions"` and map `cost`/`contextWindow`/`maxTokens`/
`reasoning`/`input` onto `ModelInfo`. Until then, this note records the option.

### If we ever add Claude/Gemini via OpenCode

The `api` field + `baseUrl` tell us exactly how:

- Claude (`anthropic-messages`, 13 models) → `https://opencode.ai/zen`, Anthropic
  messages protocol. Would need an `OpenCodeAnthropicProvider` subclass.
- Gemini (`google-generative-ai`, 3 models) → Google generative-ai protocol.
- GPT responses-API (`openai-responses`, 19 models) → OpenAI responses API.

Each is a separate provider subclass; the OpenAI-compatible `opencode` provider
only covers `openai-completions`.

---

## 2026-12-14 — TU Aqueduct: real model metadata lives on `/model_group/info`

> **Status: implemented** — `providers/model_group_info.py`; `TUProvider`
> sets `MODEL_GROUP_INFO = True` (opt-in on `OpenAICompatibleChatProvider`).

### Background

`/v1/models` on Aqueduct (TU Wien's gateway, open source:
TU-Wien-dataLAB/aqueduct, a LiteLLM router front-end) returns `id`, `object`,
`created`, `owned_by` only — so far the TU catalog was id-only, and the pis
registry carried hand-curated limits for two models. Aqueduct's source shows a
second route, `GET /model_group/info` (beside `/v1`, token-authenticated): one
`{model_group, model_name, model_info}` entry per model, with `max_input_tokens`
derived from the router config's `max_tokens`. Its docstring: clients should
"read token limits and capabilities directly from the gateway instead of
guessing from bundled model catalogs".

### Live findings (generator run, `--provider tu`, key via credgoo)

| Model | `mode` → type | context | max output | `supports_vision` |
|---|---|---:|---:|---|
| `d1-3b` | chat | 32768 | — | false |
| `deepseek-v4-vision-exp-284b` | chat | 393216 | 65536 | true |
| `qwen-3.8-27b` | chat | 262144 | 65536 | true |
| `glm-5.3-744b-experimental` | chat | 262144 | 65536 | false |
| `qwen3-embedding-4b` | embedding → embed | 4096 | — | false |
| `kokoro`, `voxtral-4b-tts`, `piper-thorsten` | audio_speech → tts | — | — | — |
| `whisper-large` | audio_transcriptions → stt | — | — | — |
| `z-image-turbo` | image_generation → image | — | — | — |
| `qwen-image-2-1-turbo` | (no block) | — | — | — |

Against the hand-curated pis registry of that day: the two pinned context
windows (393216 / 262144) are confirmed; `max_output` 65536, `qwen-3.8-27b`
(262144, vision) and `d1-3b` (32768 — a quarter of the default 131072 the
registry fell back to) were unknown there.

### Not declared by the gateway (TU router config, 2026-12-14)

`supports_function_calling`, `supports_reasoning`, thinking levels, pricing.
Those stay outside `/model_group/info`; the normalizer reads them as soon as
the router config sets them, and nothing is fabricated until then.
