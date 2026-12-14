"""LiteLLM-router model metadata: the ``/model_group/info`` normalization.

A bare OpenAI ``/models`` list carries ids only. Gateways built on the LiteLLM
router (e.g. TU Wien's Aqueduct) also serve ``GET /model_group/info`` — one
``model_info`` block per model — so clients read token limits and capabilities
from the gateway instead of guessing from bundled catalogs.

Opt-in per provider via ``MODEL_GROUP_INFO = True``: gateways without the
route answer 404/401, and the key probe in ``keys.py`` must stay a single GET
for every provider that never declared the route.
"""

from __future__ import annotations

from typing import Any

import requests

from ..core import ModelInfo

MODEL_GROUP_INFO_PATH = "/model_group/info"

_MODE_TO_TYPE = {
    "embedding": "embed",
    "audio_speech": "tts",
    "audio_transcriptions": "stt",
    "image_generation": "image",
}
_CONTEXT_KEYS = ("max_input_tokens", "max_tokens", "contextWindow")
_OUTPUT_KEYS = ("max_output_tokens", "maxTokens")
_CAPABILITY_FLAGS = {
    "supports_function_calling": "tool_call",
    "supports_vision": "vision",
    "supports_reasoning": "reasoning",
}


def gateway_root(base_url: str) -> str:
    """Strip the OpenAI ``/v1`` segment of a provider base URL.

    LiteLLM routers mount ``/model_group/info`` beside ``/v1``, not under it.

    Args:
        base_url: Provider base URL, e.g. ``https://gateway/v1``.

    Returns:
        The gateway root, e.g. ``https://gateway``.
    """
    root = base_url.rstrip("/")
    return root.removesuffix("/v1")


def index_model_group_info(payload: Any) -> dict[str, dict]:
    """Index a ``/model_group/info`` payload by model name.

    Args:
        payload: The parsed JSON body. LiteLLM routers answer a JSON array of
            ``{model_group, model_name, model_info}`` entries.

    Returns:
        ``{model name: model_info dict}``. Entries without a usable name or a
        dict ``model_info`` are skipped; any other payload shape indexes to an
        empty dict.
    """
    if not isinstance(payload, list):
        return {}
    index: dict[str, dict] = {}
    for entry in payload:
        if not isinstance(entry, dict):
            continue
        info = entry.get("model_info")
        name = entry.get("model_name") or entry.get("model_group")
        if name and isinstance(info, dict):
            index[name] = info
    return index


def _positive_int(*values: Any) -> int | None:
    """First strictly positive ``int`` among ``values`` (bools excluded)."""
    for value in values:
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return None


def apply_model_info(info: ModelInfo, block: dict | None) -> ModelInfo:
    """Overlay one LiteLLM ``model_info`` block onto a ``ModelInfo``.

    Fills only fields the ``/models`` entry left empty, so a provider's own
    dialect hook keeps precedence. Both spellings are read: the LiteLLM map
    (``max_input_tokens`` = context, ``max_output_tokens``, ``mode``,
    ``supports_*``) and Aqueduct's camelCase variant (``contextWindow``,
    ``maxTokens``). ``max_tokens`` counts as the context length, which is how
    Aqueduct's router config uses it. A declared ``mode`` always sets the
    type. The block is kept under ``raw["model_info"]``.

    Args:
        info: The ``ModelInfo`` built from the ``/models`` entry; mutated in place.
        block: The gateway's ``model_info`` dict, or ``None`` when absent.

    Returns:
        The same ``info`` object.
    """
    if not isinstance(block, dict):
        return info

    if info.context_window is None:
        info.context_window = _positive_int(*(block.get(k) for k in _CONTEXT_KEYS))
    if info.max_output is None:
        info.max_output = _positive_int(*(block.get(k) for k in _OUTPUT_KEYS))
    mode = block.get("mode")
    if isinstance(mode, str) and mode in _MODE_TO_TYPE:
        info.type = _MODE_TO_TYPE[mode]

    for flag, capability in _CAPABILITY_FLAGS.items():
        if isinstance(block.get(flag), bool):
            capabilities = dict(info.capabilities or {})
            capabilities.setdefault(capability, block[flag])
            info.capabilities = capabilities
    if block.get("supports_vision") is True and info.modalities is None:
        info.modalities = {"input": ["text", "image"], "output": ["text"]}

    raw = dict(info.raw or {})
    raw["model_info"] = block
    info.raw = raw
    return info


def fetch_model_group_info(
    base_url: str, api_key: str | None, headers: dict | None = None
) -> dict[str, dict]:
    """Fetch and index ``GET {gateway_root}/model_group/info``.

    Best-effort enrichment: a non-200 answer (route absent, key not
    privileged), a transport error or an unparsable body yields ``{}``, so the
    caller's ``/models`` result stands unchanged.

    Args:
        base_url: The provider's API base, e.g. ``https://gateway/v1``.
        api_key: Bearer key for the gateway; omitted when unauthenticated.
        headers: Extra request headers, the same ones the ``/models`` GET sends.

    Returns:
        ``{model name: model_info dict}`` as from :func:`index_model_group_info`.
    """
    url = gateway_root(base_url) + MODEL_GROUP_INFO_PATH
    request_headers = dict(headers or {})
    if api_key:
        request_headers["Authorization"] = f"Bearer {api_key}"
    try:
        response = requests.get(url, headers=request_headers, timeout=30)
    except requests.RequestException:
        return {}
    if response.status_code != 200:
        return {}
    try:
        return index_model_group_info(response.json())
    except ValueError:
        return {}
