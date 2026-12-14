"""/model_group/info: LiteLLM-router metadata onto bare ModelInfo.

A bare OpenAI ``/models`` list carries ids only. Gateways on the LiteLLM
router (TU Wien's Aqueduct) also serve ``GET /model_group/info`` — one
``model_info`` block per model. Three seams are guarded here:

1. **Indexing** — the payload is keyed by model name; junk never raises.
2. **Overlay** — fill-only (a provider's own dialect keeps precedence), both
   the LiteLLM spelling and Aqueduct's camelCase one, ``max_tokens`` = context.
3. **Fetch** — best-effort: a missing route or a failing gateway leaves the
   ``/models`` result untouched, and the route sits beside ``/v1``, not under it.

Plus the two call sites: the OpenAI-compatible template (opt-in flag) and TU
(flag on).
"""

from unittest.mock import MagicMock, patch

import pytest
import requests

from uniinfer.core import ModelInfo
from uniinfer.providers.model_group_info import (
    apply_model_info,
    fetch_model_group_info,
    gateway_root,
    index_model_group_info,
)
from uniinfer.providers.openai_compatible import OpenAICompatibleChatProvider
from uniinfer.providers.tu import TUProvider

_OVERLAY_FIELDS = ("context_window", "max_output", "type", "capabilities", "modalities")

_OVERLAY_CASES = [
    (
        "litellm-spelling",
        {
            "max_input_tokens": 262144,
            "max_output_tokens": 32768,
            "mode": "chat",
            "supports_function_calling": True,
            "supports_vision": True,
            "supports_reasoning": True,
        },
        {
            "context_window": 262144,
            "max_output": 32768,
            "capabilities": {"tool_call": True, "vision": True, "reasoning": True},
            "modalities": {"input": ["text", "image"], "output": ["text"]},
        },
    ),
    (
        "aqueduct-camelcase",
        {"contextWindow": 393216, "maxTokens": 32000},
        {"context_window": 393216, "max_output": 32000},
    ),
    ("max-tokens-is-the-context", {"max_tokens": 131072}, {"context_window": 131072}),
    (
        "max-input-tokens-wins-over-max-tokens",
        {"max_input_tokens": 100, "max_tokens": 200},
        {"context_window": 100},
    ),
    (
        "non-positive-limits-are-unknown",
        {"max_input_tokens": 0, "max_tokens": -1, "max_output_tokens": True},
        {},
    ),
    ("mode-embedding", {"mode": "embedding"}, {"type": "embed"}),
    ("mode-tts", {"mode": "audio_speech"}, {"type": "tts"}),
    ("mode-stt", {"mode": "audio_transcriptions"}, {"type": "stt"}),
    ("mode-image", {"mode": "image_generation"}, {"type": "image"}),
    (
        "vision-flag-false-fabricates-nothing",
        {"supports_vision": False, "supports_reasoning": False},
        {"capabilities": {"vision": False, "reasoning": False}},
    ),
]


def _response(status_code, body):
    response = MagicMock(status_code=status_code)
    response.json.return_value = body
    return response


@pytest.mark.parametrize(
    "base_url, root",
    [
        ("https://gw/v1", "https://gw"),
        ("https://gw/v1/", "https://gw"),
        ("https://gw", "https://gw"),
        ("https://gw/openai/v1", "https://gw/openai"),
    ],
)
def test_gateway_root_strips_the_v1_segment(base_url, root):
    assert gateway_root(base_url) == root


def test_index_is_keyed_by_model_name_and_skips_junk():
    payload = [
        {
            "model_group": "g",
            "model_name": "glm",
            "model_info": {"max_input_tokens": 1},
        },
        {"model_group": "d1", "model_info": {"max_input_tokens": 2}},
        {"model_group": "x", "model_name": "x", "model_info": "oops"},
        {"model_group": "y", "model_name": "y"},
        "not-an-entry",
    ]
    assert index_model_group_info(payload) == {
        "glm": {"max_input_tokens": 1},
        "d1": {"max_input_tokens": 2},
    }


@pytest.mark.parametrize("payload", [None, {}, {"data": []}, "x"])
def test_index_of_other_shapes_is_empty(payload):
    assert index_model_group_info(payload) == {}


@pytest.mark.parametrize(
    "case, block, expected", _OVERLAY_CASES, ids=[c[0] for c in _OVERLAY_CASES]
)
def test_apply_fills_a_bare_info(case, block, expected):
    info = apply_model_info(ModelInfo(id="glm-5.3-744b-experimental"), block)
    for field in _OVERLAY_FIELDS:
        assert getattr(info, field) == expected.get(
            field, getattr(ModelInfo(id="x"), field)
        ), field
    assert info.raw == {"model_info": block}


def test_apply_never_overwrites_what_the_models_entry_already_knew():
    info = ModelInfo(
        id="m",
        context_window=1,
        max_output=2,
        type="stt",
        capabilities={"reasoning": False},
        modalities={"input": ["audio"], "output": ["text"]},
    )
    block = {
        "max_input_tokens": 999,
        "max_output_tokens": 999,
        "mode": "chat",
        "supports_reasoning": True,
        "supports_vision": True,
    }
    apply_model_info(info, block)
    assert info.context_window == 1
    assert info.max_output == 2
    assert info.type == "stt"
    assert info.capabilities == {"reasoning": False, "vision": True}
    assert info.modalities == {"input": ["audio"], "output": ["text"]}


def test_apply_without_block_leaves_info_untouched():
    info = ModelInfo(id="m")
    assert apply_model_info(info, None) is info
    assert info.context_window is None
    assert info.capabilities is None
    assert info.raw is None


def test_fetch_indexes_a_200_list():
    body = [
        {
            "model_group": "glm",
            "model_name": "glm",
            "model_info": {"max_input_tokens": 5},
        }
    ]
    with patch("requests.get", return_value=_response(200, body)) as get:
        index = fetch_model_group_info("https://gw/v1/", "k")
    assert index == {"glm": {"max_input_tokens": 5}}
    get.assert_called_once_with(
        "https://gw/model_group/info",
        headers={"Authorization": "Bearer k"},
        timeout=30,
    )


@pytest.mark.parametrize("status_code", [401, 404, 500])
def test_fetch_treats_non_200_as_no_metadata(status_code):
    with patch("requests.get", return_value=_response(status_code, [{"x": 1}])):
        assert fetch_model_group_info("https://gw/v1", "k") == {}


def test_fetch_survives_transport_errors_and_bad_json():
    with patch("requests.get", side_effect=requests.ConnectionError("down")):
        assert fetch_model_group_info("https://gw/v1", "k") == {}
    broken = _response(200, None)
    broken.json.side_effect = ValueError("not json")
    with patch("requests.get", return_value=broken):
        assert fetch_model_group_info("https://gw/v1", "k") == {}


class _Router(OpenAICompatibleChatProvider):
    BASE_URL = "https://gw/v1"
    PROVIDER_ID = "router"
    ERROR_PROVIDER_NAME = "Router"
    CREDGOO_SERVICE = "router"


class _LiteLLMRouter(_Router):
    MODEL_GROUP_INFO = True


_MODELS = [{"id": "glm"}, {"id": "d1"}]
_GROUP_INFO = (
    200,
    [
        {
            "model_group": "glm",
            "model_name": "glm",
            "model_info": {"max_input_tokens": 262144, "max_output_tokens": 32768},
        },
        {
            "model_group": "d1",
            "model_name": "d1",
            "model_info": {"mode": "audio_transcriptions"},
        },
    ],
)


def _gateway_get(models, group_info):
    def _get(url, **kwargs):
        if url.endswith("/model_group/info"):
            return _response(*group_info)
        return _response(200, {"data": models})

    return _get


def test_template_flag_off_keeps_list_models_a_single_get():
    with patch("requests.get", return_value=_response(200, {"data": _MODELS})) as get:
        models = _Router.list_models(api_key="k")
    assert get.call_count == 1
    assert [m.id for m in models] == ["glm", "d1"]
    assert all(m.context_window is None for m in models)


def test_template_flag_on_enriches_from_model_group_info():
    with patch("requests.get", side_effect=_gateway_get(_MODELS, _GROUP_INFO)) as get:
        models = {m.id: m for m in _LiteLLMRouter.list_models(api_key="k")}
    assert get.call_count == 2
    assert models["glm"].context_window == 262144
    assert models["glm"].max_output == 32768
    assert models["d1"].type == "stt"


def test_tu_list_models_enriches_from_model_group_info():
    with patch("requests.get", side_effect=_gateway_get(_MODELS, _GROUP_INFO)):
        models = {m.id: m for m in TUProvider.list_models(api_key="k")}
    assert models["glm"].context_window == 262144
    assert models["glm"].max_output == 32768
    assert models["d1"].type == "stt"
    assert models["glm"].access == "granted"


def test_tu_list_models_falls_back_to_bare_ids_without_the_route():
    with patch("requests.get", side_effect=_gateway_get(_MODELS, (404, None))):
        models = {m.id: m for m in TUProvider.list_models(api_key="k")}
    assert sorted(models) == ["d1", "glm"]
    assert all(m.context_window is None for m in models.values())
