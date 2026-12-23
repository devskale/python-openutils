"""Embeddings through a custom alias reach the instance's endpoint; no network."""
import asyncio
import json

import httpx
import pytest

from uniinfer import EmbeddingRequest, TuAIEmbeddingProvider
from uniinfer.config.instances import clear_instances_cache
from uniinfer.errors import UniInferError
from uniinfer.provider_access import get_embeddings
from uniinfer.providers.openai_compat_embedding import OpenAICompatEmbeddingProvider

VECTORS = [[0.1, 0.2], [0.3, 0.4]]


@pytest.fixture
def upstream(monkeypatch):
    """Record requests; answer with VECTORS in reverse order, or with ``state['status']``."""
    state = {"requests": [], "status": 200}

    def handle(request):
        state["requests"].append(request)
        data = [{"index": i, "embedding": v} for i, v in reversed(list(enumerate(VECTORS)))]
        return httpx.Response(state["status"], json={"data": data, "usage": {"total_tokens": 3}})

    async def client(self):
        return httpx.AsyncClient(transport=httpx.MockTransport(handle))

    monkeypatch.setattr(OpenAICompatEmbeddingProvider, "_get_async_client", client)
    return state


@pytest.fixture
def alias(tmp_path, monkeypatch):
    path = tmp_path / "provider_instances.json"
    path.write_text(json.dumps({"box": {"provider": "openai-compat", "base_url": "http://box.test/v1/"}}))
    monkeypatch.setenv("UNIINFER_INSTANCES_FILE", str(path))
    clear_instances_cache()
    yield "box"
    clear_instances_cache()


def test_alias_reaches_its_endpoint(upstream, alias):
    result = get_embeddings(["a", "b"], f"{alias}@org/model", "secret")
    request, = upstream["requests"]
    assert str(request.url) == "http://box.test/v1/embeddings"
    assert request.headers["Authorization"] == "Bearer secret"
    assert json.loads(request.content) == {"model": "org/model", "input": ["a", "b"]}
    assert result == {"embeddings": VECTORS, "usage": {"total_tokens": 3}}


def test_keyless_instance_sends_no_authorization(upstream, alias):
    get_embeddings(["a"], f"{alias}@m")
    assert "Authorization" not in upstream["requests"][0].headers


def test_builtin_keeps_its_fixed_endpoint(upstream, alias):
    get_embeddings(["a"], "tu@m", "secret")
    assert str(upstream["requests"][0].url) == f"{TuAIEmbeddingProvider.BASE_URL}/embeddings"


def test_upstream_error_is_raised(upstream, alias):
    upstream["status"] = 404
    with pytest.raises(UniInferError):
        get_embeddings(["a"], f"{alias}@m", "secret")


def test_unknown_alias_is_rejected(upstream, alias):
    with pytest.raises(ValueError):
        get_embeddings(["a"], "nowhere@m", "secret")


def test_base_url_is_mandatory():
    with pytest.raises(ValueError):
        OpenAICompatEmbeddingProvider(api_key="secret")


def test_tu_needs_a_key(upstream):
    with pytest.raises((ValueError, UniInferError)):
        asyncio.run(TuAIEmbeddingProvider().aembed(EmbeddingRequest(input=["a"], model="m")))
    assert not upstream["requests"]
