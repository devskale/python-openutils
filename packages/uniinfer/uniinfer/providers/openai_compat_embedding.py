"""OpenAI-compatible embeddings for custom instances (``provider: openai-compat``).

Speaks ``{base_url}/embeddings``. The instance overlay supplies ``base_url`` (the ``hab``
gateway pattern); providers with a fixed endpoint subclass it and set ``BASE_URL``.
"""
from __future__ import annotations

from typing import Any

from ..core import EmbeddingProvider, EmbeddingRequest, EmbeddingResponse, ModelInfo
from ..errors import UniInferError, map_provider_error


class OpenAICompatEmbeddingProvider(EmbeddingProvider):
    """Embeddings against ``{base_url}/embeddings``."""

    BASE_URL: str | None = None
    NAME = "openai-compat"
    TIMEOUT = 60.0

    def __init__(self, api_key: str | None = None, base_url: str | None = None):
        super().__init__(api_key)
        url = base_url or self.BASE_URL
        if not url:
            raise ValueError(f"base_url is required for {self.NAME} embedding instances")
        self.base_url = url.rstrip("/")

    @classmethod
    def list_models(cls, api_key: str | None = None, base_url: str | None = None, **kwargs) -> list[ModelInfo]:
        """List the models of the endpoint; empty if it cannot be read."""
        import requests

        url = base_url or cls.BASE_URL
        if not url:
            return []
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        try:
            response = requests.get(f"{url.rstrip('/')}/models", headers=headers, timeout=10)
            response.raise_for_status()
            data = response.json().get("data", [])
        except (requests.RequestException, ValueError):
            return []
        models = []
        for entry in data:
            info = ModelInfo(id=entry["id"], owned_by=entry.get("owned_by"), created=entry.get("created"), raw=entry)
            info.type = info.derive_type()
            models.append(info)
        return models

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    async def aembed(self, request: EmbeddingRequest, **provider_specific_kwargs) -> EmbeddingResponse:
        """Make an async embedding request."""
        payload: dict[str, Any] = {"model": request.model, "input": request.input, **provider_specific_kwargs}
        try:
            client = await self._get_async_client()
            response = await client.post(f"{self.base_url}/embeddings", headers=self._headers(), json=payload,
                                         timeout=self.TIMEOUT)
            if response.status_code != 200:
                raise map_provider_error(self.NAME, Exception(response.text), status_code=response.status_code,
                                         response_body=response.text)
            body = response.json()
            data = [{"object": "embedding", "embedding": item["embedding"], "index": item["index"]}
                    for item in sorted(body["data"], key=lambda item: item["index"])]
            return EmbeddingResponse(object="list", data=data, model=body.get("model", request.model),
                                     usage=body.get("usage", {}), provider=self.NAME, raw_response=body)
        except UniInferError:
            raise
        except Exception as e:
            raise map_provider_error(self.NAME, e)
