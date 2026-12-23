"""TU AI embeddings: the OpenAI-compatible endpoint at a fixed address."""
from __future__ import annotations

from .openai_compat_embedding import OpenAICompatEmbeddingProvider


class TuAIEmbeddingProvider(OpenAICompatEmbeddingProvider):
    """Provider for the TU AI embeddings API."""

    BASE_URL = "https://aqueduct.ai.datalab.tuwien.ac.at/v1"
    NAME = "tu"

    def __init__(self, api_key: str | None = None, organization: str | None = None, base_url: str | None = None):
        super().__init__(api_key, base_url)
        self.organization = organization

    def _headers(self) -> dict[str, str]:
        if self.api_key is None:
            raise ValueError("TU AI API key is required")
        extra = {"TUW-Organization": self.organization} if self.organization else {}
        return super()._headers() | extra
