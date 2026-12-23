"""
Core classes for the UniInfer package.
"""
import asyncio
import httpx
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Literal, Optional
from collections.abc import Iterator

# Cross-provider reasoning-intent vocabulary (see CONTEXT.md — "none / minimal
# disables reasoning"). Carried on ChatCompletionRequest.reasoning_effort.
# Each reasoning-capable provider maps these to its own dialect internally;
# callers never translate.
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high"]
# Effort levels that mean "reasoning OFF" in every provider's dialect.
REASONING_OFF: frozenset[str] = frozenset({"none", "minimal"})


@dataclass
class ModelInfo:
    """
    Rich model metadata returned by provider list_models() methods.

    Attributes:
        id: Unique model identifier within the provider.
        name: Human-readable display name (if available).
        type: Model type — "chat" | "embed" | "tts" | "stt".
        status: "active" | "deprecated" | "alpha" | "beta".
        context_window: Maximum context window in tokens.
        max_output: Maximum output tokens.
        dimensions: Embedding vector dimensions (only for embed models).
        first_seen: Date (YYYY-MM-DD) when the model first appeared in our catalog.
        deprecation_date: Date when the model was/will be deprecated (from provider API).
        deprecation_replacement: Suggested replacement model ID (from provider API).
        modalities: Supported input/output modalities, e.g. {"input": ["text", "image"], "output": ["text"]}.
        capabilities: Model capabilities, e.g. {"reasoning": true, "tool_call": true, "vision": true}.
        cost: Pricing info, e.g. {"input": 2.5, "output": 10.0} (per 1M tokens USD).
        owned_by: Provider or organisation that owns the model.
        created: Unix timestamp of model creation.
        raw: Full raw API response dict (for fields we don't explicitly parse).
    """

    id: str
    name: str | None = None
    type: str = "chat"
    status: str = "active"
    context_window: int | None = None
    max_output: int | None = None
    dimensions: int | None = None
    first_seen: str | None = None
    deprecation_date: str | None = None
    deprecation_replacement: str | None = None
    modalities: dict | None = None
    capabilities: dict | None = None
    cost: dict | None = None
    owned_by: str | None = None
    created: int | None = None
    raw: dict | None = None
    # Access tier: "free" ($0 to use, may need a key), "paid" (needs a funded
    # key — balance or per-token), or "" (no pricing info). Derived from cost
    # by derive_access(); providers that are universally free override to "free".
    access: str = ""

    def __str__(self) -> str:
        return self.id

    def __repr__(self) -> str:
        if self.context_window:
            return f"ModelInfo(id={self.id!r}, type={self.type!r}, ctx={self.context_window})"
        return f"ModelInfo(id={self.id!r}, type={self.type!r})"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, str):
            return self.id == other
        if isinstance(other, ModelInfo):
            return self.id == other.id
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.id)

    def derive_type(self) -> str:
        """Infer model type from ID and available metadata.

        Only catches unambiguous cases. Returns "chat" for anything uncertain.
        The authoritative source is the curated model type database.
        """
        mid = self.id.lower()

        # Explicit modalities check — high confidence
        if self.modalities:
            # Some providers send modalities as a bare list (e.g. ["text","image"]);
            # normalize to the dict shape this code expects before calling .get().
            mods = self.modalities if isinstance(self.modalities, dict) else {"input": list(self.modalities), "output": []}
            out = mods.get("output", [])
            inp = mods.get("input", [])
            if out == ["audio"] and set(inp) <= {"text"}:
                return "tts"
            if set(inp) <= {"audio"} and set(out) <= {"text"}:
                return "stt"
            if out == ["image"] and set(inp) <= {"text"}:
                return "image"

        # Name-based — only high-confidence patterns
        if "whisper" in mid or "transcribe" in mid:
            return "stt"
        # Fleet audio (sttts-Stack, DGX): nemotron-3.5-asr-streaming-0.6b, …
        if "-asr" in mid or "asr-" in mid:
            return "stt"
        if "kokoro" in mid or "piper-" in mid:
            return "tts"
        # supertonic-3 (Supertone TTS engine), qwen3-tts-customvoice, …
        if "supertonic" in mid or "-tts" in mid or "tts-" in mid:
            return "tts"
        if "embedding" in mid or "-embed" in mid or "/embed" in mid:
            return "embed"
        if "qwen-image" in mid or "z-image" in mid:
            return "image"

        return "chat"

    def derive_access(self) -> str:
        """Derive the access tier from cost.

        - cost.input == 0 -> "free"  ($0 to use; may still need a key)
        - cost.input > 0  -> "paid"  (needs a funded key: balance or per-token)
        - cost is None    -> ""      (no pricing info)
        Providers that are universally free (groq, pollinations) set access="free"
        directly in list_models rather than relying on this derivation.
        """
        cost = self.cost
        if not cost:
            return ""
        inp = cost.get("input")
        if inp is None:
            return ""
        return "free" if inp == 0 else "paid"


class ChatMessage:
    """
    A message in a chat conversation.

    Attributes:
        role (str): The role of the message sender (user, assistant, system).
        content (str): The content of the message.
        tool_calls (list[dict] | None): Tool calls generated by the model.
        tool_call_id (str | None): ID of the tool call this message responds to.
    """

    def __init__(self, role: str, content: str | list[dict] | None, tool_calls: list[dict] | None = None, tool_call_id: str | None = None, reasoning_details: list[dict] | None = None):
        self.role = role
        self.content = content
        self.tool_calls = tool_calls
        self.tool_call_id = tool_call_id
        # OpenRouter-style reasoning detail objects (e.g. Gemini thought
        # signatures) attached to an assistant turn. Providers that need them
        # replayed verbatim (Gemini 3 rejects tool rounds without the original
        # signature) read them back off the assistant message.
        self.reasoning_details = reasoning_details

    def to_dict(self) -> dict[str, Any]:
        """Convert to a dictionary format suitable for API requests."""
        data = {
            "role": self.role,
            "content": self.content
        }
        if self.tool_calls:
            data["tool_calls"] = self.tool_calls
        if self.tool_call_id:
            data["tool_call_id"] = self.tool_call_id
        if self.reasoning_details:
            data["reasoning_details"] = self.reasoning_details
        return data


class ChatCompletionRequest:
    """
    A request for a chat completion.

    Attributes:
        messages (list[ChatMessage]): The conversation history.
        model (str | None): The model to use for completion.
        temperature (float): Controls randomness in generation.
        max_tokens (int | None): Maximum tokens to generate.
        streaming (bool): Whether to stream the response.
        tools (list[dict] | None): List of tools available to the model.
        tool_choice (Any | None): Tool choice preference.
    """

    def __init__(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        temperature: float = 1.0,
        max_tokens: int | None = None,
        streaming: bool = False,
        tools: list[dict] | None = None,
        tool_choice: Any | None = None,
        reasoning_effort: ReasoningEffort | None = None,
        chat_template_kwargs: dict | None = None,
        extra: dict[str, Any] | None = None,
    ):
        """Initialize a chat completion request.

        Args:
            messages: The conversation history.
            model: The model to use for completion.
            temperature: Controls randomness in generation.
            max_tokens: Maximum tokens to generate.
            streaming: Whether to stream the response.
            tools: List of tools available to the model.
            tool_choice: Tool choice preference.
            reasoning_effort: Cross-provider reasoning intent
                (``"none"|"minimal"|"low"|"medium"|"high"``). ``none`` and
                ``minimal`` disable reasoning in every reasoning-capable
                provider's own dialect; the rest request reasoning at
                increasing effort. See ``REASONING_OFF`` and CONTEXT.md.
            chat_template_kwargs: Generic passthrough of values to the serving
                backend's chat template (vLLM/HuggingFace). NOT a thinking
                concept (thinking is just the common use). The escape hatch:
                ``{"enable_thinking": False}`` is the reliable way to disable
                reasoning on Qwen3.x / GLM-5.x, and it OVERRIDES any
                reasoning_effort-derived default. See vLLM #35574.
            extra: OpenAI passthrough params forwarded verbatim to OpenAI-compatible
                backends (e.g. top_p, response_format, seed, stream_options) —
                everything the proxy doesn't model explicitly. Lets new OpenAI
                features reach backends without a per-field code change.
        """
        self.messages = messages
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.streaming = streaming
        self.tools = tools
        self.tool_choice = tool_choice
        self.reasoning_effort = reasoning_effort
        self.chat_template_kwargs = chat_template_kwargs
        self.extra = extra


class ChatCompletionResponse:
    """
    A response from a chat completion.

    Attributes:
        message (ChatMessage): The generated message.
        provider (str): The provider that generated the response.
        model (str): The model used for generation.
        usage (dict): Token usage information.
        raw_response (Any): The raw response from the provider.
        finish_reason (str | None): The reason for completion.
        thinking (str | None): Thinking/reasoning content (for thinking models).
    """

    def __init__(
        self,
        message: ChatMessage,
        provider: str,
        model: str,
        usage: dict,
        raw_response: Any,
        finish_reason: str | None = None,
        thinking: str | None = None,
        reasoning_details: list[dict] | None = None
    ):
        self.message = message
        self.provider = provider
        self.model = model
        self.usage = usage
        self.raw_response = raw_response
        self.finish_reason = finish_reason
        self.thinking = thinking
        # Opaque reasoning detail objects for the client to echo back on the
        # next request (OpenAI/OpenRouter ``reasoning_details`` convention).
        # Streaming maps them onto the chunk delta; see format_chunk_to_openai.
        self.reasoning_details = reasoning_details


# Process-wide shared transport used by base ChatProvider for bare-transport
# chat providers (OpenAI-compatible, etc.). Because these providers pass
# absolute endpoints + per-request auth headers to the client (never baking
# base_url/headers into it), ONE shared AsyncClient safely serves every host
# and every concurrent request — reusing its TLS sessions + connection pool
# instead of minting a fresh client (new SSL handshake + native buffer set)
# per request. This is the documented httpx pattern (share one AsyncClient) and
# the same approach TU already uses per base_url, applied globally.
_SHARED_CLIENT: "httpx.AsyncClient | None" = None
_SHARED_CLIENT_LOOP: "asyncio.AbstractEventLoop | None" = None


def _shared_async_client() -> httpx.AsyncClient:
    """Loop-aware shared client.

    asyncio.run() per sync call creates AND CLOSES a loop each time; a cached
    httpx.AsyncClient binds its pool to the first loop — after that loop dies
    the pooled connections are zombies ("Event loop is closed"). Track the
    loop the client was minted on; recreate on mismatch or closed cached
    loop. Within one long-lived loop (proxy/server) the cache still holds —
    pooling is preserved where it matters.
    """
    global _SHARED_CLIENT, _SHARED_CLIENT_LOOP
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None  # sync context without loop — mint detached client
    if (
        _SHARED_CLIENT is None
        or _SHARED_CLIENT.is_closed
        or loop is None
        or _SHARED_CLIENT_LOOP is None
        or _SHARED_CLIENT_LOOP is not loop
        or _SHARED_CLIENT_LOOP.is_closed()
    ):
        _SHARED_CLIENT = httpx.AsyncClient(http2=True, timeout=60.0)
        _SHARED_CLIENT_LOOP = loop
    return _SHARED_CLIENT


class ChatProvider:
    """
    Abstract base class for chat providers.

    All provider implementations must inherit from this class and implement
    the complete and stream_complete methods.
    """

    # Provider-wide access tier: "free" (all models $0), "paid" (all models
    # per-token), or "" (mixed/unknown — derive per-model from cost). Concrete
    # providers override to stamp a uniform tier without per-model logic.
    ACCESS_TIER: str = ""

    def __init__(self, api_key: str | None = None, **kwargs):
        """
        Initialize the provider with an API key and optional configuration.

        Args:
            api_key (str | None): The API key for authentication.
            **kwargs: Additional provider-specific configuration parameters.
        """
        self.api_key = api_key
        # Keyless-instance override (instances overlay, requires_api_key:false):
        # applied centrally so EVERY provider — auch solche mit strikter
        # __init__-Signatur wie KiloProvider(api_key) — den Gate abschalten kann.
        if kwargs.get("REQUIRES_API_KEY") is not None:
            self.REQUIRES_API_KEY = bool(kwargs["REQUIRES_API_KEY"])
        self._async_client: Optional[httpx.AsyncClient] = None
        self._owns_client = True  # False once _get_async_client returns the shared client
        # Additional provider-specific configuration can be handled by subclasses

    async def _get_async_client(self) -> httpx.AsyncClient:
        """Return the process-wide shared AsyncClient (see _shared_async_client).

        Pooled for both throughput and lean footprint: the shared client's
        connection pool + TLS sessions are reused across all requests and
        hosts, so a fresh httpx.AsyncClient (new SSL handshake + native buffer
        set) is NOT allocated per request. The client is not owned by this
        instance; aclose() skips it."""
        client = _shared_async_client()
        self._async_client = client
        self._owns_client = False
        return client

    async def aclose(self):
        """Close the internal httpx.AsyncClient *only* when this instance owns it.

        The base _get_async_client returns a process-wide shared client (see
        _shared_async_client) that must survive per-request closes; subclasses
        that build their own client keep ownership and close normally."""
        if getattr(self, "_owns_client", True) and self._async_client and not self._async_client.is_closed:
            await self._async_client.aclose()

    @classmethod
    def list_models(cls, api_key: str | None = None, **kwargs) -> list[ModelInfo]:
        """
        Standard interface for listing available models.

        Args:
            api_key (str | None): API key if needed for listing models
            **kwargs: Additional provider-specific parameters

        Returns:
            list[ModelInfo]: List of available model info objects
        """
        raise NotImplementedError("Providers must implement list_models")

    def complete(
        self,
        request: ChatCompletionRequest,
        **provider_specific_kwargs
    ) -> ChatCompletionResponse:
        """
        Make a chat completion request.
        """
        async def run_and_close():
            try:
                return await self.acomplete(request, **provider_specific_kwargs)
            finally:
                await self.aclose()
        
        return asyncio.run(run_and_close())

    def stream_complete(
        self,
        request: ChatCompletionRequest,
        **provider_specific_kwargs
    ) -> Iterator[ChatCompletionResponse]:
        """
        Stream a chat completion response.
        """
        async_gen = self.astream_complete(request, **provider_specific_kwargs)
        
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            while True:
                try:
                    yield loop.run_until_complete(async_gen.__anext__())
                except StopAsyncIteration:
                    break
                except Exception:
                    # Re-raise any other exception after cleanup
                    raise
        finally:
            # Properly close the async generator
            async def cleanup():
                try:
                    await async_gen.aclose()
                except Exception:
                    pass
                try:
                    await self.aclose()
                except Exception:
                    pass
            
            loop.run_until_complete(cleanup())
            loop.run_until_complete(loop.shutdown_asyncgens())
            loop.close()

    async def acomplete(
        self,
        request: ChatCompletionRequest,
        **provider_specific_kwargs
    ) -> ChatCompletionResponse:
        """
        Make an async chat completion request.

        Args:
            request (ChatCompletionRequest): The request to make.
            **provider_specific_kwargs: Additional provider-specific parameters.

        Returns:
            ChatCompletionResponse: The completion response.
        """
        raise NotImplementedError(
            "Providers must implement the acomplete method")

    async def astream_complete(
        self,
        request: ChatCompletionRequest,
        **provider_specific_kwargs
    ) -> AsyncIterator[ChatCompletionResponse]:
        """
        Stream an async chat completion response.

        Args:
            request (ChatCompletionRequest): The request to make.
            **provider_specific_kwargs: Additional provider-specific parameters.

        Returns:
            AsyncIterator[ChatCompletionResponse]: An async iterator of response chunks.
        """
        raise NotImplementedError(
            "Providers must implement the astream_complete method")


class EmbeddingRequest:
    """
    A request for embeddings.

    Attributes:
        input (list[str]): The texts to embed.
        model (str | None): The model to use for embedding.
        encoding_format (str): The format to return the embeddings in.
        dimensions (int | None): The number of dimensions the resulting output embeddings should have.
        user (str | None): A unique identifier representing your end-user.
    """

    def __init__(
        self,
        input: list[str],
        model: str | None = None,
        encoding_format: str = "float",
        dimensions: int | None = None,
        user: str | None = None
    ):
        self.input = input
        self.model = model
        self.encoding_format = encoding_format
        self.dimensions = dimensions
        self.user = user


class EmbeddingResponse:
    """
    A response from an embedding request.

    Attributes:
        object (str): The object type, always "list".
        data (list[dict]): The embedding data.
        model (str): The model used for embedding.
        usage (dict): Token usage information.
        provider (str): The provider that generated the response.
        raw_response (Any): The raw response from the provider.
    """

    def __init__(
        self,
        object: str,
        data: list[dict],
        model: str,
        usage: dict,
        provider: str,
        raw_response: Any
    ):
        self.object = object
        self.data = data
        self.model = model
        self.usage = usage
        self.provider = provider
        self.raw_response = raw_response


class EmbeddingProvider:
    """
    Abstract base class for embedding providers.

    All embedding provider implementations must inherit from this class and implement
    the embed method.
    """

    def __init__(self, api_key: str | None = None, **kwargs):
        """
        Initialize the provider with an API key and optional configuration.

        Args:
            api_key (str | None): The API key for authentication.
            **kwargs: Additional provider-specific configuration parameters.
        """
        self.api_key = api_key
        # Keyless-instance override (instances overlay, requires_api_key:false):
        # applied centrally so EVERY provider — auch solche mit strikter
        # __init__-Signatur wie KiloProvider(api_key) — den Gate abschalten kann.
        if kwargs.get("REQUIRES_API_KEY") is not None:
            self.REQUIRES_API_KEY = bool(kwargs["REQUIRES_API_KEY"])
        self._async_client: Optional[httpx.AsyncClient] = None
        # Additional provider-specific configuration can be handled by subclasses

    async def _get_async_client(self) -> httpx.AsyncClient:
        """Get or create the internal httpx.AsyncClient."""
        if self._async_client is None or self._async_client.is_closed:
            self._async_client = httpx.AsyncClient(http2=True, timeout=60.0)
        return self._async_client

    async def aclose(self):
        """Close the internal httpx.AsyncClient if it exists."""
        if self._async_client and not self._async_client.is_closed:
            await self._async_client.aclose()

    @classmethod
    def list_models(cls, **kwargs) -> list[ModelInfo]:
        """
        Standard interface for listing available models.

        Args:
            **kwargs: Additional provider-specific parameters

        Returns:
            list[ModelInfo]: List of available model info objects
        """
        raise NotImplementedError(
            "Embedding providers must implement list_models")

    def embed(
        self,
        request: EmbeddingRequest,
        **provider_specific_kwargs
    ) -> EmbeddingResponse:
        """
        Make an embedding request.
        """
        async def run_and_close():
            try:
                return await self.aembed(request, **provider_specific_kwargs)
            finally:
                await self.aclose()
        
        return asyncio.run(run_and_close())

    async def aembed(
        self,
        request: EmbeddingRequest,
        **provider_specific_kwargs
    ) -> EmbeddingResponse:
        """
        Make an async embedding request.

        Args:
            request (EmbeddingRequest): The request to make.
            **provider_specific_kwargs: Additional provider-specific parameters.

        Returns:
            EmbeddingResponse: The embedding response.
        """
        raise NotImplementedError(
            "Embedding providers must implement the aembed method")


class TTSRequest:
    """
    A request for text-to-speech generation.

    Attributes:
        input (str): The text to convert to speech.
        model (str | None): The model to use for TTS.
        voice (str | None): The voice to use.
        response_format (str): The audio format (mp3, opus, aac, flac, wav, pcm).
        speed (float): The speed of the generated audio (0.25 to 4.0).
        instructions (str | None): Additional instructions for the TTS model.
        language (str | None): Language name (Qwen3-TTS: Auto, Chinese, English,
            Japanese, Korean, German, French, Russian, Portuguese, Spanish,
            Italian) — steuert die Aussprache; ohne das Feld rät das Modell
            (Auto) und liegt bei gemischtem Text daneben.
        stream (bool): Request streamed audio delivery when the backend supports it.
        stream_format (str | None): "audio" (raw bytes) or "sse" (events).
    """

    def __init__(
        self,
        input: str,
        model: str | None = None,
        voice: str | None = None,
        response_format: str = "mp3",
        speed: float = 1.0,
        instructions: str | None = None,
        language: str | None = None,
        stream: bool = False,
        stream_format: str | None = None
    ):
        self.input = input
        self.model = model
        self.voice = voice
        self.response_format = response_format
        self.speed = speed
        self.instructions = instructions
        self.language = language
        self.stream = stream
        self.stream_format = stream_format


class TTSResponse:
    """
    A response from a TTS request.

    Attributes:
        audio_content (bytes): The generated audio content.
        model (str): The model used for generation.
        provider (str): The provider that generated the response.
        content_type (str): The MIME type of the audio content.
        raw_response (Any): The raw response from the provider.
    """

    def __init__(
        self,
        audio_content: bytes,
        model: str,
        provider: str,
        content_type: str = "audio/mpeg",
        raw_response: Any = None
    ):
        self.audio_content = audio_content
        self.model = model
        self.provider = provider
        self.content_type = content_type
        self.raw_response = raw_response


class TTSProvider:
    """
    Abstract base class for TTS providers.

    All TTS provider implementations must inherit from this class and implement
    the generate_speech method.
    """

    def __init__(self, api_key: str | None = None, **kwargs):
        """
        Initialize the provider with an API key and optional configuration.

        Args:
            api_key (str | None): The API key for authentication.
            **kwargs: Additional provider-specific configuration parameters.
        """
        self.api_key = api_key

    @classmethod
    def list_models(cls, api_key: str | None = None, **kwargs) -> list[ModelInfo]:
        """
        Standard interface for listing available TTS models.

        Args:
            api_key (str | None): API key if needed for listing models
            **kwargs: Additional provider-specific parameters

        Returns:
            list[ModelInfo]: List of available model info objects
        """
        return []

    async def _get_async_client(self) -> httpx.AsyncClient:
        """Get or create the internal httpx.AsyncClient."""
        if not hasattr(self, '_async_client') or self._async_client is None or self._async_client.is_closed:
            self._async_client = httpx.AsyncClient(http2=True, timeout=300.0)
        return self._async_client

    async def aclose(self):
        """Close the internal httpx.AsyncClient if it exists."""
        if hasattr(self, '_async_client') and self._async_client and not self._async_client.is_closed:
            await self._async_client.aclose()

    def generate_speech(
        self,
        request: TTSRequest,
        **provider_specific_kwargs
    ) -> TTSResponse:
        """
        Generate speech from text.
        """
        async def run_and_close():
            try:
                return await self.agenerate_speech(request, **provider_specific_kwargs)
            finally:
                await self.aclose()
        
        return asyncio.run(run_and_close())

    async def agenerate_speech(
        self,
        request: TTSRequest,
        **provider_specific_kwargs
    ) -> TTSResponse:
        """
        Generate speech from text asynchronously.

        Args:
            request (TTSRequest): The request to make.
            **provider_specific_kwargs: Additional provider-specific parameters.

        Returns:
            TTSResponse: The TTS response with audio content.

        Raises:
            Exception: If the request fails.
        """
        raise NotImplementedError(
            "TTS providers must implement the agenerate_speech method")

    async def astream_speech(
        self,
        request: TTSRequest,
        **provider_specific_kwargs
    ):
        """Stream speech audio chunks as they are synthesized.

        Async generator yielding raw audio bytes. Default fallback: buffer the
        full agenerate_speech response and yield it as ONE chunk — providers
        without native streaming stay usable through the same seam, they just
        don't get earlier audio. Override for true chunked streaming.
        """
        response = await self.agenerate_speech(request, **provider_specific_kwargs)
        yield response.audio_content


class STTRequest:
    """
    A request for speech-to-text transcription.

    Attributes:
        file (str | bytes): The audio file path or content to transcribe.
        model (str | None): The model to use for transcription.
        language (str | None): The language of the audio (ISO-639-1 format).
        prompt (str | None): Optional text to guide the model's style.
        response_format (str): The format of the transcript output.
        temperature (float): Sampling temperature (0 to 1).
        timestamp_granularities (list[str] | None): Timestamp granularities.
    """

    def __init__(
        self,
        file: str | bytes,
        model: str | None = None,
        language: str | None = None,
        prompt: str | None = None,
        response_format: str = "json",
        temperature: float = 0.0,
        timestamp_granularities: list[str] | None = None
    ):
        self.file = file
        self.model = model
        self.language = language
        self.prompt = prompt
        self.response_format = response_format
        self.temperature = temperature
        self.timestamp_granularities = timestamp_granularities


class STTResponse:
    """
    A response from an STT request.

    Attributes:
        text (str): The transcribed text.
        model (str): The model used for transcription.
        provider (str): The provider that generated the response.
        language (str | None): Detected or specified language.
        duration (float | None): Duration of the audio in seconds.
        segments (list[dict] | None): Detailed segments with timestamps.
        raw_response (Any): The raw response from the provider.
    """

    def __init__(
        self,
        text: str,
        model: str,
        provider: str,
        language: str | None = None,
        duration: float | None = None,
        segments: list[dict] | None = None,
        raw_response: Any = None
    ):
        self.text = text
        self.model = model
        self.provider = provider
        self.language = language
        self.duration = duration
        self.segments = segments
        self.raw_response = raw_response


class STTProvider:
    """
    Abstract base class for STT providers.

    All STT provider implementations must inherit from this class and implement
    the transcribe method.
    """

    def __init__(self, api_key: str | None = None, **kwargs):
        """
        Initialize the provider with an API key and optional configuration.

        Args:
            api_key (str | None): The API key for authentication.
            **kwargs: Additional provider-specific configuration parameters.
        """
        self.api_key = api_key

    @classmethod
    def list_models(cls, api_key: str | None = None, **kwargs) -> list[ModelInfo]:
        """
        Standard interface for listing available STT models.

        Args:
            api_key (str | None): API key if needed for listing models
            **kwargs: Additional provider-specific parameters

        Returns:
            list[ModelInfo]: List of available model info objects
        """
        return []

    async def _get_async_client(self) -> httpx.AsyncClient:
        """Get or create the internal httpx.AsyncClient."""
        if not hasattr(self, '_async_client') or self._async_client is None or self._async_client.is_closed:
            self._async_client = httpx.AsyncClient(http2=True, timeout=300.0)
        return self._async_client

    async def aclose(self):
        """Close the internal httpx.AsyncClient if it exists."""
        if hasattr(self, '_async_client') and self._async_client and not self._async_client.is_closed:
            await self._async_client.aclose()

    def transcribe(
        self,
        request: STTRequest,
        **provider_specific_kwargs
    ) -> STTResponse:
        """
        Transcribe audio to text.
        """
        async def run_and_close():
            try:
                return await self.atranscribe(request, **provider_specific_kwargs)
            finally:
                await self.aclose()
        
        return asyncio.run(run_and_close())

    async def atranscribe(
        self,
        request: STTRequest,
        **provider_specific_kwargs
    ) -> STTResponse:
        """
        Transcribe audio to text asynchronously.

        Args:
            request (STTRequest): The request to make.
            **provider_specific_kwargs: Additional provider-specific parameters.

        Returns:
            STTResponse: The STT response with transcribed text.

        Raises:
            Exception: If the request fails.
        """
        raise NotImplementedError(
            "STT providers must implement the atranscribe method")
