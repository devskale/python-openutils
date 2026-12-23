"""
Provider implementations for different LLM services.
"""
from .mistral import MistralProvider
from .anthropic import AnthropicProvider
from .minimax import MiniMaxProvider
from .openai import OpenAIProvider
from .openai_tts import OpenAITTSProvider
from .ollama import OllamaProvider
from .ollama_embedding import OllamaEmbeddingProvider
from .openai_compat_embedding import OpenAICompatEmbeddingProvider
from .openrouter import OpenRouterProvider
from .arli import ArliAIProvider
from .internlm import InternLMProvider
from .stepfun import StepFunProvider
from .sambanova import SambanovaProvider
from .upstage import UpstageProvider
from .ngc import NGCProvider
from .cloudflare import CloudflareProvider
from .chutes import ChutesProvider
from .opencode import OpenCodeProvider
from .kilo import KiloProvider
from .pollinations import PollinationsProvider
from .zai import ZAIProvider, ZAICodeProvider

# Import providers with optional dependencies
try:
    from .tu import TUProvider, TUStagingProvider
    from .tu_embedding import TuAIEmbeddingProvider
    from .tu_tts import TuAITTSProvider
    from .tu_stt import TuAISTTProvider
    HAS_TU = True
except ImportError:
    HAS_TU = False

# Import other providers with optional dependencies
try:
    from .huggingface import HuggingFaceProvider  # noqa: F401
    HAS_HUGGINGFACE = True
except ImportError:
    HAS_HUGGINGFACE = False

try:
    from .cohere import CohereProvider  # noqa: F401
    HAS_COHERE = True
except ImportError:
    HAS_COHERE = False

try:
    from .moonshot import MoonshotProvider  # noqa: F401
    HAS_MOONSHOT = True
except ImportError:
    HAS_MOONSHOT = False

try:
    from .groq import GroqProvider  # noqa: F401
    HAS_GROQ = True
except ImportError:
    HAS_GROQ = False

try:
    from .ai21 import AI21Provider  # noqa: F401
    HAS_AI21 = True
except ImportError:
    HAS_AI21 = False

# Import all provider classes here so they can be easily imported from uniinfer.providers
__all__ = [
    'MistralProvider',
    'AnthropicProvider',
    'MiniMaxProvider',
    'OpenAIProvider',
    'OpenAITTSProvider',
    'OllamaProvider',
    'OllamaEmbeddingProvider',
    'OpenAICompatEmbeddingProvider',
    'OpenRouterProvider',
    'ArliAIProvider',
    'InternLMProvider',
    'StepFunProvider',
    'SambanovaProvider',
    'UpstageProvider',
    'NGCProvider',
    'CloudflareProvider',
    'ChutesProvider',
    'KiloProvider',
    'PollinationsProvider',
    'ZAIProvider',
    'ZAICodeProvider',
    'TUProvider',
    'TuAIEmbeddingProvider',
    'TuAITTSProvider',
    'TuAISTTProvider',
    'TUStagingProvider',
]

# Add optional providers to __all__ if available
if HAS_HUGGINGFACE:
    __all__.append('HuggingFaceProvider')

if HAS_COHERE:
    __all__.append('CohereProvider')

if HAS_MOONSHOT:
    __all__.append('MoonshotProvider')

if HAS_GROQ:
    __all__.append('GroqProvider')

if HAS_AI21:
    __all__.append('AI21Provider')

# GeminiProvider is intentionally NOT imported here — it pulls in google-genai
# which is very slow to import (~50s). It is exposed lazily via the package
# __getattr__ / ProviderFactory.register_lazy. Import it directly from
# uniinfer.providers.gemini if you need the class.
