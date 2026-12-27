"""VSL Text-to-Gloss plug-and-play inference package."""

from .config import (
    DEFAULT_BASE_MODEL,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_MAX_PROMPT_LENGTH,
    DEFAULT_MODEL_VARIANT,
    DEFAULT_TOP_K,
    SUPPORTED_VARIANTS,
    SYSTEM_PROMPT_RAG,
    VSLConfig,
)
from .oov_fallback import VSLOOVFallback
from .pipeline import TranslationResult, VSLTranslator
from .retriever import VSLRetriever

__version__ = "1.0.0"

__all__ = [
    "VSLTranslator",
    "TranslationResult",
    "VSLConfig",
    "VSLRetriever",
    "VSLOOVFallback",
    "DEFAULT_MODEL_VARIANT",
    "DEFAULT_BASE_MODEL",
    "DEFAULT_TOP_K",
    "DEFAULT_MAX_NEW_TOKENS",
    "DEFAULT_MAX_PROMPT_LENGTH",
    "SUPPORTED_VARIANTS",
    "SYSTEM_PROMPT_RAG",
    "__version__",
]
