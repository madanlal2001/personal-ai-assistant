"""
Shared building blocks for LLM provider implementations.

Concrete providers (e.g. OllamaProvider) implement the LLMProvider
interface defined in app.core.interfaces. This module holds small
pieces that are common across providers but don't belong in the
interface itself.
"""

from __future__ import annotations


class ModelProviderError(RuntimeError):
    """Raised when a provider cannot fulfill a chat/list-models request."""
