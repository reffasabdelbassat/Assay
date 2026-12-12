"""Provider adapter factory."""

from assay.providers.base import Provider
from assay.plugins import load_entrypoint_plugins, provider_factory


def create_provider(name: str, *, timeout_seconds: float = 60.0) -> Provider:
    """Load only the optional SDK for the requested provider."""
    load_entrypoint_plugins("assay.providers")
    normalized = name.strip().lower()
    custom_factory = provider_factory(normalized)
    if custom_factory is not None:
        provider = custom_factory(timeout_seconds=timeout_seconds)
        if not isinstance(provider, Provider):
            raise TypeError(f"Provider plugin {normalized!r} must return a Provider instance")
        return provider
    if normalized == "anthropic":
        from assay.providers.anthropic import AnthropicProvider

        return AnthropicProvider(timeout_seconds=timeout_seconds)
    if normalized == "openai":
        from assay.providers.openai import OpenAIProvider

        return OpenAIProvider(timeout_seconds=timeout_seconds)
    if normalized == "google":
        from assay.providers.google import GoogleProvider

        return GoogleProvider(timeout_seconds=timeout_seconds)
    if normalized == "ollama":
        from assay.providers.ollama import OllamaProvider

        return OllamaProvider(timeout_seconds=timeout_seconds)
    raise ValueError(f"Unsupported provider: {name}")
