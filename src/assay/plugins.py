"""Lightweight registries for custom Assay providers and scorers."""

from __future__ import annotations

from collections.abc import Callable
from importlib.metadata import entry_points
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from assay.providers.base import Provider
    from assay.scorers.base import Scorer

ProviderFactory = Callable[..., "Provider"]
ScorerFactory = Callable[[dict[str, Any]], "Scorer"]

_PROVIDER_FACTORIES: dict[str, ProviderFactory] = {}
_SCORER_FACTORIES: dict[str, ScorerFactory] = {}
_LOADED_ENTRYPOINT_GROUPS: set[str] = set()


def register_provider(name: str, factory: ProviderFactory, *, replace: bool = False) -> None:
    """Register a provider factory that accepts ``timeout_seconds`` and returns a Provider."""
    _register(_PROVIDER_FACTORIES, name, factory, replace=replace, kind="provider")


def register_scorer(name: str, factory: ScorerFactory, *, replace: bool = False) -> None:
    """Register a scorer factory that accepts its YAML options as a dictionary."""
    _register(_SCORER_FACTORIES, name, factory, replace=replace, kind="scorer")


def _register(registry: dict[str, Any], name: str, factory: Any, *, replace: bool, kind: str) -> None:
    normalized = name.strip().lower()
    if not normalized:
        raise ValueError(f"A {kind} plugin name cannot be empty")
    if normalized in registry and not replace:
        raise ValueError(f"A {kind} plugin named {normalized!r} is already registered")
    registry[normalized] = factory


def provider_factory(name: str) -> ProviderFactory | None:
    """Get a previously registered custom provider factory, if present."""
    return _PROVIDER_FACTORIES.get(name.strip().lower())


def scorer_factory(name: str) -> ScorerFactory | None:
    """Get a previously registered custom scorer factory, if present."""
    return _SCORER_FACTORIES.get(name.strip().lower())


def load_entrypoint_plugins(group: str) -> None:
    """Load installed factories from ``assay.providers`` or ``assay.scorers`` entry points."""
    if group not in {"assay.providers", "assay.scorers"}:
        raise ValueError(f"Unsupported Assay plugin entry-point group: {group}")
    if group in _LOADED_ENTRYPOINT_GROUPS:
        return
    registry = _PROVIDER_FACTORIES if group == "assay.providers" else _SCORER_FACTORIES
    for entry_point in entry_points(group=group):
        normalized = entry_point.name.strip().lower()
        if normalized in registry:
            continue
        factory = entry_point.load()
        _register(registry, normalized, factory, replace=False, kind="provider" if group.endswith("providers") else "scorer")
    _LOADED_ENTRYPOINT_GROUPS.add(group)
