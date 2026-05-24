"""Model mutation helpers for PEFT adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from peft_framework.config.schema import AdapterConfig

from .base import AdapterError, AdapterRegistry


@dataclass(frozen=True)
class AdapterApplicationResult:
    model: Any
    active_adapter: str | None
    attached_adapters: tuple[str, ...]


def apply_adapters(
    model: Any,
    adapters: list[AdapterConfig],
    registry: AdapterRegistry,
) -> AdapterApplicationResult:
    """Attach enabled PEFT adapters to a model.

    PEFT initializes the first adapter through `get_peft_model`. Additional
    adapters are attached via `model.add_adapter` when available.
    """
    enabled_adapters = [adapter for adapter in adapters if adapter.enabled]
    if not enabled_adapters:
        return AdapterApplicationResult(model=model, active_adapter=None, attached_adapters=())

    try:
        from peft import get_peft_model
    except ImportError as exc:
        raise AdapterError("peft is required to attach adapters") from exc

    attached: list[str] = []
    first = enabled_adapters[0]
    model = get_peft_model(model, registry.create(first), adapter_name=first.name)
    attached.append(first.name)

    for adapter in enabled_adapters[1:]:
        if not hasattr(model, "add_adapter"):
            raise AdapterError("Current PEFT model does not support adding multiple adapters")
        model.add_adapter(adapter.name, registry.create(adapter))
        attached.append(adapter.name)

    active_adapter = attached[0]
    if hasattr(model, "set_adapter"):
        model.set_adapter(active_adapter)

    return AdapterApplicationResult(
        model=model,
        active_adapter=active_adapter,
        attached_adapters=tuple(attached),
    )
