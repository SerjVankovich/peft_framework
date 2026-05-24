"""Registry and builders for PEFT adapter configurations."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from peft_framework.config.schema import AdapterConfig


class AdapterError(ValueError):
    """Raised when adapter creation or attachment fails."""


AdapterBuilder = Callable[[AdapterConfig], Any]


@dataclass
class AdapterRegistry:
    """Maps adapter type names to builder functions."""

    _builders: dict[str, AdapterBuilder]

    def __init__(self) -> None:
        self._builders = {}

    def register(self, adapter_type: str, builder: AdapterBuilder) -> None:
        normalized = adapter_type.lower()
        if normalized in self._builders:
            raise AdapterError(f"Adapter type already registered: {adapter_type}")
        self._builders[normalized] = builder

    def create(self, adapter: AdapterConfig) -> Any:
        normalized = adapter.type.lower()
        try:
            builder = self._builders[normalized]
        except KeyError as exc:
            known = ", ".join(sorted(self._builders)) or "<none>"
            raise AdapterError(f"Unknown adapter type {adapter.type!r}. Known types: {known}") from exc
        return builder(adapter)

    def known_types(self) -> tuple[str, ...]:
        return tuple(sorted(self._builders))


def _task_type():
    try:
        from peft import TaskType
    except ImportError as exc:
        raise AdapterError("peft is required to create adapter configs") from exc
    return TaskType.CAUSAL_LM


def _build_lora(adapter: AdapterConfig) -> Any:
    try:
        from peft import LoraConfig
    except ImportError as exc:
        raise AdapterError("peft is required to create LoRA configs") from exc
    params = dict(adapter.params)
    params.setdefault("r", 8)
    params.setdefault("lora_alpha", 16)
    params.setdefault("lora_dropout", 0.05)
    params.setdefault("bias", "none")
    params.setdefault("task_type", _task_type())
    return LoraConfig(**params)


def _build_adalora(adapter: AdapterConfig) -> Any:
    try:
        from peft import AdaLoraConfig
    except ImportError as exc:
        raise AdapterError("peft is required to create AdaLoRA configs") from exc
    params = dict(adapter.params)
    params.setdefault("init_r", 16)
    params.setdefault("target_r", 8)
    params.setdefault("beta1", 0.85)
    params.setdefault("beta2", 0.85)
    params.setdefault("task_type", _task_type())
    return AdaLoraConfig(**params)


def _build_ia3(adapter: AdapterConfig) -> Any:
    try:
        from peft import IA3Config
    except ImportError as exc:
        raise AdapterError("peft is required to create IA3 configs") from exc
    params = dict(adapter.params)
    params.setdefault("task_type", _task_type())
    return IA3Config(**params)


def _build_prefix_tuning(adapter: AdapterConfig) -> Any:
    try:
        from peft import PrefixTuningConfig
    except ImportError as exc:
        raise AdapterError("peft is required to create Prefix Tuning configs") from exc
    params = dict(adapter.params)
    params.setdefault("num_virtual_tokens", 16)
    params.setdefault("task_type", _task_type())
    return PrefixTuningConfig(**params)


def _build_dora(adapter: AdapterConfig) -> Any:
    """DoRA: Weight-Decomposed Low-Rank Adaptation.

    Uses LoraConfig with use_dora=True. Decomposes weights into magnitude
    and direction components, applying low-rank updates only to direction.
    """
    try:
        from peft import LoraConfig
    except ImportError as exc:
        raise AdapterError("peft is required to create DoRA configs") from exc
    params = dict(adapter.params)
    params.setdefault("r", 8)
    params.setdefault("lora_alpha", 16)
    params.setdefault("lora_dropout", 0.05)
    params.setdefault("bias", "none")
    params.setdefault("use_dora", True)
    params.setdefault("task_type", _task_type())
    return LoraConfig(**params)


def _build_lora_plus(adapter: AdapterConfig) -> Any:
    """LoRA+: Different learning rates for A and B matrices.

    LoRA+ requires lora_plus_lr_ratio to be set via TrainingArguments,
    not via LoraConfig in PEFT v0.19. This builder returns a standard
    LoraConfig; the lr ratio must be applied at the trainer level.
    """
    try:
        from peft import LoraConfig
    except ImportError as exc:
        raise AdapterError("peft is required to create LoRA+ configs") from exc
    params = dict(adapter.params)
    # Remove lora_plus_lr_ratio if present — not supported by LoraConfig in peft<0.20
    params.pop("lora_plus_lr_ratio", None)
    params.setdefault("r", 8)
    params.setdefault("lora_alpha", 16)
    params.setdefault("lora_dropout", 0.05)
    params.setdefault("bias", "none")
    params.setdefault("task_type", _task_type())
    return LoraConfig(**params)


def _build_rslora(adapter: AdapterConfig) -> Any:
    """RS-LoRA: Random Seed LoRA with rank-stabilized scaling.

    Uses LoraConfig with use_rslora=True. Scaling factor alpha/sqrt(r)
    instead of alpha/r stabilizes training across different ranks.
    """
    try:
        from peft import LoraConfig
    except ImportError as exc:
        raise AdapterError("peft is required to create RS-LoRA configs") from exc
    params = dict(adapter.params)
    params.setdefault("r", 8)
    params.setdefault("lora_alpha", 16)
    params.setdefault("lora_dropout", 0.05)
    params.setdefault("bias", "none")
    params.setdefault("use_rslora", True)
    params.setdefault("task_type", _task_type())
    return LoraConfig(**params)


def _build_pissa(adapter: AdapterConfig) -> Any:
    """PiSSA: Principal Singular values and Singular vectors Adaptation.

    Uses LoraConfig with init_lora_weights="pissa". Initializes LoRA
    matrices with principal components of pre-trained weights for faster
    convergence and better performance.
    """
    try:
        from peft import LoraConfig
    except ImportError as exc:
        raise AdapterError("peft is required to create PiSSA configs") from exc
    params = dict(adapter.params)
    params.setdefault("r", 8)
    params.setdefault("lora_alpha", 16)
    params.setdefault("lora_dropout", 0.05)
    params.setdefault("bias", "none")
    params.setdefault("init_lora_weights", "pissa")
    params.setdefault("task_type", _task_type())
    return LoraConfig(**params)


def _build_vera(adapter: AdapterConfig) -> Any:
    """VeRA: Vector-based Random Adaptation.

    Uses VeRA config. Only two small vectors per layer are trained
    (d and b), while random projections remain frozen. Extremely
    parameter-efficient: ~0.01% of full model size.
    """
    try:
        from peft import VeraConfig
    except ImportError as exc:
        raise AdapterError("peft is required to create VeRA configs") from exc
    params = dict(adapter.params)
    params.setdefault("r", 8)
    params.setdefault("vera_dropout", 0.05)
    params.setdefault("task_type", _task_type())
    return VeraConfig(**params)


def get_adapter_registry() -> AdapterRegistry:
    registry = AdapterRegistry()
    # LoRA family
    registry.register("lora", _build_lora)
    registry.register("qlora", _build_lora)
    registry.register("dora", _build_dora)
    registry.register("lora_plus", _build_lora_plus)
    registry.register("rslora", _build_rslora)
    registry.register("pissa", _build_pissa)
    # Adaptive methods
    registry.register("adalora", _build_adalora)
    # Ultra-lightweight
    registry.register("vera", _build_vera)
    registry.register("ia3", _build_ia3)
    registry.register("prefix_tuning", _build_prefix_tuning)
    registry.register("prefix", _build_prefix_tuning)
    return registry