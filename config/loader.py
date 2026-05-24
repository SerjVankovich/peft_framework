"""YAML config loading for PEFT experiments."""

from __future__ import annotations

from dataclasses import fields, is_dataclass, replace
from pathlib import Path
from typing import Any, TypeVar

from .schema import (
    AdapterConfig,
    ConfigError,
    DatasetConfig,
    ExperimentConfig,
    ModelConfig,
    RuntimeConfig,
    TrainingConfig,
)

T = TypeVar("T")


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise ConfigError("PyYAML is required to load YAML configs. Install dependencies from src/requirements.txt.") from exc

    with path.open("r", encoding="utf-8") as config_file:
        data = yaml.safe_load(config_file) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"Config file {path} must contain a YAML mapping at the top level")
    return data


def _strict_dataclass(cls: type[T], values: dict[str, Any], section: str) -> T:
    if not is_dataclass(cls):
        raise TypeError(f"{cls} is not a dataclass")
    allowed = {field.name for field in fields(cls)}
    unknown = set(values) - allowed
    if unknown:
        unknown_text = ", ".join(sorted(unknown))
        raise ConfigError(f"Unknown keys in {section}: {unknown_text}")
    try:
        return cls(**values)
    except TypeError as exc:
        raise ConfigError(f"Invalid {section} section: {exc}") from exc


def from_mapping(data: dict[str, Any]) -> ExperimentConfig:
    required = {"model"}
    missing = required - set(data)
    if missing:
        raise ConfigError(f"Missing required config sections: {', '.join(sorted(missing))}")
    if "dataset" not in data and "datasets" not in data:
        raise ConfigError("Missing required config section: dataset or datasets")

    allowed = {"model", "dataset", "datasets", "training", "peft_adapters", "runtime"}
    unknown = set(data) - allowed
    if unknown:
        raise ConfigError(f"Unknown top-level config sections: {', '.join(sorted(unknown))}")

    model = _strict_dataclass(ModelConfig, data["model"] or {}, "model")
    dataset_items = data.get("datasets") or []
    if not isinstance(dataset_items, list):
        raise ConfigError("datasets must be a list")
    datasets = [
        _strict_dataclass(DatasetConfig, dataset or {}, f"datasets[{idx}]")
        for idx, dataset in enumerate(dataset_items)
    ]
    dataset = _strict_dataclass(DatasetConfig, data["dataset"] or {}, "dataset") if "dataset" in data else datasets[0]
    training = _strict_dataclass(TrainingConfig, data.get("training") or {}, "training")
    runtime = _strict_dataclass(RuntimeConfig, data.get("runtime") or {}, "runtime")

    adapter_items = data.get("peft_adapters") or []
    if not isinstance(adapter_items, list):
        raise ConfigError("peft_adapters must be a list")
    adapters = [
        _strict_dataclass(AdapterConfig, adapter or {}, f"peft_adapters[{idx}]")
        for idx, adapter in enumerate(adapter_items)
    ]

    return ExperimentConfig(
        model=model,
        dataset=dataset,
        datasets=datasets,
        training=training,
        peft_adapters=adapters,
        runtime=runtime,
    ).validate()


def _resolve_dataset_source(dataset: DatasetConfig, config_path: Path) -> DatasetConfig:
    """Resolve relative local dataset files against the config file directory."""
    source = Path(dataset.source).expanduser()
    if source.is_absolute() or source.exists():
        return dataset

    candidates = [
        (config_path.parent / source).resolve(),
        (config_path.parent.parent / source).resolve(),
    ]
    candidate = next((path for path in candidates if path.exists()), None)
    if candidate is None:
        return dataset

    return replace(dataset, source=str(candidate))


def _resolve_local_dataset_source(config: ExperimentConfig, config_path: Path) -> ExperimentConfig:
    """Resolve relative local dataset files against the config file directory."""
    dataset = _resolve_dataset_source(config.dataset, config_path)
    datasets = [_resolve_dataset_source(item, config_path) for item in config.datasets]
    return replace(config, dataset=dataset, datasets=datasets)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an experiment config from a YAML file."""
    config_path = Path(path).expanduser()
    if not config_path.exists():
        raise ConfigError(f"Config file does not exist: {config_path}")
    config = from_mapping(_load_yaml(config_path))
    return _resolve_local_dataset_source(config, config_path.resolve())
