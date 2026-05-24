"""Typed configuration schema for PEFT experiments."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Raised when an experiment config is invalid."""


@dataclass(frozen=True)
class ModelConfig:
    name_or_path: str
    dtype: str = "float16"
    device_map: str | dict[str, Any] | None = "auto"
    trust_remote_code: bool = True
    load_in_4bit: bool = False
    tokenizer_name_or_path: str | None = None


@dataclass(frozen=True)
class DatasetConfig:
    source: str
    name: str | None = None
    split: str = "train"
    text_field: str = "text"
    prompt_field: str | None = None
    answer_field: str | None = None
    validation_split: str | None = None
    max_length: int = 256
    preprocessing: dict[str, Any] = field(default_factory=dict)
    subset_size: int | None = None
    eval_subset_size: int | None = None
    test_size: float = 0.1


@dataclass(frozen=True)
class TrainingConfig:
    output_dir: str = "runs/default"
    batch_size: int = 1
    gradient_accumulation_steps: int = 1
    learning_rate: float = 2e-4
    max_steps: int = 100
    num_train_epochs: float = 1.0
    eval_steps: int = 50
    logging_steps: int = 10
    save_steps: int = 0
    warmup_ratio: float = 0.0
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    fp16: bool = True
    bf16: bool = False


@dataclass(frozen=True)
class AdapterConfig:
    name: str
    type: str
    enabled: bool = True
    trainable: bool = True
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RuntimeConfig:
    smoke_mode: bool = False
    smoke_dataset_size: int = 8
    smoke_max_steps: int = 2
    seed: int = 42
    log_level: str = "INFO"
    report_to: str = "none"
    artifact_dir: str = "artifacts"
    save_artifacts: bool = True
    adapter_strategy: str = "separate"


@dataclass(frozen=True)
class ExperimentConfig:
    model: ModelConfig
    dataset: DatasetConfig
    datasets: list[DatasetConfig] = field(default_factory=list)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    peft_adapters: list[AdapterConfig] = field(default_factory=list)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    def validate(self) -> "ExperimentConfig":
        if not self.model.name_or_path:
            raise ConfigError("model.name_or_path must be set")
        datasets = self.datasets or [self.dataset]
        if not datasets:
            raise ConfigError("dataset.source or datasets must be set")
        for idx, dataset in enumerate(datasets):
            label = dataset.name or f"datasets[{idx}]"
            if not dataset.source:
                raise ConfigError(f"{label}.source must be set")
            if dataset.max_length < 2:
                raise ConfigError(f"{label}.max_length must be >= 2")
            if not 0 < dataset.test_size < 1:
                raise ConfigError(f"{label}.test_size must be between 0 and 1")
        if self.training.batch_size < 1:
            raise ConfigError("training.batch_size must be >= 1")
        if self.training.learning_rate <= 0:
            raise ConfigError("training.learning_rate must be > 0")
        if self.training.max_steps < 1 and self.training.num_train_epochs <= 0:
            raise ConfigError("training.max_steps or training.num_train_epochs must be positive")
        if self.runtime.adapter_strategy not in {"separate", "combined"}:
            raise ConfigError("runtime.adapter_strategy must be 'separate' or 'combined'")

        adapter_names = [adapter.name for adapter in self.peft_adapters if adapter.enabled]
        if len(adapter_names) != len(set(adapter_names)):
            raise ConfigError("peft_adapters names must be unique")
        for adapter in self.peft_adapters:
            if not adapter.name:
                raise ConfigError("each adapter must define a name")
            if not adapter.type:
                raise ConfigError(f"adapter {adapter.name!r} must define a type")
        return self

    def resolved_for_runtime(self) -> "ExperimentConfig":
        """Apply runtime modifiers such as smoke mode without mutating the base config."""
        if not self.runtime.smoke_mode:
            return self

        def smoke_dataset(dataset: DatasetConfig) -> DatasetConfig:
            return replace(
                dataset,
                subset_size=self.runtime.smoke_dataset_size,
                eval_subset_size=max(1, min(self.runtime.smoke_dataset_size, 4)),
                max_length=min(dataset.max_length, 128),
            )

        active_smoke_dataset = smoke_dataset(self.dataset)
        smoke_datasets = [smoke_dataset(dataset) for dataset in self.datasets]
        smoke_training = replace(
            self.training,
            max_steps=self.runtime.smoke_max_steps,
            logging_steps=1,
            eval_steps=max(1, self.runtime.smoke_max_steps),
            save_steps=0,
        )
        return replace(
            self,
            dataset=active_smoke_dataset,
            datasets=smoke_datasets,
            training=smoke_training,
        ).validate()

    @property
    def artifact_path(self) -> Path:
        return Path(self.runtime.artifact_dir)
