"""Tests for config schema validation."""

import pytest

from peft_framework.config.schema import (
    DatasetConfig,
    TrainingConfig,
    ExperimentConfig,
    ModelConfig,
    RuntimeConfig,
    AdapterConfig,
    ConfigError,
)


def base_config() -> ExperimentConfig:
    return ExperimentConfig(
        model=ModelConfig(name_or_path="tiny-model"),
        dataset=DatasetConfig(source="data.jsonl"),
        training=TrainingConfig(batch_size=2, learning_rate=0.001, max_steps=5),
        runtime=RuntimeConfig(seed=7),
    )


def test_validate_passes_for_valid_config():
    config = base_config()
    assert config.validate() is config


def test_validate_rejects_empty_model_name():
    config = base_config()
    bad = ExperimentConfig(
        model=ModelConfig(name_or_path=""),
        dataset=DatasetConfig(source="data.jsonl"),
    )
    with pytest.raises(ConfigError, match="model.name_or_path"):
        bad.validate()


def test_validate_rejects_empty_dataset_source():
    config = base_config()
    bad = ExperimentConfig(
        model=ModelConfig(name_or_path="model"),
        dataset=DatasetConfig(source=""),
    )
    with pytest.raises(ConfigError, match="source"):
        bad.validate()


def test_validate_rejects_datasets_without_source():
    config = base_config()
    bad = ExperimentConfig(
        model=ModelConfig(name_or_path="model"),
        dataset=DatasetConfig(source="valid.jsonl"),
        datasets=[DatasetConfig(source="")],
    )
    with pytest.raises(ConfigError, match="source"):
        bad.validate()


def test_validate_rejects_too_small_max_length():
    config = base_config()
    bad = ExperimentConfig(
        model=ModelConfig(name_or_path="model"),
        dataset=DatasetConfig(source="valid.jsonl", max_length=1),
    )
    with pytest.raises(ConfigError, match="max_length"):
        bad.validate()


def test_validate_rejects_invalid_test_size():
    config = base_config()
    bad = ExperimentConfig(
        model=ModelConfig(name_or_path="model"),
        dataset=DatasetConfig(source="valid.jsonl", test_size=1.5),
    )
    with pytest.raises(ConfigError, match="test_size"):
        bad.validate()


def test_validate_rejects_zero_test_size():
    config = base_config()
    bad = ExperimentConfig(
        model=ModelConfig(name_or_path="model"),
        dataset=DatasetConfig(source="valid.jsonl", test_size=0.0),
    )
    with pytest.raises(ConfigError, match="test_size"):
        bad.validate()


def test_validate_rejects_batch_size_zero():
    config = base_config()
    bad = ExperimentConfig(
        model=ModelConfig(name_or_path="model"),
        dataset=DatasetConfig(source="valid.jsonl"),
        training=TrainingConfig(batch_size=0, learning_rate=0.001, max_steps=5),
    )
    with pytest.raises(ConfigError, match="batch_size"):
        bad.validate()


def test_validate_rejects_zero_learning_rate():
    config = base_config()
    bad = ExperimentConfig(
        model=ModelConfig(name_or_path="model"),
        dataset=DatasetConfig(source="valid.jsonl"),
        training=TrainingConfig(batch_size=2, learning_rate=0.0, max_steps=5),
    )
    with pytest.raises(ConfigError, match="learning_rate"):
        bad.validate()


def test_validate_rejects_negative_learning_rate():
    config = base_config()
    bad = ExperimentConfig(
        model=ModelConfig(name_or_path="model"),
        dataset=DatasetConfig(source="valid.jsonl"),
        training=TrainingConfig(batch_size=2, learning_rate=-0.001, max_steps=5),
    )
    with pytest.raises(ConfigError, match="learning_rate"):
        bad.validate()


def test_validate_rejects_no_steps_and_no_epochs():
    config = base_config()
    bad = ExperimentConfig(
        model=ModelConfig(name_or_path="model"),
        dataset=DatasetConfig(source="valid.jsonl"),
        training=TrainingConfig(
            batch_size=2, learning_rate=0.001, max_steps=0, num_train_epochs=0.0
        ),
    )
    with pytest.raises(ConfigError, match="max_steps"):
        bad.validate()


def test_validate_rejects_invalid_adapter_strategy():
    config = base_config()
    bad = ExperimentConfig(
        model=ModelConfig(name_or_path="model"),
        dataset=DatasetConfig(source="valid.jsonl"),
        runtime=RuntimeConfig(adapter_strategy="invalid"),
    )
    with pytest.raises(ConfigError, match="adapter_strategy"):
        bad.validate()


def test_validate_rejects_duplicate_adapter_names():
    config = base_config()
    bad = ExperimentConfig(
        model=ModelConfig(name_or_path="model"),
        dataset=DatasetConfig(source="valid.jsonl"),
        peft_adapters=[
            AdapterConfig(name="dup", type="lora"),
            AdapterConfig(name="dup", type="ia3"),
        ],
    )
    with pytest.raises(ConfigError, match="names must be unique"):
        bad.validate()


def test_validate_rejects_adapter_without_name():
    config = base_config()
    bad = ExperimentConfig(
        model=ModelConfig(name_or_path="model"),
        dataset=DatasetConfig(source="valid.jsonl"),
        peft_adapters=[AdapterConfig(name="", type="lora")],
    )
    with pytest.raises(ConfigError, match="must define a name"):
        bad.validate()


def test_validate_rejects_adapter_without_type():
    config = base_config()
    bad = ExperimentConfig(
        model=ModelConfig(name_or_path="model"),
        dataset=DatasetConfig(source="valid.jsonl"),
        peft_adapters=[AdapterConfig(name="x", type="")],
    )
    with pytest.raises(ConfigError, match="must define a type"):
        bad.validate()


def test_validate_passes_with_datasets_list():
    """When datasets list is used instead of single dataset, should pass."""
    config = ExperimentConfig(
        model=ModelConfig(name_or_path="model"),
        dataset=DatasetConfig(source="fallback.jsonl"),
        datasets=[
            DatasetConfig(source="data1.jsonl"),
            DatasetConfig(source="data2.jsonl"),
        ],
        training=TrainingConfig(batch_size=2, learning_rate=0.001, max_steps=5),
    )
    assert config.validate() is config


def test_resolved_for_runtime_smoke_off_returns_self():
    config = base_config()
    config_no_smoke = config
    assert config_no_smoke.resolved_for_runtime() is config_no_smoke


def test_resolved_for_runtime_smoke_on_changes_training():
    config = base_config()
    config = config.validate()
    # Replace runtime for smoke
    from dataclasses import replace

    smoke_runtime = replace(
        config.runtime,
        smoke_mode=True,
        smoke_dataset_size=8,
        smoke_max_steps=3,
    )
    smoke_config = replace(config, runtime=smoke_runtime)

    resolved = smoke_config.resolved_for_runtime()
    assert resolved.training.max_steps == 3
    assert resolved.training.logging_steps == 1
    assert resolved.dataset.subset_size == 8


def test_artifact_path_property():
    config = base_config()
    assert str(config.artifact_path) == config.runtime.artifact_dir