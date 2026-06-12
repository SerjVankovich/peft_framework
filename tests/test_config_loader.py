"""Tests for config loader."""

from pathlib import Path

import pytest

from peft_framework.config.loader import (
    from_mapping,
    load_config,
)
from peft_framework.config.schema import DatasetConfig, ModelConfig, ConfigError


def test_from_mapping_full_config():
    config = from_mapping({
        "model": {"name_or_path": "test-model", "dtype": "float16", "load_in_4bit": True},
        "dataset": {
            "source": "data/train.jsonl",
            "name": "my_dataset",
            "split": "train",
            "prompt_field": "input",
            "answer_field": "output",
            "max_length": 1024,
            "test_size": 0.2,
        },
        "training": {
            "output_dir": "runs/test",
            "batch_size": 4,
            "gradient_accumulation_steps": 8,
            "learning_rate": 3e-5,
            "max_steps": 200,
            "eval_steps": 50,
            "logging_steps": 10,
            "warmup_ratio": 0.1,
            "weight_decay": 0.01,
            "max_grad_norm": 1.0,
            "fp16": True,
        },
        "peft_adapters": [
            {"name": "lora1", "type": "lora", "params": {"r": 8}},
            {"name": "adalora1", "type": "adalora", "enabled": False},
        ],
        "runtime": {
            "seed": 123,
            "log_level": "DEBUG",
            "artifact_dir": "artifacts/test",
            "save_artifacts": False,
            "adapter_strategy": "combined",
        },
    })

    assert config.model.name_or_path == "test-model"
    assert config.model.load_in_4bit is True
    assert config.dataset.name == "my_dataset"
    assert config.dataset.prompt_field == "input"
    assert config.dataset.max_length == 1024
    assert config.training.batch_size == 4
    assert config.training.fp16 is True
    assert len(config.peft_adapters) == 2
    assert config.peft_adapters[0].enabled is True
    assert config.peft_adapters[1].enabled is False
    assert config.runtime.seed == 123
    assert config.runtime.save_artifacts is False
    assert config.runtime.adapter_strategy == "combined"


def test_from_mapping_minimal_defaults():
    """All optional fields should get sensible defaults."""
    config = from_mapping({
        "model": {"name_or_path": "model"},
        "dataset": {"source": "data.jsonl"},
    })

    assert config.model.dtype == "float16"
    assert config.dataset.max_length == 256
    assert config.training.batch_size == 1
    assert config.training.learning_rate == 2e-4
    assert config.runtime.seed == 42
    assert config.runtime.report_to == "none"
    assert config.runtime.adapter_strategy == "separate"


def test_from_mapping_rejects_unknown_top_level_keys():
    with pytest.raises(ConfigError, match="Unknown top-level"):
        from_mapping({
            "model": {"name_or_path": "model"},
            "dataset": {"source": "data.jsonl"},
            "unknown_key": True,
        })


def test_from_mapping_rejects_unknown_training_keys():
    with pytest.raises(ConfigError, match="Unknown keys in training"):
        from_mapping({
            "model": {"name_or_path": "model"},
            "dataset": {"source": "data.jsonl"},
            "training": {"max_steps": 5, "unknown_param": "x"},
        })


def test_from_mapping_with_datasets_list():
    """When multiple datasets are provided as a list."""
    config = from_mapping({
        "model": {"name_or_path": "model"},
        "datasets": [
            {"source": "data1.jsonl", "name": "set1"},
            {"source": "data2.jsonl", "name": "set2"},
        ],
        "training": {"max_steps": 5},
    })

    assert len(config.datasets) == 2
    assert config.datasets[0].name == "set1"
    assert config.datasets[1].name == "set2"


def test_load_config_resolves_source(tmp_path):
    """load_config should resolve relative dataset paths."""
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    dataset_path = data_dir / "smoke.jsonl"
    dataset_path.write_text('{"text": "hello"}\n')

    config_path = config_dir / "test.yaml"
    config_path.write_text("""
model:
  name_or_path: test-model
dataset:
  source: ../data/smoke.jsonl
training:
  max_steps: 10
""")
    config = load_config(config_path)
    assert "smoke.jsonl" in config.dataset.source
    assert Path(config.dataset.source).exists()


def test_load_config_yaml(tmp_path):
    """Load a real YAML file."""
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config_path = config_dir / "test.yaml"
    config_path.write_text("""
model:
  name_or_path: test-model
dataset:
  source: data/train.jsonl
training:
  max_steps: 10
""")
    config = load_config(config_path)
    assert config.model.name_or_path == "test-model"
    assert config.dataset.source.endswith("train.jsonl")