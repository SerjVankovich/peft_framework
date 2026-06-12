from dataclasses import replace

import pytest

from peft_framework.config.loader import from_mapping, load_config
from peft_framework.config.schema import ConfigError


def minimal_config():
    return {
        "model": {"name_or_path": "tiny-model"},
        "dataset": {"source": "dummy", "text_field": "text"},
        "training": {"batch_size": 2, "learning_rate": 0.001, "max_steps": 5},
        "runtime": {"seed": 7},
    }


def test_from_mapping_parses_minimal_config():
    config = from_mapping(minimal_config())

    assert config.model.name_or_path == "tiny-model"
    assert config.dataset.source == "dummy"
    assert config.training.batch_size == 2
    assert config.runtime.seed == 7


def test_from_mapping_rejects_unknown_keys():
    data = minimal_config()
    data["model"]["unexpected"] = True

    with pytest.raises(ConfigError, match="Unknown keys in model"):
        from_mapping(data)


def test_smoke_mode_overrides_are_resolved_without_mutating_base_config():
    config = from_mapping(minimal_config())
    config = replace(config, runtime=replace(config.runtime, smoke_mode=True, smoke_max_steps=3))

    resolved = config.resolved_for_runtime()

    assert config.training.max_steps == 5
    assert resolved.training.max_steps == 3
    assert resolved.dataset.subset_size == config.runtime.smoke_dataset_size
    assert resolved.dataset.max_length <= 128


def test_duplicate_adapter_names_are_rejected():
    data = minimal_config()
    data["peft_adapters"] = [
        {"name": "domain", "type": "lora"},
        {"name": "domain", "type": "ia3"},
    ]

    with pytest.raises(ConfigError, match="names must be unique"):
        from_mapping(data)


def test_adapter_strategy_must_be_known():
    data = minimal_config()
    data["runtime"] = {"adapter_strategy": "mystery"}

    with pytest.raises(ConfigError, match="adapter_strategy"):
        from_mapping(data)


def test_load_config_resolves_dataset_source_relative_to_config(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    dataset_path = data_dir / "smoke.jsonl"
    dataset_path.write_text('{"text": "hello"}\n', encoding="utf-8")
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(
        """
model:
  name_or_path: tiny-model
dataset:
  source: data/smoke.jsonl
  text_field: text
""",
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.dataset.source == str(dataset_path.resolve())


def test_load_config_resolves_project_relative_dataset_source(tmp_path):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    dataset_path = config_dir / "smoke.jsonl"
    dataset_path.write_text('{"text": "hello"}\n', encoding="utf-8")
    config_path = config_dir / "experiment.yaml"
    config_path.write_text(
        """
model:
  name_or_path: tiny-model
dataset:
  source: configs/smoke.jsonl
  text_field: text
""",
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.dataset.source == str(dataset_path.resolve())
