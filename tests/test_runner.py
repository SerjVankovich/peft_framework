from pathlib import Path
from types import SimpleNamespace

from peft_framework.config.loader import from_mapping
from peft_framework.training import runner


class FakeModel:
    def __init__(self):
        self.saved_to = None

    def save_pretrained(self, path):
        self.saved_to = Path(path)


class FakeTokenizer:
    def save_pretrained(self, path):
        self.saved_to = Path(path)


class FakeTrainOutput:
    training_loss = 0.5
    metrics = {"train_steps_per_second": 10.0}


class FakeTrainer:
    def __init__(self, model, args, train_dataset, eval_dataset, data_collator, callbacks=None):
        self.model = model
        self.args = args
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.callbacks = callbacks or []

    def train(self):
        return FakeTrainOutput()

    def evaluate(self):
        return {"eval_loss": 1.0}


def test_run_experiment_smoke_path(monkeypatch, tmp_path):
    config = from_mapping(
        {
            "model": {"name_or_path": "fake"},
            "dataset": {"source": "fake", "max_length": 256},
            "training": {"output_dir": str(tmp_path / "run"), "max_steps": 10},
            "runtime": {
                "smoke_mode": True,
                "smoke_max_steps": 2,
                "artifact_dir": str(tmp_path / "artifacts"),
            },
            "peft_adapters": [{"name": "domain", "type": "lora"}],
        }
    )

    captured = {}

    monkeypatch.setattr(
        runner,
        "load_model_bundle",
        lambda model_config: SimpleNamespace(model=FakeModel(), tokenizer=FakeTokenizer()),
    )

    def fake_apply_adapters(model, adapters, registry):
        captured["adapter_count"] = len(adapters)
        return SimpleNamespace(model=model, active_adapter="domain", attached_adapters=("domain",))

    monkeypatch.setattr(runner, "apply_adapters", fake_apply_adapters)

    def fake_load_dataset_bundle(dataset_config, tokenizer, seed):
        captured["max_steps_seen_later"] = dataset_config.subset_size
        return SimpleNamespace(train_dataset=[1, 2], eval_dataset=[3])

    monkeypatch.setattr(runner, "load_dataset_bundle", fake_load_dataset_bundle)

    class FakeTrainingArguments:
        def __init__(self, **kwargs):
            captured["training_args"] = kwargs
            self.__dict__.update(kwargs)

    monkeypatch.setattr(runner, "_training_args", lambda resolved: FakeTrainingArguments(max_steps=resolved.training.max_steps))

    import types
    import sys

    class FakeTrainerCallback:
        pass

    fake_transformers = types.SimpleNamespace(
        Trainer=FakeTrainer,
        TrainerCallback=FakeTrainerCallback,
        default_data_collator=lambda features: features,
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    result = runner.run_experiment(config)

    assert result.attached_adapters == ("domain",)
    assert result.metrics["smoke_mode"] is True
    assert result.metrics["eval_loss"] == 1.0
    assert captured["adapter_count"] == 1
    assert captured["max_steps_seen_later"] == config.runtime.smoke_dataset_size
    assert captured["training_args"]["max_steps"] == config.runtime.smoke_max_steps
    assert (tmp_path / "artifacts" / "metrics.json").exists()


def test_run_experiments_splits_enabled_adapters(monkeypatch, tmp_path):
    config = from_mapping(
        {
            "model": {"name_or_path": "fake"},
            "dataset": {"source": "fake", "max_length": 256},
            "training": {"output_dir": str(tmp_path / "run"), "max_steps": 10},
            "runtime": {
                "artifact_dir": str(tmp_path / "artifacts"),
                "adapter_strategy": "separate",
                "save_artifacts": False,
            },
            "peft_adapters": [
                {"name": "domain", "type": "lora"},
                {"name": "style", "type": "ia3"},
                {"name": "off", "type": "prefix", "enabled": False},
            ],
        }
    )

    seen = []

    def fake_run_experiment(single_config):
        adapter = single_config.peft_adapters[0]
        seen.append(
            {
                "adapter": adapter.name,
                "adapter_count": len(single_config.peft_adapters),
                "output_dir": single_config.training.output_dir,
                "artifact_dir": single_config.runtime.artifact_dir,
            }
        )
        return runner.ExperimentResult(
            metrics={"adapter_name": adapter.name},
            artifact_dir=Path(single_config.runtime.artifact_dir),
            attached_adapters=(adapter.name,),
            name=adapter.name,
            adapter_name=adapter.name,
        )

    monkeypatch.setattr(runner, "run_experiment", fake_run_experiment)

    results = runner.run_experiments(config)

    assert [result.adapter_name for result in results] == ["domain", "style"]
    assert [item["adapter"] for item in seen] == ["domain", "style"]
    assert all(item["adapter_count"] == 1 for item in seen)
    assert seen[0]["output_dir"] == str(tmp_path / "run" / "domain")
    assert seen[1]["artifact_dir"] == str(tmp_path / "artifacts" / "style")


def test_run_experiments_keeps_combined_strategy(monkeypatch, tmp_path):
    config = from_mapping(
        {
            "model": {"name_or_path": "fake"},
            "dataset": {"source": "fake"},
            "runtime": {
                "artifact_dir": str(tmp_path / "artifacts"),
                "adapter_strategy": "combined",
            },
            "peft_adapters": [
                {"name": "domain", "type": "lora"},
                {"name": "style", "type": "ia3"},
            ],
        }
    )

    seen = []

    def fake_run_experiment(single_config):
        seen.append(single_config)
        return runner.ExperimentResult(
            metrics={"attached_adapters": ["domain", "style"]},
            artifact_dir=Path(single_config.runtime.artifact_dir),
            attached_adapters=("domain", "style"),
        )

    monkeypatch.setattr(runner, "run_experiment", fake_run_experiment)

    results = runner.run_experiments(config)

    assert len(results) == 1
    assert len(seen) == 1
    assert [adapter.name for adapter in seen[0].peft_adapters] == ["domain", "style"]
