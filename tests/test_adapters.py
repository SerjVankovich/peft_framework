import sys
import types

import pytest

from peft_framework.adapters.base import AdapterError, AdapterRegistry, get_adapter_registry
from peft_framework.adapters.manager import apply_adapters
from peft_framework.config.schema import AdapterConfig


class FakePeftConfig:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class FakePeftModel:
    def __init__(self, base_model, config, adapter_name):
        self.base_model = base_model
        self.adapters = {adapter_name: config}
        self.active_adapter = None

    def add_adapter(self, name, config):
        self.adapters[name] = config

    def set_adapter(self, name):
        self.active_adapter = name


def install_fake_peft(monkeypatch):
    fake_peft = types.SimpleNamespace()
    fake_peft.TaskType = types.SimpleNamespace(CAUSAL_LM="CAUSAL_LM")
    fake_peft.LoraConfig = FakePeftConfig
    fake_peft.AdaLoraConfig = FakePeftConfig
    fake_peft.IA3Config = FakePeftConfig
    fake_peft.PrefixTuningConfig = FakePeftConfig
    fake_peft.VeraConfig = FakePeftConfig
    fake_peft.get_peft_model = lambda model, config, adapter_name: FakePeftModel(model, config, adapter_name)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)


def test_registry_creates_lora_config(monkeypatch):
    install_fake_peft(monkeypatch)
    registry = get_adapter_registry()

    config = registry.create(AdapterConfig(name="a", type="lora", params={"r": 4}))

    assert isinstance(config, FakePeftConfig)
    assert config.kwargs["r"] == 4
    assert config.kwargs["task_type"] == "CAUSAL_LM"


def test_registry_rejects_unknown_type():
    registry = AdapterRegistry()

    with pytest.raises(AdapterError, match="Unknown adapter type"):
        registry.create(AdapterConfig(name="a", type="missing"))


def test_apply_adapters_supports_multiple_adapters(monkeypatch):
    install_fake_peft(monkeypatch)

    result = apply_adapters(
        model=object(),
        adapters=[
            AdapterConfig(name="domain", type="lora"),
            AdapterConfig(name="style", type="ia3"),
            AdapterConfig(name="off", type="prefix", enabled=False),
        ],
        registry=get_adapter_registry(),
    )

    assert result.attached_adapters == ("domain", "style")
    assert result.active_adapter == "domain"
    assert set(result.model.adapters) == {"domain", "style"}
    assert result.model.active_adapter == "domain"


def test_registry_supports_qlora_alias_and_adalora(monkeypatch):
    install_fake_peft(monkeypatch)
    registry = get_adapter_registry()

    qlora = registry.create(AdapterConfig(name="q", type="qlora", params={"r": 16}))
    adalora = registry.create(AdapterConfig(name="a", type="adalora", params={"target_r": 4}))

    assert qlora.kwargs["r"] == 16
    assert adalora.kwargs["target_r"] == 4
    assert "adalora" in registry.known_types()


# --- New adapter types ---

def test_registry_creates_dora_config(monkeypatch):
    install_fake_peft(monkeypatch)
    registry = get_adapter_registry()

    config = registry.create(AdapterConfig(name="d", type="dora", params={"r": 8}))

    assert isinstance(config, FakePeftConfig)
    assert config.kwargs["r"] == 8
    assert config.kwargs.get("use_dora") is True


def test_registry_creates_lora_plus_config(monkeypatch):
    install_fake_peft(monkeypatch)
    registry = get_adapter_registry()

    config = registry.create(AdapterConfig(name="lp", type="lora_plus", params={"r": 8}))

    assert isinstance(config, FakePeftConfig)
    assert config.kwargs["r"] == 8
    # lora_plus_lr_ratio not supported in LoraConfig for peft<0.20
    assert "lora_plus_lr_ratio" not in config.kwargs


def test_registry_creates_rslora_config(monkeypatch):
    install_fake_peft(monkeypatch)
    registry = get_adapter_registry()

    config = registry.create(AdapterConfig(name="rs", type="rslora", params={"r": 8}))

    assert isinstance(config, FakePeftConfig)
    assert config.kwargs.get("use_rslora") is True


def test_registry_creates_pissa_config(monkeypatch):
    install_fake_peft(monkeypatch)
    registry = get_adapter_registry()

    config = registry.create(AdapterConfig(name="ps", type="pissa", params={"r": 8}))

    assert isinstance(config, FakePeftConfig)
    assert config.kwargs.get("init_lora_weights") == "pissa"


def test_registry_creates_vera_config(monkeypatch):
    install_fake_peft(monkeypatch)
    registry = get_adapter_registry()

    config = registry.create(AdapterConfig(name="v", type="vera", params={"r": 4}))

    assert isinstance(config, FakePeftConfig)
    assert config.kwargs["r"] == 4
    assert "vera" in registry.known_types()


def test_registry_knows_all_new_types(monkeypatch):
    install_fake_peft(monkeypatch)
    registry = get_adapter_registry()

    known = set(registry.known_types())
    expected = {"lora", "qlora", "dora", "lora_plus", "rslora", "pissa",
                "adalora", "vera", "ia3", "prefix_tuning", "prefix"}
    assert known == expected


def test_registry_known_types_returns_sorted(monkeypatch):
    install_fake_peft(monkeypatch)
    registry = get_adapter_registry()

    types = registry.known_types()
    assert types == tuple(sorted(types))
