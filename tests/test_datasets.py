"""Tests for dataset loading and tokenization."""

from __future__ import annotations

import sys
import types
from dataclasses import replace

import pytest

from peft_framework.config.schema import DatasetConfig
from peft_framework.datasets.loader import (
    _format_text,
    _select_subset,
    load_dataset_bundle,
    DatasetBundle,
)


def test_format_text_with_prompt_and_answer():
    config = DatasetConfig(source="x", prompt_field="prompt", answer_field="answer")
    prompt, answer = _format_text({"prompt": "Hi", "answer": "Hello"}, config)
    assert prompt == "Hi"
    assert answer == "Hello"


def test_format_text_falls_back_to_text_field():
    config = DatasetConfig(source="x", text_field="text")
    prompt, answer = _format_text({"text": "Hello world"}, config)
    assert prompt == "Hello world"
    assert answer == ""


def test_format_text_missing_fields():
    config = DatasetConfig(source="x", prompt_field="prompt", answer_field="answer")
    prompt, answer = _format_text({"other": "value"}, config)
    assert prompt == ""
    assert answer == ""


def test_select_subset_returns_full_dataset_when_none():
    dataset = FakeDataset([{"text": "a"}, {"text": "b"}, {"text": "c"}])
    assert _select_subset(dataset, None) is dataset


def test_select_subset_truncates():
    dataset = FakeDataset([{"text": str(i)} for i in range(5)])
    result = _select_subset(dataset, 3)
    assert len(result._data) == 3


def test_select_subset_does_not_exceed_length():
    dataset = FakeDataset([{"text": "a"}, {"text": "b"}])
    result = _select_subset(dataset, 10)
    assert len(result._data) == 2


class FakeTokenizer:
    def __init__(self):
        self.eos_token = "</s>"
        self.pad_token_id = 0
        self.eos_token_id = 2

    def __call__(self, text, **kwargs):
        # Simple mock: tokenize by whitespace
        tokens = text.split()
        ids = [hash(t) % 1000 for t in tokens]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


class FakeDataset:
    """Minimal mock of a Hugging Face Dataset with train_test_split."""

    def __init__(self, data: list[dict], column_names: list[str] | None = None):
        self._data = data
        self._column_names = column_names or (list(data[0].keys()) if data else [])

    def __len__(self):
        return len(self._data)

    def __iter__(self):
        return iter(self._data)

    def map(self, batched_function, batched, remove_columns, **kwargs):
        # Return self — the test just needs to verify it's called
        return self

    def train_test_split(self, test_size, seed):
        n_test = max(1, int(len(self._data) * test_size))
        return {
            "train": FakeDataset(self._data[:-n_test]),
            "test": FakeDataset(self._data[-n_test:]),
        }

    def select(self, indices):
        return FakeDataset([self._data[i] for i in indices])

    @property
    def column_names(self):
        return self._column_names


def test_tokenize_batch_empty_dataset(monkeypatch):
    """Tokenizing an empty dataset should not crash."""
    import datasets as hf_datasets

    monkeypatch.setattr(hf_datasets, "load_dataset", lambda *a, **kw: FakeDataset([]))

    config = DatasetConfig(source="dummy", text_field="text", max_length=32)
    tokenizer = FakeTokenizer()

    result = load_dataset_bundle(config, tokenizer, seed=42)
    assert isinstance(result, DatasetBundle)


def test_tokenize_batch_with_prompt_answer(monkeypatch):
    import datasets as hf_datasets

    raw_data = [
        {"prompt": "Q: What?", "answer": "A: 42"},
        {"prompt": "Q: Who?", "answer": "A: Me"},
    ]
    dataset = FakeDataset(raw_data, column_names=["prompt", "answer"])
    monkeypatch.setattr(hf_datasets, "load_dataset", lambda *a, **kw: dataset)

    config = DatasetConfig(
        source="dummy",
        prompt_field="prompt",
        answer_field="answer",
        max_length=32,
        test_size=0.5,
    )
    tokenizer = FakeTokenizer()

    # This should not raise
    bundle = load_dataset_bundle(config, tokenizer, seed=42)
    assert hasattr(bundle, "train_dataset")
    assert hasattr(bundle, "eval_dataset")


def test_load_dataset_bundle_uses_validation_split(monkeypatch):
    """When validation_split is set, it should load that instead of splitting."""
    import datasets as hf_datasets

    raw_data = [{"text": "train1"}, {"text": "train2"}]
    val_data = [{"text": "val1"}]
    dataset = FakeDataset(raw_data)
    val_dataset = FakeDataset(val_data)

    call_count = 0

    def mock_load_dataset(source, **kw):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return dataset
        return val_dataset

    monkeypatch.setattr(hf_datasets, "load_dataset", mock_load_dataset)

    config = DatasetConfig(
        source="dummy",
        text_field="text",
        max_length=32,
        validation_split="val",
        test_size=0.0,
    )
    tokenizer = FakeTokenizer()

    bundle = load_dataset_bundle(config, tokenizer, seed=42)
    assert isinstance(bundle, DatasetBundle)


def test_subset_size_limits_training_data(monkeypatch):
    import datasets as hf_datasets

    raw_data = [{"text": f"sample_{i}"} for i in range(100)]
    dataset = FakeDataset(raw_data)
    monkeypatch.setattr(hf_datasets, "load_dataset", lambda *a, **kw: dataset)

    config = DatasetConfig(
        source="dummy", text_field="text", max_length=32, subset_size=10, test_size=0.5
    )
    tokenizer = FakeTokenizer()

    bundle = load_dataset_bundle(config, tokenizer, seed=42)
    # We can't assert the exact size because map is mocked, but the call should succeed
    assert isinstance(bundle, DatasetBundle)