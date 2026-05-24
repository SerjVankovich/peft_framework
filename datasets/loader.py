"""Dataset loading and tokenization for causal language model fine-tuning."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from peft_framework.config.schema import DatasetConfig


@dataclass(frozen=True)
class DatasetBundle:
    train_dataset: Any
    eval_dataset: Any


def _load_raw_dataset(config: DatasetConfig) -> Any:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("datasets is required to load experiment datasets") from exc

    source_path = Path(config.source)
    if source_path.exists():
        suffix = source_path.suffix.lower()
        if suffix in {".json", ".jsonl"}:
            return load_dataset("json", data_files=str(source_path), split=config.split)
        if suffix == ".csv":
            return load_dataset("csv", data_files=str(source_path), split=config.split)
        raise ValueError(f"Unsupported local dataset file format: {source_path.suffix}")

    return load_dataset(config.source, split=config.split)


def _select_subset(dataset: Any, subset_size: int | None) -> Any:
    if subset_size is None:
        return dataset
    return dataset.select(range(min(subset_size, len(dataset))))


def _format_text(example: dict[str, Any], config: DatasetConfig) -> tuple[str, str]:
    if config.prompt_field and config.answer_field:
        prompt = str(example.get(config.prompt_field, ""))
        answer = str(example.get(config.answer_field, ""))
        return prompt, answer
    return str(example.get(config.text_field, "")), ""


def _tokenize_dataset(dataset: Any, tokenizer: Any, config: DatasetConfig) -> Any:
    eos = getattr(tokenizer, "eos_token", None) or ""
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = getattr(tokenizer, "eos_token_id", 0)

    def tokenize_batch(batch: dict[str, list[Any]]) -> dict[str, list[list[int]]]:
        size = len(next(iter(batch.values()))) if batch else 0
        input_ids = []
        attention_mask = []
        labels = []

        for index in range(size):
            example = {key: values[index] for key, values in batch.items()}
            prompt, answer = _format_text(example, config)
            if answer:
                prompt_ids = tokenizer(
                    prompt,
                    truncation=True,
                    max_length=max(1, config.max_length - 1),
                    add_special_tokens=True,
                )["input_ids"]
                answer_ids = tokenizer(
                    answer + eos,
                    truncation=True,
                    max_length=max(1, config.max_length - len(prompt_ids)),
                    add_special_tokens=False,
                )["input_ids"]
                ids = (prompt_ids + answer_ids)[: config.max_length]
                prompt_len = min(len(prompt_ids), len(ids))
                item_labels = [-100] * prompt_len + ids[prompt_len:]
            else:
                encoded = tokenizer(
                    prompt + eos,
                    truncation=True,
                    max_length=config.max_length,
                    add_special_tokens=True,
                )
                ids = encoded["input_ids"][: config.max_length]
                item_labels = list(ids)

            mask = [1] * len(ids)
            padding = config.max_length - len(ids)
            if padding > 0:
                ids = ids + [pad_token_id] * padding
                mask = mask + [0] * padding
                item_labels = item_labels + [-100] * padding

            input_ids.append(ids)
            attention_mask.append(mask)
            labels.append(item_labels)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    return dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=dataset.column_names,
    )


def load_dataset_bundle(config: DatasetConfig, tokenizer: Any, seed: int) -> DatasetBundle:
    raw_dataset = _select_subset(_load_raw_dataset(config), config.subset_size)

    if config.validation_split:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError("datasets is required to load validation datasets") from exc
        eval_raw = load_dataset(config.source, split=config.validation_split)
        eval_raw = _select_subset(eval_raw, config.eval_subset_size)
        train_raw = raw_dataset
    else:
        split = raw_dataset.train_test_split(test_size=config.test_size, seed=seed)
        train_raw = split["train"]
        eval_raw = _select_subset(split["test"], config.eval_subset_size)

    return DatasetBundle(
        train_dataset=_tokenize_dataset(train_raw, tokenizer, config),
        eval_dataset=_tokenize_dataset(eval_raw, tokenizer, config),
    )
