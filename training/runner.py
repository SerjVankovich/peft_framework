"""End-to-end experiment runner."""

from __future__ import annotations

import copy
import json
import logging
import math
import random
import re
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from peft_framework.adapters import apply_adapters, get_adapter_registry
from peft_framework.config.schema import ExperimentConfig
from peft_framework.datasets import load_dataset_bundle
from peft_framework.evaluation import add_perplexity
from peft_framework.models import load_model_bundle
from peft_framework.utils import configure_logging


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExperimentResult:
    metrics: dict[str, Any]
    artifact_dir: Path
    attached_adapters: tuple[str, ...]
    name: str | None = None
    adapter_name: str | None = None


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _training_args(config: ExperimentConfig) -> Any:
    try:
        from transformers import TrainingArguments
    except ImportError as exc:
        raise RuntimeError("transformers is required to create TrainingArguments") from exc

    save_strategy = "steps" if config.training.save_steps > 0 else "no"
    kwargs = {
        "output_dir": config.training.output_dir,
        "per_device_train_batch_size": config.training.batch_size,
        "gradient_accumulation_steps": config.training.gradient_accumulation_steps,
        "learning_rate": config.training.learning_rate,
        "max_steps": config.training.max_steps,
        "num_train_epochs": config.training.num_train_epochs,
        "logging_steps": config.training.logging_steps,
        "eval_steps": config.training.eval_steps,
        "save_steps": config.training.save_steps,
        "save_strategy": save_strategy,
        "report_to": config.runtime.report_to,
        "warmup_ratio": config.training.warmup_ratio,
        "weight_decay": config.training.weight_decay,
        "max_grad_norm": config.training.max_grad_norm,
        "fp16": config.training.fp16,
        "bf16": config.training.bf16,
    }

    try:
        return TrainingArguments(eval_strategy="steps", **kwargs)
    except TypeError:
        return TrainingArguments(evaluation_strategy="steps", **kwargs)


def _save_artifacts(result_dir: Path, model: Any, tokenizer: Any, metrics: dict[str, Any], config: ExperimentConfig) -> None:
    result_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "save_pretrained"):
        model.save_pretrained(result_dir)
    if hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(result_dir)
    with (result_dir / "metrics.json").open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, ensure_ascii=False, indent=2)
    with (result_dir / "resolved_config.json").open("w", encoding="utf-8") as config_file:
        json.dump(asdict(config), config_file, ensure_ascii=False, indent=2)


def _enabled_adapters(config: ExperimentConfig) -> list[Any]:
    return [adapter for adapter in config.peft_adapters if adapter.enabled]


def _suffix_config_paths(config: ExperimentConfig, suffix: str) -> ExperimentConfig:
    training = replace(config.training, output_dir=str(Path(config.training.output_dir) / suffix))
    runtime = replace(config.runtime, artifact_dir=str(Path(config.runtime.artifact_dir) / suffix))
    return replace(config, training=training, runtime=runtime).validate()


def _slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    return slug or "dataset"


def _dataset_name(config: ExperimentConfig) -> str:
    if config.dataset.name:
        return _slug(config.dataset.name)
    return _slug(Path(config.dataset.source).stem)


def _extract_grad_norms(model: Any) -> tuple[float, float, float]:
    """Compute total, mean, and max gradient norms across trainable parameters."""
    total_norm = 0.0
    norms = []
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2).item()
            norms.append(param_norm)
            total_norm += param_norm**2
    total_norm = math.sqrt(total_norm)
    mean_norm = sum(norms) / len(norms) if norms else 0.0
    max_norm = max(norms) if norms else 0.0
    return total_norm, mean_norm, max_norm


def run_experiment(config: ExperimentConfig) -> ExperimentResult:
    """Run one PEFT experiment from a validated config.

    This function preserves the combined-adapter behavior for callers that pass
    multiple enabled adapters. Use `run_experiments` to expand a config into
    one run per adapter according to `runtime.adapter_strategy`.
    """
    config = config.resolved_for_runtime()
    configure_logging(config.runtime.log_level)
    _seed_everything(config.runtime.seed)

    LOGGER.info("Loading model and tokenizer: %s", config.model.name_or_path)
    bundle = load_model_bundle(config.model)

    enabled_adapters = _enabled_adapters(config)
    LOGGER.info("Attaching %d PEFT adapters", len(enabled_adapters))
    adapter_result = apply_adapters(bundle.model, config.peft_adapters, get_adapter_registry())
    model = adapter_result.model

    LOGGER.info("Loading dataset: %s", config.dataset.source)
    datasets = load_dataset_bundle(config.dataset, bundle.tokenizer, seed=config.runtime.seed)

    try:
        from transformers import Trainer, default_data_collator
    except ImportError as exc:
        raise RuntimeError("transformers is required to train experiments") from exc

    # Custom callback to capture gradient norms and best eval loss
    from transformers import TrainerCallback

    grad_norms_captured: list[float] = []
    best_eval_loss = float("inf")
    convergence_step = 0
    final_grad_norm = 0.0

    class MetricsCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            nonlocal best_eval_loss, convergence_step, final_grad_norm
            if logs:
                eval_loss = logs.get("eval_loss")
                if eval_loss is not None and eval_loss < best_eval_loss:
                    best_eval_loss = eval_loss
                    convergence_step = state.global_step
                if "grad_norm" in logs:
                    gn = logs["grad_norm"]
                    grad_norms_captured.append(gn)
                    final_grad_norm = gn

        def on_step_end(self, args, state, control, **kwargs):
            """Capture gradient norm after optimizer step."""
            nonlocal final_grad_norm
            if state.global_step > 0 and kwargs.get("model"):
                try:
                    _, _, max_norm = _extract_grad_norms(kwargs["model"])
                    grad_norms_captured.append(max_norm)
                    final_grad_norm = max_norm
                except Exception:
                    pass

    trainer = Trainer(
        model=model,
        args=_training_args(config),
        train_dataset=datasets.train_dataset,
        eval_dataset=datasets.eval_dataset,
        data_collator=default_data_collator,
        callbacks=[MetricsCallback],
    )

    start_time = time.time()
    train_output = trainer.train()
    eval_metrics = add_perplexity(trainer.evaluate())
    elapsed = time.time() - start_time

    # Resource metrics: memory and trainable params
    mem_allocated_gb = 0.0
    mem_reserved_gb = 0.0
    total_params = 0
    trainable_params = 0
    try:
        import torch
        if torch.cuda.is_available():
            mem_allocated_gb = torch.cuda.max_memory_allocated() / 1e9
            mem_reserved_gb = torch.cuda.max_memory_reserved() / 1e9
        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
            mem_allocated_gb = torch.mps.driver_allocated_memory() / 1e9 if hasattr(torch.mps, "driver_allocated_memory") else 0.0
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
    except Exception:
        pass

    # Compute throughput metrics
    train_m = getattr(train_output, "metrics", {}) or {}
    steps = config.training.max_steps
    steps_per_sec = steps / elapsed if elapsed > 0 else 0.0
    tokens_per_step = config.training.batch_size * config.training.gradient_accumulation_steps * config.dataset.max_length
    tokens_per_sec = tokens_per_step * steps_per_sec

    # Peak gradient norm
    peak_grad_norm = max(grad_norms_captured) if grad_norms_captured else 0.0

    metrics = {
        "train_loss": getattr(train_output, "training_loss", None),
        "eval_loss": eval_metrics.get("eval_loss"),
        "perplexity": eval_metrics.get("perplexity"),
        "elapsed_sec": elapsed,
        "steps_per_second": round(steps_per_sec, 4),
        "tokens_per_second": round(tokens_per_sec, 2),
        "smoke_mode": config.runtime.smoke_mode,
        "dataset_name": config.dataset.name,
        "dataset_source": config.dataset.source,
        "attached_adapters": list(adapter_result.attached_adapters),
        "adapter_strategy": config.runtime.adapter_strategy,
        "peak_mem_gb": round(mem_allocated_gb, 2),
        "peak_mem_reserved_gb": round(mem_reserved_gb, 2),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": round(trainable_params / total_params * 100, 4) if total_params else 0.0,
        "learning_rate": config.training.learning_rate,
        "max_steps": config.training.max_steps,
        # Gradient metrics
        "peak_grad_norm": round(peak_grad_norm, 4),
        "final_grad_norm": round(final_grad_norm, 4),
        "convergence_step": convergence_step,
        # Training output metrics
        **train_m,
    }
    if len(enabled_adapters) == 1:
        metrics["adapter_name"] = enabled_adapters[0].name

    result_dir = config.artifact_path
    if config.runtime.save_artifacts:
        LOGGER.info("Saving artifacts to %s", result_dir)
        _save_artifacts(result_dir, model, bundle.tokenizer, metrics, config)

    return ExperimentResult(
        metrics=metrics,
        artifact_dir=result_dir,
        attached_adapters=adapter_result.attached_adapters,
        name=enabled_adapters[0].name if len(enabled_adapters) == 1 else None,
        adapter_name=enabled_adapters[0].name if len(enabled_adapters) == 1 else None,
    )


def run_experiments(config: ExperimentConfig) -> list[ExperimentResult]:
    """Run a config as one or more experiments based on adapter strategy."""
    if config.datasets:
        results = []
        for dataset in config.datasets:
            dataset_config = replace(copy.deepcopy(config), dataset=dataset, datasets=[]).validate()
            dataset_config = _suffix_config_paths(dataset_config, _dataset_name(dataset_config))
            LOGGER.info("Running dataset experiment group: %s", dataset.name or dataset.source)
            results.extend(run_experiments(dataset_config))
        return results

    enabled_adapters = _enabled_adapters(config)
    if config.runtime.adapter_strategy == "combined" or len(enabled_adapters) <= 1:
        return [run_experiment(config)]

    results = []
    for adapter in enabled_adapters:
        model_config = config.model
        if adapter.type.lower() == "qlora":
            model_config = replace(model_config, load_in_4bit=True)
        single_config = replace(
            copy.deepcopy(config),
            model=model_config,
            peft_adapters=[adapter],
            runtime=replace(config.runtime, adapter_strategy="separate"),
        ).validate()
        single_config = _suffix_config_paths(single_config, adapter.name)
        LOGGER.info("Running separate adapter experiment: %s", adapter.name)
        results.append(run_experiment(single_config))
    return results