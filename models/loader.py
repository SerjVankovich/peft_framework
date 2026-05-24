"""Hugging Face model/tokenizer loading utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from peft_framework.config.schema import ModelConfig


@dataclass(frozen=True)
class ModelBundle:
    model: Any
    tokenizer: Any


def _torch_dtype(dtype_name: str) -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("torch is required to resolve model dtype") from exc
    mapping = {
        "auto": "auto",
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    try:
        return mapping[dtype_name.lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported model dtype: {dtype_name}") from exc


def load_model_bundle(config: ModelConfig) -> ModelBundle:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        raise RuntimeError("transformers is required to load models and tokenizers") from exc

    tokenizer_name = config.tokenizer_name_or_path or config.name_or_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=config.trust_remote_code)
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    quantization_config = None
    if config.load_in_4bit:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("torch is required for 4-bit quantization") from exc
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(
        config.name_or_path,
        torch_dtype=_torch_dtype(config.dtype),
        device_map=config.device_map,
        trust_remote_code=config.trust_remote_code,
        quantization_config=quantization_config,
    )
    if hasattr(model, "config"):
        model.config.use_cache = False
    return ModelBundle(model=model, tokenizer=tokenizer)
