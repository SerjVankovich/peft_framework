# PEFT Framework

A config-driven framework for parameter-efficient fine-tuning (PEFT) of large language models, supporting multiple adapter types and training strategies.

## Features

- **Config-driven experiments**: Define complete training pipelines via YAML configuration files
- **Multiple adapter types**: Support for LoRA, IA3, and other PEFT adapters
- **Multi-domain training**: Train on multiple domains simultaneously with different datasets
- **Comprehensive evaluation**: Built-in metrics computation (perplexity, loss, etc.)
- **Model loader**: Simplified interface for loading models with quantization support
- **Dataset management**: Support for HuggingFace datasets, local files (JSONL, CSV), and custom formats
- **Flexible training**: Configurable training parameters, learning rates, batch sizes, and optimization strategies

## Project Structure

```
peft_framework/
├── adapters/              # Adapter registry and builders
│   ├── base.py           # Base adapter functionality
│   ├── manager.py        # Adapter management and attachment
│   └── __init__.py
├── config/               # Configuration management
│   ├── schema.py         # Typed dataclass schemas
│   ├── loader.py         # YAML config loader
│   └── __init__.py
├── datasets/             # Dataset loading and preprocessing
│   ├── loader.py         # Dataset loading logic
│   └── __init__.py
├── evaluation/           # Evaluation metrics
│   ├── metrics.py        # Metric computation
│   └── __init__.py
├── models/               # Model loading and management
│   ├── loader.py         # Model loading with quantization
│   └── __init__.py
├── training/             # Training pipeline
│   ├── runner.py         # End-to-end experiment runner
│   └── __init__.py
├── utils/                # Utility functions
│   ├── logging.py        # Logging configuration
│   └── __init__.py
├── example/              # Example configurations and data
│   └── configs/          # YAML configuration examples
├── cli.py               # Command-line interface
└── __init__.py
```

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Basic Example: LoRA Fine-tuning

```bash
python -m peft_framework.cli --config example/configs/smoke_lora.yaml
```

### With Smoke Mode (Quick Test)

```bash
python -m peft_framework.cli --config example/configs/smoke_lora.yaml --smoke
```

## Configuration

The framework uses YAML configuration files. Here's a minimal example:

```yaml
model:
  name_or_path: sshleifer/tiny-gpt2
  dtype: float32
  device_map: null

dataset:
  source: data/train.jsonl
  split: train
  text_field: text
  max_length: 256

training:
  output_dir: runs/experiment
  batch_size: 4
  learning_rate: 0.0002
  max_steps: 1000
  num_train_epochs: 3

peft_adapters:
  - name: lora_adapter
    type: lora
    params:
      r: 8
      lora_alpha: 16
```

### Configuration Schema

#### Model Configuration
- `name_or_path`: HuggingFace model identifier or local path
- `dtype`: Data type (float32, float16, bfloat16)
- `device_map`: Device mapping strategy ("auto", dict, or null)
- `trust_remote_code`: Allow executing custom code from model repos
- `load_in_4bit`: Enable 4-bit quantization

#### Dataset Configuration
- `source`: Path to dataset file or HuggingFace dataset identifier
- `name`: Optional dataset name/identifier
- `split`: Dataset split to use (train, validation, test)
- `text_field`: Field containing text data
- `prompt_field`: Optional prompt field
- `answer_field`: Optional answer field
- `max_length`: Maximum sequence length
- `subset_size`: Limit dataset size for testing
- `validation_split`: Fraction for validation split

#### Training Configuration
- `output_dir`: Directory for saving model and checkpoints
- `batch_size`: Batch size per device
- `gradient_accumulation_steps`: Gradient accumulation steps
- `learning_rate`: Learning rate
- `max_steps`: Maximum training steps
- `num_train_epochs`: Number of training epochs
- `eval_steps`: Evaluation frequency
- `logging_steps`: Logging frequency

#### Adapter Configuration
- `name`: Adapter instance name
- `type`: Adapter type (lora, ia3, etc.)
- `enabled`: Whether adapter is enabled
- `trainable`: Whether adapter parameters are trainable
- `params`: Type-specific parameters

#### Runtime Configuration
- `smoke_mode`: Enable smoke mode for quick testing
- `smoke_dataset_size`: Size of dataset in smoke mode
- `smoke_max_steps`: Max steps in smoke mode
- `seed`: Random seed
- `log_level`: Logging level
- `artifact_dir`: Directory for saving artifacts
- `save_artifacts`: Whether to save artifacts
- `adapter_strategy`: How to handle multiple adapters

## Supported Datasets

- **Local files**: JSONL, CSV (with text_field configuration)
- **HuggingFace Hub**: Any dataset from HuggingFace Hub
- **Custom formats**: Extensible dataset loader

## Supported Adapters

### LoRA Family

- **LoRA**: Low-Rank Adaptation - standard rank-based parameter-efficient fine-tuning
- **QLoRA**: Quantized LoRA with 4-bit quantization support for memory-efficient training
- **DoRA**: Weight-Decomposed Low-Rank Adaptation - decomposes weights into magnitude and direction components
- **LoRA+**: Different learning rates for LoRA A and B matrices for improved convergence
- **RS-LoRA**: Rank-Stabilized LoRA with scale factor α/√r for stable training across different ranks
- **PiSSA**: Principal Singular values and Singular vectors Adaptation - initializes with principal components for faster convergence

### Adaptive Methods

- **AdaLoRA**: Adaptive LoRA that learns rank during training using SVD updates

### Ultra-Lightweight Adapters

- **VeRA**: Vector-based Random Adaptation - only ~0.01% parameters (single vectors per layer)
- **IA3**: Infused Adapter by Inhibition - simple multiplicative adapter for specific layers

### Other Methods

- **Prefix Tuning**: Adds trainable prefix tokens that condition the model's attention

All adapters are extensible through custom adapter builders in the registry.

## Usage Examples

### Multi-Domain Training

Train on multiple domains simultaneously:

```yaml
dataset: {}  # Use 'datasets' instead
datasets:
  - name: law
    source: domain_law.jsonl
    text_field: text
    max_length: 256
    subset_size: 1000
  
  - name: medicine
    source: domain_medicine.jsonl
    text_field: text
    max_length: 256
    subset_size: 1000

peft_adapters:
  - name: lora_shared
    type: lora
    params:
      r: 8
      lora_alpha: 16
```

### Model Quantization with 4-bit

```yaml
model:
  name_or_path: meta-llama/Llama-2-7b
  dtype: float16
  load_in_4bit: true
  device_map: auto
```

## API Reference

### ConfigLoader

```python
from peft_framework.config import load_config

config = load_config("path/to/config.yaml")
```

### ExperimentRunner

```python
from peft_framework.training import run_experiments

results = run_experiments(config)
for result in results:
    print(result.metrics)
```

### AdapterRegistry

```python
from peft_framework.adapters import get_adapter_registry

registry = get_adapter_registry()
known_types = registry.known_types()
```

## Development

### Setup Development Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install pytest black ruff mypy
```

### Running Tests

```bash
pytest
```

### Code Style

The project follows Python best practices:
- Type hints throughout
- Clear docstrings
- Modular design
