"""Command line entry point for PEFT experiments."""

from __future__ import annotations

import argparse
import json

from peft_framework.config import load_config
from peft_framework.training import run_experiments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a config-driven PEFT experiment.")
    parser.add_argument("--config", required=True, help="Path to a YAML experiment config.")
    parser.add_argument("--smoke", action="store_true", help="Enable smoke mode regardless of config value.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.smoke:
        from dataclasses import replace

        config = replace(config, runtime=replace(config.runtime, smoke_mode=True))
    results = run_experiments(config)
    metrics = results[0].metrics if len(results) == 1 else [result.metrics for result in results]
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
