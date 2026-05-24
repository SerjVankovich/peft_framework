"""Small metric helpers used by the runner."""

from __future__ import annotations

import math
from typing import Any


def add_perplexity(metrics: dict[str, Any]) -> dict[str, Any]:
    eval_loss = metrics.get("eval_loss")
    if eval_loss is None:
        return metrics
    try:
        metrics["perplexity"] = math.exp(float(eval_loss))
    except OverflowError:
        metrics["perplexity"] = float("inf")
    return metrics
