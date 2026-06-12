"""Tests for evaluation metrics."""

import math

import pytest

from peft_framework.evaluation.metrics import add_perplexity


def test_add_perplexity_computes_exp_of_eval_loss():
    metrics = {"eval_loss": 0.5}
    result = add_perplexity(metrics)
    assert result["perplexity"] == pytest.approx(math.exp(0.5))


def test_add_perplexity_returns_original_when_no_eval_loss():
    metrics = {"train_loss": 0.3}
    result = add_perplexity(metrics)
    assert "perplexity" not in result or result is metrics


def test_add_perplexity_handles_inf():
    """Very large eval_loss should produce inf perplexity."""
    metrics = {"eval_loss": 800.0}
    result = add_perplexity(metrics)
    assert result["perplexity"] == float("inf")


def test_add_perplexity_handles_negative_loss():
    """eval_loss shouldn't be negative in practice, but handle gracefully."""
    metrics = {"eval_loss": -1.0}
    result = add_perplexity(metrics)
    assert result["perplexity"] == pytest.approx(math.exp(-1.0))


def test_add_perplexity_preserves_other_keys():
    metrics = {"eval_loss": 0.1, "train_loss": 0.5, "extra": "value"}
    result = add_perplexity(metrics)
    assert result["train_loss"] == 0.5
    assert result["extra"] == "value"