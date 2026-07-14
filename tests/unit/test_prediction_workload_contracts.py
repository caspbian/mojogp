"""Contracts for shared benchmark prediction workload sizing."""

from __future__ import annotations

import importlib

import pytest

import tests.benchmarks.prediction_workload as prediction_workload


@pytest.fixture
def reloaded_prediction_workload(monkeypatch):
    def reload_module():
        return importlib.reload(prediction_workload)

    yield reload_module
    monkeypatch.delenv("MOJOGP_BENCHMARK_QUICK", raising=False)
    monkeypatch.delenv("MOJOGP_BENCHMARK_PREDICTION_N_TEST", raising=False)
    monkeypatch.delenv("MOJOGP_BENCHMARK_VRAM_TIER_OVERRIDE", raising=False)
    importlib.reload(prediction_workload)


def test_default_prediction_workload_uses_public_canonical_size(
    monkeypatch,
    reloaded_prediction_workload,
):
    monkeypatch.delenv("MOJOGP_BENCHMARK_QUICK", raising=False)
    monkeypatch.delenv("MOJOGP_BENCHMARK_PREDICTION_N_TEST", raising=False)
    monkeypatch.setenv("MOJOGP_BENCHMARK_VRAM_TIER_OVERRIDE", "small")

    module = reloaded_prediction_workload()

    assert module.BENCHMARK_PREDICTION_N_TEST == 5000
    assert module.prediction_x_test_core_targets("minimal") == [1000, 5000]


def test_xsmall_prediction_workload_uses_local_vram_size(
    monkeypatch,
    reloaded_prediction_workload,
):
    monkeypatch.delenv("MOJOGP_BENCHMARK_QUICK", raising=False)
    monkeypatch.delenv("MOJOGP_BENCHMARK_PREDICTION_N_TEST", raising=False)
    monkeypatch.setenv("MOJOGP_BENCHMARK_VRAM_TIER_OVERRIDE", "xsmall")

    module = reloaded_prediction_workload()

    assert module.BENCHMARK_PREDICTION_N_TEST == 3000
    assert module.prediction_x_test_core_targets("minimal") == [1000, 3000]


def test_quick_prediction_workload_uses_small_gpu_readiness_size(
    monkeypatch,
    reloaded_prediction_workload,
):
    monkeypatch.setenv("MOJOGP_BENCHMARK_QUICK", "1")
    monkeypatch.delenv("MOJOGP_BENCHMARK_PREDICTION_N_TEST", raising=False)

    module = reloaded_prediction_workload()

    assert module.BENCHMARK_PREDICTION_N_TEST == 1000
    assert module.prediction_x_test_core_targets("minimal") == [1000]


def test_explicit_prediction_workload_override_wins_over_quick_mode(
    monkeypatch,
    reloaded_prediction_workload,
):
    monkeypatch.setenv("MOJOGP_BENCHMARK_QUICK", "1")
    monkeypatch.setenv("MOJOGP_BENCHMARK_PREDICTION_N_TEST", "1234")

    module = reloaded_prediction_workload()

    assert module.BENCHMARK_PREDICTION_N_TEST == 1234
    assert 1234 in module.prediction_x_test_core_targets("minimal")
