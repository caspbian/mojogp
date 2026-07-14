"""MojoGP benchmark iteration timing contracts."""

import numpy as np
import pytest

from tests.accuracy_benchmarks.run_accuracy_case import _speed_result
from tests.shared.benchmarking import mojogp_runners
from tests.shared.benchmarking.gpytorch_models import (
    _direct_iteration_timing_payload as gpytorch_direct_iteration_timing_payload,
)
from tests.shared.benchmarking.mojogp_runners import direct_iteration_timing_payload


def test_direct_iteration_timing_payload_summarizes_direct_times():
    payload = direct_iteration_timing_payload([10.0, 20.0, 40.0])

    assert payload["iter_timing_quality"] == "direct_per_iteration"
    assert payload["iter_times_ms"] == [10.0, 20.0, 40.0]
    assert payload["iter_time_median_ms"] == 20.0
    assert payload["iter_time_min_ms"] == 10.0
    assert payload["iter_time_max_ms"] == 40.0


def test_gpytorch_iteration_timing_payload_labels_direct_times():
    payload = gpytorch_direct_iteration_timing_payload([0.01, 0.02, 0.04])

    assert payload["iter_timing_quality"] == "direct_per_iteration"
    assert payload["iter_times_ms"] == [10.0, 20.0, 40.0]
    assert payload["iter_time_median_ms"] == 20.0


def test_accuracy_speed_result_rejects_missing_iteration_timing():
    with pytest.raises(ValueError, match="direct per-iteration timings"):
        _speed_result(
            {
                "training_time_s": 9.0,
                "iterations_run": 3,
                "max_iterations": 3,
            },
            {"mean_time_s": 0.1, "variance_time_s": 0.2, "total_time_s": 0.3},
        )


def test_run_mojogp_benchmark_uses_direct_median_iteration_timing(monkeypatch):
    timing_payload = direct_iteration_timing_payload([10.0, 20.0, 30.0])

    def fake_train(*args, **kwargs):
        return {
            "training_time_s": 9.0,
            "iterations_run": 3,
            "max_iterations": 3,
            "early_stopped": False,
            "final_nll": 1.25,
            "learned_params": {
                "lengthscale": 1.0,
                "noise": 0.1,
                "outputscale": 1.0,
            },
            "memory_stats": {},
            "lanczos_root": None,
            "lanczos_rank": 0,
            **timing_payload,
        }

    def fake_predict(*args, **kwargs):
        return {
            "mean": np.zeros(4, dtype=np.float32),
            "std": np.ones(4, dtype=np.float32),
            "mean_time_s": 0.1,
            "variance_time_s": 0.2,
            "total_time_s": 0.3,
        }

    monkeypatch.setattr(mojogp_runners, "train_mojogp_simple", fake_train)
    monkeypatch.setattr(mojogp_runners, "predict_mojogp_simple", fake_predict)

    result = mojogp_runners.run_mojogp_benchmark(
        np.zeros((4, 2), dtype=np.float32),
        np.zeros(4, dtype=np.float32),
        np.zeros((4, 2), dtype=np.float32),
        np.zeros(4, dtype=np.float32),
        kernel_type="rbf",
        method="materialized",
        n_iterations=3,
    )

    assert result.speed.ms_per_iteration == 20.0
    assert result.speed.iter_time_median_ms == 20.0
    assert result.speed.iter_timing_quality == "direct_per_iteration"
    assert result.config["iter_timing_quality"] == "direct_per_iteration"
