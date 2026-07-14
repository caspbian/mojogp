"""Isolated GPyTorch reference runners for GPU surface comparisons."""

from __future__ import annotations

from dataclasses import asdict
import sys
from typing import Any, Mapping

import numpy as np

from tests.shared.subprocess_harness import run_child_main, run_isolated_case


MODULE_NAME = "tests.system.gpytorch_reference_subprocess"


def _release_parent_gpu_state_before_child() -> None:
    """Free parent-held MojoGP GPU state before launching reference children."""
    import gc

    gc.collect()
    if "mojogp" in sys.modules:
        try:
            from mojogp._provider_lifecycle import revoke_provider_leases
            from mojogp._provider_runtime import reclaim_provider_bundles

            revoke_provider_leases(include_live_owners=True)
            reclaim_provider_bundles(include_live_owners=True)
        except Exception:
            pass

    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def run_gpytorch_reference_case(
    payload: Mapping[str, Any],
    *,
    timeout: int = 900,
) -> dict[str, Any]:
    """Run a GPyTorch reference case in a clean subprocess."""
    _release_parent_gpu_state_before_child()
    return run_isolated_case(
        module=MODULE_NAME,
        payload=payload,
        timeout=timeout,
        description="Isolated GPyTorch reference run failed",
    )


def _array(payload: Mapping[str, Any], key: str, *, dtype=np.float32) -> np.ndarray:
    return np.asarray(payload[key], dtype=dtype)


def _single_output_reference(payload: Mapping[str, Any]) -> dict[str, Any]:
    from tests.system.test_prediction_accuracy_gpytorch import (
        TestSingleOutputPredictionAccuracy,
    )

    runner = TestSingleOutputPredictionAccuracy()
    model, train_result = runner._train_gpytorch(
        _array(payload, "X_train"),
        _array(payload, "y_train"),
        str(payload["kernel"]),
        int(payload["n_iterations"]),
        float(payload["lr"]),
        int(payload["seed"]),
    )
    mean, variance, pred_time = runner._predict_gpytorch(model, _array(payload, "X_test"))
    return {
        "mean": mean,
        "variance": variance,
        "prediction_time_s": float(pred_time),
        "train_result": train_result,
    }


def _ard_reference(payload: Mapping[str, Any]) -> dict[str, Any]:
    from tests.system.test_ard_gpytorch_surface import TestARDPredictionAccuracy

    runner = TestARDPredictionAccuracy()
    model, lengthscales, train_time = runner._train_gpytorch_ard(
        _array(payload, "X_train"),
        _array(payload, "y_train"),
        str(payload["kernel"]),
        int(payload["n_iterations"]),
        float(payload["lr"]),
        int(payload["seed"]),
    )
    mean, variance = runner._predict_gpytorch_ard(model, _array(payload, "X_test"))
    return {
        "mean": mean,
        "variance": variance,
        "lengthscales": lengthscales,
        "train_time_s": float(train_time),
    }


def _multi_output_reference(payload: Mapping[str, Any]) -> dict[str, Any]:
    from tests.system.test_multi_output_gpytorch_surface import (
        TestMultiOutputPredictionAccuracy,
    )

    runner = TestMultiOutputPredictionAccuracy()
    model, task_covariance, train_time = runner._train_gpytorch_multi_output(
        _array(payload, "X_train"),
        _array(payload, "Y_train"),
        str(payload["kernel"]),
        int(payload["num_tasks"]),
        int(payload["n_iterations"]),
        float(payload["lr"]),
        int(payload["seed"]),
    )
    mean, variance = runner._predict_gpytorch_multi_output(model, _array(payload, "X_test"))
    return {
        "mean": mean,
        "variance": variance,
        "task_covariance": task_covariance,
        "train_time_s": float(train_time),
    }


def _handle(payload: dict[str, Any], _session: Any) -> dict[str, Any]:
    case = str(payload["case"])
    if case == "single_output_comparison":
        from tests.system.test_prediction_accuracy_gpytorch import (
            TestSingleOutputPredictionAccuracy,
        )

        runner = TestSingleOutputPredictionAccuracy()
        return {"payload": asdict(
            runner._run_comparison(
                str(payload["kernel"]),
                int(payload["n_train"]),
                int(payload["n_test"]),
                int(payload["d"]),
                int(payload["n_iterations"]),
                float(payload["lr"]),
                int(payload["seed"]),
            )
        )}
    if case == "ard_comparison":
        from tests.system.test_ard_gpytorch_surface import TestARDPredictionAccuracy

        runner = TestARDPredictionAccuracy()
        return {"payload": asdict(
            runner._run_comparison(
                str(payload["kernel"]),
                int(payload["n_train"]),
                int(payload["n_test"]),
                int(payload["d"]),
                int(payload["relevant_dims"]),
                int(payload["n_iterations"]),
                float(payload["lr"]),
                int(payload["seed"]),
            )
        )}
    if case == "multi_output_comparison":
        from tests.system.test_multi_output_gpytorch_surface import (
            TestMultiOutputPredictionAccuracy,
        )

        runner = TestMultiOutputPredictionAccuracy()
        return {"payload": asdict(
            runner._run_comparison(
                str(payload["kernel"]),
                int(payload["n_train"]),
                int(payload["n_test"]),
                int(payload["d"]),
                int(payload["num_tasks"]),
                str(payload["task_correlation"]),
                int(payload["n_iterations"]),
                float(payload["lr"]),
                int(payload["seed"]),
            )
        )}
    if case == "single_output":
        return {"payload": _single_output_reference(payload)}
    if case == "ard":
        return {"payload": _ard_reference(payload)}
    if case == "multi_output":
        return {"payload": _multi_output_reference(payload)}
    raise ValueError(f"Unknown GPyTorch reference case: {case}")


if __name__ == "__main__":
    raise SystemExit(run_child_main(_handle))
