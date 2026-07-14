"""Integration tests for standalone PFK SingleOutputGP provider routes."""

from __future__ import annotations

import numpy as np
import pytest

from mojogp import SingleOutputGP
from mojogp.feature_support import feature_warnings_suppressed
from mojogp.kernel import Kernel


pytestmark = [pytest.mark.integration, pytest.mark.gpu]


@pytest.fixture(scope="module", autouse=True)
def _require_cuda_gpu():
    import torch

    assert torch.cuda.is_available(), "CUDA GPU required for PFK provider route tests"


def _pfk_data(seed: int = 123, n: int = 2000, d: int = 4):
    rng = np.random.default_rng(seed)
    X = rng.gamma(shape=2.0, scale=1.0, size=(n, d)).astype(np.float32)
    X = X / X.sum(axis=1, keepdims=True)
    y = (
        np.sin(4.0 * X[:, 0])
        + 0.5 * np.cos(3.0 * X[:, 1])
        + 0.05 * rng.standard_normal(n)
    ).astype(np.float32)
    X_test = rng.gamma(shape=2.0, scale=1.0, size=(6, d)).astype(np.float32)
    X_test = X_test / X_test.sum(axis=1, keepdims=True)
    return X, y, X_test


def _fit_pfk_route(method: str, X: np.ndarray, y: np.ndarray) -> SingleOutputGP:
    gp = SingleOutputGP(kernel=Kernel.pfk(inverse_temperature=0.9, outputscale=1.1))
    with feature_warnings_suppressed():
        gp.fit(
            X,
            y,
            max_iterations=1,
            learning_rate=1e-8,
            initial_noise=0.08,
            initial_params=np.array([0.9, 1.1], dtype=np.float32),
            method=method,
            max_cg_iterations=12,
            cg_tolerance=5e-2,
            num_probes=1,
            max_tridiag_iterations=4,
            preconditioner_rank=0,
            use_preconditioner=False,
            verbose=False,
        )
    return gp


def test_pfk_materialized_and_matrix_free_routes_fit_and_predict_consistently():
    X, y, X_test = _pfk_data()
    means = {}

    for method in ("materialized", "matrix_free"):
        gp = _fit_pfk_route(method, X, y)
        train_info = gp.backend_train_info
        assert train_info is not None
        assert train_info["training_route"] == method
        assert train_info["materialization_mode"] == (1 if method == "materialized" else 0)
        assert train_info["pfk_route"] == "standalone_descriptor"
        assert train_info["pfk_formula"] == "exp(-t * (1 - BC))"
        assert np.all(np.isfinite(gp.nll_history))

        pred = gp.predict(X_test, variance_method="mean_only", method=method)
        assert pred.mean.shape == (X_test.shape[0],)
        assert np.all(np.isfinite(pred.mean))

        predict_info = gp.backend_predict_info
        assert predict_info is not None
        assert predict_info["prediction_method"] == method
        assert predict_info["pfk_route"] == "standalone_descriptor"
        assert predict_info["pfk_formula"] == "exp(-t * (1 - BC))"
        means[method] = pred.mean

    np.testing.assert_allclose(
        means["materialized"],
        means["matrix_free"],
        rtol=5e-2,
        atol=5e-2,
    )


def test_pfk_fit_rejects_negative_descriptors_before_backend_compile():
    gp = SingleOutputGP(kernel=Kernel.pfk())
    X = np.array([[1.0, 0.0], [0.5, -0.1]], dtype=np.float32)
    y = np.array([0.0, 1.0], dtype=np.float32)

    with pytest.raises(ValueError, match="negative PFK descriptor"):
        gp.fit(X, y, max_iterations=1, method="matrix_free", verbose=False)
