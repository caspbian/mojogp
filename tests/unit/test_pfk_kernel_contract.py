"""Unit tests for the internal standalone PFK kernel contract."""

import numpy as np
import pytest

from mojogp.feature_support import (
    FeatureStatus,
    InDevelopmentFeatureWarning,
    TABLE_MAIN,
    check_feature_support,
    surface_for_single_output,
)
from mojogp.kernel import Kernel, KernelType


def _manual_pfk_matrix(X: np.ndarray, X2: np.ndarray, params: np.ndarray) -> np.ndarray:
    inverse_temperature = float(params[0])
    outputscale = float(params[1])
    X64 = np.asarray(X, dtype=np.float64)
    X264 = np.asarray(X2, dtype=np.float64)
    eps = 1.0e-12

    sums = X64.sum(axis=1, keepdims=True)
    sums2 = X264.sum(axis=1, keepdims=True)
    p = np.divide(X64, sums, out=np.zeros_like(X64), where=sums > eps)
    p2 = np.divide(X264, sums2, out=np.zeros_like(X264), where=sums2 > eps)
    bc = np.sqrt(p[:, np.newaxis, :] * p2[np.newaxis, :, :]).sum(axis=2)
    bc = np.where((sums <= eps) & (sums2.T <= eps), 1.0, bc)
    bc = np.clip(bc, 0.0, 1.0)
    return (outputscale * np.exp(-inverse_temperature * (1.0 - bc))).astype(np.float32)


def test_pfk_factory_defines_parameter_contract():
    kernel = Kernel.pfk(inverse_temperature=0.7, outputscale=1.8)

    assert kernel.kernel_type == KernelType.PFK
    assert kernel.num_params() == 2
    assert kernel.get_param_names() == [
        "pfk_inverse_temperature",
        "pfk_outputscale",
    ]
    np.testing.assert_allclose(
        kernel.get_initial_params(),
        np.array([0.7, 1.8], dtype=np.float32),
    )


def test_pfk_factory_rejects_unsupported_options():
    with pytest.raises(ValueError, match="ard=True"):
        Kernel.pfk(ard=True)
    with pytest.raises(ValueError, match="active_dims"):
        Kernel.pfk(active_dims=[0])
    with pytest.raises(ValueError, match="positive"):
        Kernel.pfk(inverse_temperature=0.0)
    with pytest.raises(ValueError, match="positive"):
        Kernel.pfk(outputscale=-1.0)


def test_pfk_dense_evaluation_matches_bhattacharyya_formula():
    kernel = Kernel.pfk()
    X = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.25, 0.75, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    X2 = np.array(
        [
            [0.5, 0.5, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    params = np.array([0.8, 1.7], dtype=np.float32)

    actual = kernel.evaluate(X, X2, params=params)
    expected = _manual_pfk_matrix(X, X2, params)

    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_pfk_dense_evaluation_rejects_negative_descriptors():
    kernel = Kernel.pfk()
    X = np.array([[1.0, -0.1]], dtype=np.float32)

    with pytest.raises(ValueError, match="non-negative"):
        kernel.evaluate(X)


def test_pfk_feature_registry_marks_route_in_development():
    surface = surface_for_single_output(is_mixed=False)

    with pytest.warns(InDevelopmentFeatureWarning, match="Persistence Fisher style kernel"):
        entry = check_feature_support(TABLE_MAIN, surface, "topological_pfk")

    assert entry.status == FeatureStatus.IN_DEV
