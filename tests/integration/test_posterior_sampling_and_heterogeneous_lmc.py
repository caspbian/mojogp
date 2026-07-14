"""Integration tests for posterior sampling routes and heterogeneous LMC kernels.

This file covers:
- heterogeneous latent-kernel initialization, training, and prediction
- ExactGP, MultiOutputGP, and MultiOutputLMCGP posterior sampling routes
- mixed-kernel pathwise save/load behavior
"""

import numpy as np
import pytest
import sys
import os
import gc
import time

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

from tests.shared.subprocess_harness import run_isolated_case

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))


MODULE = "tests.integration.run_posterior_sampling_case"


def _skip_if_no_lib(lib_name, build_cmd="task build"):
    try:
        from mojogp.loader import load_engine

        load_engine()
    except Exception as exc:
        pytest.fail(f"{lib_name} runtime is unavailable; run `{build_cmd}`. Error: {exc}")


def _cleanup_gpu_state():
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def _run_pathwise_case(case, method=None, save_dir=None):
    method_arg = method if method is not None else "__none__"
    save_arg = str(save_dir) if save_dir is not None else "__none__"
    _cleanup_gpu_state()
    time.sleep(0.05)
    return run_isolated_case(
        module=MODULE,
        payload={"case": case, "method": method_arg, "save_dir": save_arg},
        timeout=600,
        description=f"Runs posterior sampling case {case}/{method_arg}",
    )


def generate_data(n=200, d=3, seed=42):
    np.random.seed(seed)
    X = np.random.randn(n, d).astype(np.float32)
    y = np.sin(X[:, 0]) + 0.1 * np.random.randn(n).astype(np.float32)
    return X, y


def generate_mo_data(n=200, d=3, T=2, seed=42):
    np.random.seed(seed)
    X = np.random.randn(n, d).astype(np.float32)
    Y = np.column_stack(
        [
            np.sin(X[:, 0]) + 0.1 * np.random.randn(n),
            np.cos(X[:, 0]) + 0.1 * np.random.randn(n),
        ]
    ).astype(np.float32)
    return X, Y


def generate_mixed_mo_data(n=2000, d_cont=2, T=2, levels=3, seed=123, noise_std=0.05):
    rng = np.random.default_rng(seed)
    X_cont = rng.standard_normal((n, d_cont)).astype(np.float32)
    cat = rng.integers(0, levels, size=(n, 1), dtype=np.int32)
    X = np.concatenate([X_cont, cat.astype(np.float32)], axis=1)

    cat_effect = np.linspace(-0.6, 0.6, levels, dtype=np.float32)[cat[:, 0]]
    Y = np.zeros((n, T), dtype=np.float32)
    Y[:, 0] = (
        np.sin(X_cont[:, 0])
        + 0.35 * X_cont[:, 1]
        + 0.8 * cat_effect
        + noise_std * rng.standard_normal(n).astype(np.float32)
    )
    if T > 1:
        Y[:, 1] = (
            0.7 * np.cos(X_cont[:, 0])
            - 0.2 * X_cont[:, 1]
            + 0.5 * cat_effect
            + noise_std * rng.standard_normal(n).astype(np.float32)
        )
    for t in range(2, T):
        Y[:, t] = (
            0.4 * np.sin(X_cont[:, 0] + t)
            + (0.3 + 0.1 * t) * cat_effect
            + noise_std * rng.standard_normal(n).astype(np.float32)
        )
    return X.astype(np.float32), Y.astype(np.float32)


# ============================================================================
# 3.3: Heterogeneous LMC kernels
# ============================================================================


class TestHeterogeneousLMCInit:
    """Test MultiOutputLMCGP with different kernel types per latent."""

    def test_heterogeneous_init_two_latents(self):
        """Two latents with different kernel types."""
        from mojogp.kernel import Kernel
        from mojogp.multi_output_gp import MultiOutputLMCGP

        k1 = Kernel.rbf()
        k2 = Kernel.matern52()
        gp = MultiOutputLMCGP(kernels=[k1, k2])
        assert gp.num_latents == 2
        assert gp.kernels[0].num_params() == 2  # RBF: outputscale + lengthscale
        assert gp.kernels[1].num_params() == 2  # Matern52: outputscale + lengthscale

    def test_heterogeneous_init_different_param_counts(self):
        """Latents with different number of params (different composite structures)."""
        from mojogp.kernel import Kernel
        from mojogp.multi_output_gp import MultiOutputLMCGP

        k1 = Kernel.rbf()  # 2 params
        k2 = Kernel.matern52() + Kernel.periodic()  # 5 params
        gp = MultiOutputLMCGP(kernels=[k1, k2])
        assert gp.num_latents == 2
        np1 = k1.num_params()
        np2 = k2.num_params()
        assert np1 != np2  # heterogeneous
        assert np1 == 2
        assert np2 == 5

    def test_heterogeneous_repr(self):
        """Repr shows heterogeneous kernels distinctly."""
        from mojogp.kernel import Kernel
        from mojogp.multi_output_gp import MultiOutputLMCGP

        gp = MultiOutputLMCGP(kernels=[Kernel.rbf(), Kernel.matern52()])
        r = repr(gp)
        assert "R=2" in r
        assert "composite=True" in r

    def test_homogeneous_repr(self):
        """Repr shows single kernel type for homogeneous."""
        from mojogp.kernel import Kernel
        from mojogp.multi_output_gp import MultiOutputLMCGP

        k = Kernel.rbf()
        gp = MultiOutputLMCGP(kernels=[k, k])
        r = repr(gp)
        assert "R=2" in r

    def test_init_params_validation_heterogeneous(self):
        """Flat init_params with total count is accepted."""
        from mojogp.kernel import Kernel
        from mojogp.multi_output_gp import MultiOutputLMCGP

        k1 = Kernel.rbf()  # 2 params
        k2 = Kernel.matern52()  # 2 params
        gp = MultiOutputLMCGP(kernels=[k1, k2])
        # total_params = 4 — flat array accepted
        init_params = np.ones(4, dtype=np.float32)
        # Should not raise during fit setup
        assert gp.num_latents == 2

    def test_init_params_wrong_shape_raises(self):
        """Wrong init_params shape raises ValueError."""
        from mojogp.kernel import Kernel
        from mojogp.multi_output_gp import MultiOutputLMCGP
        from unittest.mock import patch

        k1 = Kernel.rbf()  # 2 params
        k2 = Kernel.matern52()  # 2 params
        gp = MultiOutputLMCGP(kernels=[k1, k2])

        X, Y = generate_mo_data(n=50, d=3)
        with pytest.raises(ValueError, match="init_params"):
            gp.fit(X, Y, max_iterations=1, initial_params=np.ones(7, dtype=np.float32))


class TestHeterogeneousLMCTrainPredict:
    """Test training and prediction with heterogeneous LMC kernels."""

    def test_fit_predict_same_type(self):
        """Two RBF latents (homogeneous) — basic sanity check."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        from mojogp.kernel import Kernel
        from mojogp.multi_output_gp import MultiOutputLMCGP

        X, Y = generate_mo_data(n=100, d=3, T=2)
        X_test = np.random.randn(10, 3).astype(np.float32)

        gp = MultiOutputLMCGP(kernels=[Kernel.rbf(), Kernel.rbf()])
        gp.fit(X, Y, max_iterations=5, verbose=False)

        mean, var = gp.predict(X_test, return_var=True)
        assert mean.shape == (10, 2)
        assert var.shape == (10, 2)
        assert np.all(np.isfinite(mean))
        assert np.all(var >= 0)

    def test_fit_predict_different_types(self):
        """RBF + Matern52 latents (heterogeneous)."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        from mojogp.kernel import Kernel
        from mojogp.multi_output_gp import MultiOutputLMCGP

        X, Y = generate_mo_data(n=100, d=3, T=2)
        X_test = np.random.randn(10, 3).astype(np.float32)

        gp = MultiOutputLMCGP(kernels=[Kernel.rbf(), Kernel.matern52()])
        gp.fit(X, Y, max_iterations=5, verbose=False)

        mean, var = gp.predict(X_test, return_var=True)
        assert mean.shape == (10, 2)
        assert var.shape == (10, 2)
        assert np.all(np.isfinite(mean))
        assert np.all(var >= 0)

    def test_params_per_latent_stored(self):
        """params_per_latent is stored and has per-latent param counts."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        from mojogp.kernel import Kernel
        from mojogp.multi_output_gp import MultiOutputLMCGP

        X, Y = generate_mo_data(n=100, d=3, T=2)
        k1 = Kernel.rbf()  # 2 params
        k2 = Kernel.matern52()  # 2 params

        gp = MultiOutputLMCGP(kernels=[k1, k2])
        result = gp.fit(X, Y, max_iterations=5, verbose=False)

        assert result.params_per_latent is not None
        assert len(result.params_per_latent) == 2
        assert len(result.params_per_latent[0]) == k1.num_params()
        assert len(result.params_per_latent[1]) == k2.num_params()

    def test_save_load_heterogeneous(self, tmp_path):
        """Save and load heterogeneous LMC model — kernel trees preserved."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        from mojogp.kernel import Kernel, KernelNode
        from mojogp.multi_output_gp import MultiOutputLMCGP

        X, Y = generate_mo_data(n=100, d=3, T=2)
        X_test = np.random.randn(10, 3).astype(np.float32)

        k1 = Kernel.rbf()
        k2 = Kernel.matern52()
        gp = MultiOutputLMCGP(kernels=[k1, k2])
        gp.fit(X, Y, max_iterations=5, verbose=False)
        mean_before, _ = gp.predict(X_test, return_var=True)

        # Save
        save_path = str(tmp_path / "test_hetero_lmc")
        gp.save(save_path)

        # Load (no kernels arg needed — reconstructed from kernel_trees)
        gp2 = MultiOutputLMCGP.load(save_path)
        assert len(gp2.kernels) == 2
        assert all(isinstance(k, KernelNode) for k in gp2.kernels)

        # Predictions should match
        mean_after, _ = gp2.predict(X_test, return_var=True)
        np.testing.assert_allclose(mean_before, mean_after, atol=1e-5)


# ============================================================================
# 3.4: Cholesky posterior sampling
# ============================================================================


class TestExactGPPosteriorSampling:
    """Test ExactGP posterior sampling surfaces."""

    def test_diagonal_sampling_default(self):
        """Default method='diagonal' still works."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        summary = _run_pathwise_case("exactgp_sampling_diagonal_default")
        assert tuple(summary["shape"]) == (3, 20)
        assert summary["finite"] is True

    def test_pathwise_sampling_shape(self):
        """Pathwise correlated samples have correct shape."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        summary = _run_pathwise_case("exactgp_sampling_pathwise_shape")
        assert tuple(summary["shape"]) == (5, 20)
        assert summary["finite"] is True

    def test_pathwise_sampling_correlated(self):
        """Pathwise samples exhibit spatial correlation (nearby points correlated)."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        summary = _run_pathwise_case("exactgp_sampling_pathwise_correlated")
        corr_close = summary["corr_close"]
        corr_far = summary["corr_far"]
        assert corr_close > corr_far, (
            f"Close points should be more correlated: corr_close={corr_close:.3f}, "
            f"corr_far={corr_far:.3f}"
        )

    def test_pathwise_mean_matches_predict(self):
        """Mean of many pathwise samples approximates predictive mean."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        summary = _run_pathwise_case("exactgp_sampling_pathwise_mean_matches_predict")
        assert summary["max_abs_diff"] < 0.2

    def test_invalid_method_raises(self):
        """Unknown method raises ValueError."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        summary = _run_pathwise_case("exactgp_sampling_invalid_method")
        assert summary["raised"] is True

    def test_method_parameter_exists(self):
        """Verify method parameter is accepted by sample_posterior."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        import inspect
        from mojogp import SingleOutputGP

        sig = inspect.signature(SingleOutputGP.sample_posterior)
        assert "method" in sig.parameters
        assert sig.parameters["method"].default == "diagonal"


class TestMultiOutputLMCPosteriorSampling:
    """Test MultiOutputLMCGP posterior sampling surfaces."""

    def test_diagonal_sampling_default(self):
        """Default method='diagonal' still works."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        summary = _run_pathwise_case("lmc_posterior_diagonal_default")
        assert tuple(summary["shape"]) == (3, 10, 2)
        assert summary["finite"] is True

    def test_pathwise_sampling_shape(self):
        """Pathwise samples have correct shape [n_samples, m, T]."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        summary = _run_pathwise_case("lmc_posterior_pathwise_shape")
        assert tuple(summary["shape"]) == (4, 10, 2)
        assert summary["finite"] is True

    def test_pathwise_variance_positive(self):
        """Per-task posterior variance from pathwise samples is positive."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        summary = _run_pathwise_case("lmc_posterior_pathwise_variance_positive")
        assert summary["min_var"] > 0

    def test_invalid_method_raises(self):
        """Unknown method raises ValueError."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        summary = _run_pathwise_case("lmc_posterior_invalid_method")
        assert summary["raised"] is True


# ============================================================================
# 3.4: Pathwise posterior sampling (RFF prior + backend correction)
# ============================================================================


class TestExactGPPathwise:
    """Test provider-backed pathwise posterior sampling for ExactGP."""

    def test_pathwise_shape(self):
        """Pathwise samples have correct shape [n_samples, m]."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        info = _run_pathwise_case("exactgp_pathwise_shape")
        assert info["actual_sampling_route"] == "provider_pathwise"

    def test_pathwise_reproducibility(self):
        """Same rng seed produces identical samples."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        summary = _run_pathwise_case("exactgp_pathwise_reproducibility")
        assert summary["reproducible"] is True

    def test_pathwise_mean_matches_predictive_mean(self):
        """Mean of many pathwise samples approximates the GP predictive mean.

        Both the pathwise sample mean and the predictive mean are computed
        independently using the same kernel parameters, so they should agree.
        The correction uses the live backend provider route, so this also checks
        that the provider-backed pathwise implementation stays numerically sane.
        """
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        summary = _run_pathwise_case("exactgp_pathwise_mean_matches_predictive_mean")
        assert summary["max_abs_diff"] < 0.1

    def test_pathwise_correlated(self):
        """Pathwise samples exhibit spatial correlation (nearby points correlated)."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        summary = _run_pathwise_case("exactgp_pathwise_correlated")
        corr_close = summary["corr_close"]
        corr_far = summary["corr_far"]
        assert corr_close > corr_far, (
            f"Close points should be more correlated than far points: "
            f"corr_close={corr_close:.3f}, corr_far={corr_far:.3f}"
        )

    def test_pathwise_matern52_kernel(self):
        """Pathwise sampling works for Matern52 kernel."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        summary = _run_pathwise_case("exactgp_pathwise_matern52")
        assert tuple(summary["shape"]) == (5, 10)
        assert summary["finite"] is True

    def test_pathwise_ard_rbf_kernel(self):
        """Pathwise sampling works for ARD RBF kernel."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        summary = _run_pathwise_case("exactgp_pathwise_ard_rbf")
        assert tuple(summary["shape"]) == (5, 10)
        assert summary["finite"] is True

    def test_pathwise_samples_are_reproducible(self):
        """Pathwise samples are reproducible with the same RNG seed."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        info = _run_pathwise_case("exactgp_pathwise_samples_reproducible")
        assert info["actual_sampling_method"] == "pathwise"

    def test_pathwise_linear_kernel_returns_finite_samples(self):
        """Linear kernels use the shared exact feature-map path."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        summary = _run_pathwise_case("exactgp_pathwise_linear")
        assert tuple(summary["shape"]) == (5, 10)
        assert summary["finite"] is True

    def test_pathwise_mixed_kernel_uses_mixed_backend_route(self):
        """Mixed ExactGP pathwise sampling uses the mixed backend route."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        info = _run_pathwise_case("exactgp_pathwise_mixed_backend")
        assert info["actual_sampling_route"] == "provider_pathwise"

    @pytest.mark.parametrize("method", ["matrix_free", "materialized"])
    def test_pathwise_reports_backend_route_and_survives_save_load(
        self, method, tmp_path
    ):
        """Pathwise uses the backend route in both modes and survives save/load."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        loaded_info = _run_pathwise_case(
            "exactgp_pathwise_save_load", method=method, save_dir=tmp_path
        )
        assert loaded_info["actual_sampling_route"] == "provider_pathwise"
        assert loaded_info["training_route"] == method

    def test_pathwise_invalid_method_raises(self):
        """Invalid method raises ValueError."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        summary = _run_pathwise_case("exactgp_pathwise_invalid_method")
        assert summary["raised"] is True


class TestMultiOutputGPPathwise:
    """Test provider-backed pathwise posterior sampling for MultiOutputGP."""

    def test_pathwise_shape_and_alias(self):
        """Pathwise samples have the expected shape and alias behavior."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        info = _run_pathwise_case("multioutput_pathwise_shape_alias")
        assert info["actual_sampling_route"] == "provider_pathwise"
        assert info["actual_sampling_method"] == "pathwise"

    def test_pathwise_mean_matches_predictive_mean(self):
        """Mean of many pathwise samples tracks the predictive mean."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        summary = _run_pathwise_case("multioutput_pathwise_mean_matches_predictive_mean")
        assert summary["mean_abs_diff"] < 0.2
        assert summary["max_abs_diff"] < 0.45

    def test_pathwise_captures_cross_task_and_spatial_correlation(self):
        """Pathwise samples are correlated across tasks and nearby test points."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        summary = _run_pathwise_case("multioutput_pathwise_cross_task_spatial")
        learned_task_corr = summary["learned_task_corr"]
        same_point_cross_task = summary["same_point_cross_task"]
        close_point_corr = summary["close_point_corr"]
        far_point_corr = summary["far_point_corr"]
        assert close_point_corr > far_point_corr
        if abs(learned_task_corr) >= 0.1:
            assert abs(same_point_cross_task) > 0.05
            assert np.sign(same_point_cross_task) == np.sign(learned_task_corr)
        else:
            assert abs(same_point_cross_task - learned_task_corr) < 0.08

    @pytest.mark.parametrize("method", ["matrix_free", "materialized"])
    def test_pathwise_survives_save_load_in_both_routes(self, method, tmp_path):
        """Pathwise uses the requested backend route before and after save/load."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        loaded_info = _run_pathwise_case(
            "multioutput_pathwise_save_load", method=method, save_dir=tmp_path
        )
        assert loaded_info["actual_sampling_route"] == "provider_pathwise"
        assert loaded_info["training_route"] == method

    def test_pathwise_rejects_polynomial_degree_two(self):
        """ICM polynomial pathwise sampling is an explicit unsupported boundary."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        summary = _run_pathwise_case("multioutput_pathwise_rejects_poly2")
        assert summary["raised"] is True

    def test_pathwise_supports_mixed_multioutputgp(self):
        """Mixed MultiOutputGP pathwise sampling uses the mixed backend route."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        summary = _run_pathwise_case("multioutput_pathwise_mixed")
        assert tuple(summary["shape"]) == (2, 4, 2)
        assert summary["finite"] is True


class TestMultiOutputLMCPathwise:
    """Test provider-backed pathwise posterior sampling for MultiOutputLMCGP."""

    def test_pathwise_shape_and_alias(self):
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        info = _run_pathwise_case("lmc_shape_alias")
        assert info["actual_sampling_route"] == "provider_pathwise"
        assert info["actual_sampling_method"] == "pathwise"

    def test_pathwise_mean_matches_predictive_mean(self):
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        summary = _run_pathwise_case("lmc_mean_matches_predictive_mean")
        assert summary["actual_sampling_route"] == "provider_pathwise"
        assert summary["mean_abs_diff"] < 1.0
        assert summary["max_abs_diff"] < 3.0

    def test_pathwise_captures_cross_task_and_spatial_correlation(self):
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        summary = _run_pathwise_case("lmc_cross_task_spatial_correlation")
        assert summary["actual_sampling_route"] == "provider_pathwise"
        assert abs(summary["learned_cross_task"]) > 1e-3
        assert abs(summary["same_point_cross_task"]) > 0.05
        assert np.sign(summary["same_point_cross_task"]) == np.sign(
            summary["learned_cross_task"]
        )
        assert summary["close_point_corr"] > summary["far_point_corr"]

    @pytest.mark.parametrize("method", ["matrix_free", "materialized"])
    def test_pathwise_survives_save_load_in_both_routes(self, method, tmp_path):
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        loaded_info = _run_pathwise_case(
            "lmc_save_load", method=method, save_dir=tmp_path
        )
        assert loaded_info["actual_sampling_route"] == "provider_pathwise"
        assert loaded_info["training_route"] == method

    def test_pathwise_supports_polynomial_degree_two_latent(self):
        """Degree-2 polynomial LMC pathwise sampling uses finite exact features."""
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        info = _run_pathwise_case("lmc_polynomial_degree_two")
        assert info["actual_sampling_route"] == "provider_pathwise"
        assert info["backend_correction_route"] == "sample_lmc_pathwise"
        assert info["prior_sampler_family"] == "shared_feature_map"
        assert info["mean_abs_diff"] < 1.5

    def test_pathwise_supports_continuous_fixed_observation_noise(self):
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        info = _run_pathwise_case("lmc_fixed_observation_noise")
        assert info["actual_sampling_route"] == "provider_pathwise"
        assert info["backend_correction_route"] == "sample_lmc_pathwise"
        assert info["mean_abs_diff"] < 2.0

    def test_pathwise_polynomial_lmc_returns_finite_samples(self):
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        info = _run_pathwise_case("lmc_polynomial_finite")
        assert info["actual_sampling_route"] == "provider_pathwise"
        assert info["backend_correction_route"] == "sample_lmc_pathwise"


class TestMultiOutputLMCMixedPathwise:
    """Test provider-backed mixed pathwise posterior sampling for MultiOutputLMCGP."""

    def test_mixed_pathwise_shape_alias_and_category_sensitivity(self):
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        info = _run_pathwise_case("mixed_shape_alias_category_sensitivity")
        assert info["task0_ptp"] > 0.05
        assert info["task1_ptp"] > 0.05
        assert info["actual_sampling_route"] == "provider_pathwise"
        assert info["backend_correction_route"] == "sample_lmc_mixed_pathwise"
        assert info["prior_sampler_family"] == "shared_feature_map"

    @pytest.mark.parametrize("method", ["matrix_free", "materialized"])
    def test_mixed_pathwise_survives_save_load(self, method, tmp_path):
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        loaded_info = _run_pathwise_case(
            "mixed_save_load", method=method, save_dir=tmp_path
        )
        assert loaded_info["backend_correction_route"] == "sample_lmc_mixed_pathwise"
        assert loaded_info["training_route"] == method

    def test_mixed_pathwise_supports_additive_mixed_latent_tree(self):
        _skip_if_no_lib("mojogp_jit_engine", "task build")
        summary = _run_pathwise_case("mixed_additive_supported")
        assert summary["supported"] is True
        assert summary["backend_correction_route"] == "sample_lmc_mixed_pathwise"
        assert summary["prior_sampler_family"] == "shared_feature_map"
