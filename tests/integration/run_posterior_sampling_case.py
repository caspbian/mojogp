"""Child entrypoints for posterior sampling and heterogeneous LMC tests."""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

from mojogp import Kernel, MultiOutputGP, MultiOutputLMCGP, RBF, SingleOutputGP
from tests.shared.subprocess_harness import run_child_main


def _cleanup_gpu_state() -> None:
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def generate_mo_data(n: int = 200, d: int = 3, T: int = 2, seed: int = 42):
    np.random.seed(seed)
    X = np.random.randn(n, d).astype(np.float32)
    Y = np.column_stack(
        [
            np.sin(X[:, 0]) + 0.1 * np.random.randn(n),
            np.cos(X[:, 0]) + 0.1 * np.random.randn(n),
        ]
    ).astype(np.float32)
    return X, Y


def generate_data(n: int = 200, d: int = 3, seed: int = 42):
    np.random.seed(seed)
    X = np.random.randn(n, d).astype(np.float32)
    y = np.sin(X[:, 0]) + 0.1 * np.random.randn(n).astype(np.float32)
    return X, y


def generate_mixed_mo_data(
    n: int = 2000,
    d_cont: int = 2,
    T: int = 2,
    levels: int = 3,
    seed: int = 123,
    noise_std: float = 0.05,
):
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


def _handle(payload: dict[str, object], _session) -> dict[str, object]:
    case = str(payload["case"])
    method_raw = payload.get("method")
    save_dir_raw = payload.get("save_dir")
    method = None if method_raw in (None, "__none__") else str(method_raw)
    save_dir = None if save_dir_raw in (None, "__none__") else Path(str(save_dir_raw))

    _cleanup_gpu_state()

    if case == "exactgp_sampling_diagonal_default":
        X, y = generate_data(n=200, d=2)
        X_test = np.random.randn(20, 2).astype(np.float32)

        gp = SingleOutputGP(RBF())
        gp.fit(X, y, max_iterations=5)
        samples = gp.sample_posterior(X_test, n_samples=3)
        assert samples.shape == (3, 20)
        assert np.all(np.isfinite(samples))
        result = {"shape": samples.shape, "finite": bool(np.all(np.isfinite(samples)))}
    elif case == "exactgp_sampling_pathwise_shape":
        X, y = generate_data(n=200, d=2)
        X_test = np.random.randn(20, 2).astype(np.float32)

        gp = SingleOutputGP(RBF())
        gp.fit(X, y, max_iterations=5)
        samples = gp.sample_posterior(X_test, n_samples=5, method="pathwise")
        assert samples.shape == (5, 20)
        assert np.all(np.isfinite(samples))
        result = {"shape": samples.shape, "finite": bool(np.all(np.isfinite(samples)))}
    elif case == "exactgp_sampling_pathwise_correlated":
        X, y = generate_data(n=200, d=1)
        X_test = np.array([[0.0], [0.01], [10.0], [10.01]], dtype=np.float32)

        gp = SingleOutputGP(RBF())
        gp.fit(X, y, max_iterations=10)
        samples = gp.sample_posterior(X_test, n_samples=100, method="pathwise")
        assert samples.shape == (100, 4)
        corr_close = np.corrcoef(samples[:, 0], samples[:, 1])[0, 1]
        corr_far = np.corrcoef(samples[:, 0], samples[:, 2])[0, 1]
        assert corr_close > corr_far
        result = {"corr_close": float(corr_close), "corr_far": float(corr_far)}
    elif case == "exactgp_sampling_pathwise_mean_matches_predict":
        X, y = generate_data(n=200, d=2)
        X_test = np.random.randn(5, 2).astype(np.float32)

        gp = SingleOutputGP(RBF())
        gp.fit(X, y, max_iterations=10)
        pred_mean, _ = gp.predict(X_test, return_std=True)
        samples = gp.sample_posterior(X_test, n_samples=2000, method="pathwise")
        sample_mean = samples.mean(axis=0)
        np.testing.assert_allclose(sample_mean, pred_mean, atol=0.2)
        result = {"max_abs_diff": float(np.max(np.abs(sample_mean - pred_mean)))}
    elif case == "exactgp_sampling_invalid_method":
        X, y = generate_data(n=200, d=2)
        X_test = np.random.randn(5, 2).astype(np.float32)

        gp = SingleOutputGP(RBF())
        gp.fit(X, y, max_iterations=5)
        try:
            gp.sample_posterior(X_test, method="invalid")
        except ValueError as exc:
            assert "method" in str(exc)
            result = {"raised": True}
        else:
            raise AssertionError("invalid sampling method did not raise ValueError")
    elif case == "lmc_posterior_diagonal_default":
        X, Y = generate_mo_data(n=100, d=2, T=2)
        X_test = np.random.randn(10, 2).astype(np.float32)

        gp = MultiOutputLMCGP(kernels=[Kernel.rbf()])
        gp.fit(X, Y, max_iterations=5)
        samples = gp.sample_posterior(X_test, n_samples=3)
        assert samples.shape == (3, 10, 2)
        assert np.all(np.isfinite(samples))
        result = {"shape": samples.shape, "finite": bool(np.all(np.isfinite(samples)))}
    elif case == "lmc_posterior_pathwise_shape":
        X, Y = generate_mo_data(n=100, d=2, T=2)
        X_test = np.random.randn(10, 2).astype(np.float32)

        gp = MultiOutputLMCGP(kernels=[Kernel.rbf(), Kernel.matern52()])
        gp.fit(X, Y, max_iterations=5)
        samples = gp.sample_posterior(X_test, n_samples=4, method="pathwise")
        assert samples.shape == (4, 10, 2)
        assert np.all(np.isfinite(samples))
        result = {"shape": samples.shape, "finite": bool(np.all(np.isfinite(samples)))}
    elif case == "lmc_posterior_pathwise_variance_positive":
        X, Y = generate_mo_data(n=100, d=2, T=2)
        X_test = np.random.randn(5, 2).astype(np.float32)

        gp = MultiOutputLMCGP(kernels=[Kernel.rbf()])
        gp.fit(X, Y, max_iterations=5)
        samples = gp.sample_posterior(X_test, n_samples=500, method="pathwise")
        sample_var = samples.var(axis=0)
        assert np.all(sample_var > 0)
        result = {"min_var": float(np.min(sample_var))}
    elif case == "lmc_posterior_invalid_method":
        X, Y = generate_mo_data(n=100, d=2, T=2)
        X_test = np.random.randn(5, 2).astype(np.float32)

        gp = MultiOutputLMCGP(kernels=[Kernel.rbf()])
        gp.fit(X, Y, max_iterations=5)
        try:
            gp.sample_posterior(X_test, method="invalid")
        except ValueError as exc:
            assert "method" in str(exc)
            result = {"raised": True}
        else:
            raise AssertionError("invalid sampling method did not raise ValueError")
    elif case == "exactgp_pathwise_shape":
        X, y = generate_data(n=200, d=2)
        X_test = np.random.randn(15, 2).astype(np.float32)

        gp = SingleOutputGP(kernel=Kernel.rbf(), verbose=False)
        gp.fit(X, y, max_iterations=10)
        samples = gp.sample_posterior(X_test, n_samples=5, method="pathwise")
        assert samples.shape == (5, 15)
        assert np.all(np.isfinite(samples))
        result = dict(gp.backend_sample_info)
    elif case == "exactgp_pathwise_reproducibility":
        X, y = generate_data(n=200, d=2)
        X_test = np.random.randn(10, 2).astype(np.float32)

        gp = SingleOutputGP(kernel=Kernel.rbf(), verbose=False)
        gp.fit(X, y, max_iterations=10)
        s1 = gp.sample_posterior(
            X_test, n_samples=5, method="pathwise", rng=np.random.default_rng(42)
        )
        s2 = gp.sample_posterior(
            X_test, n_samples=5, method="pathwise", rng=np.random.default_rng(42)
        )
        np.testing.assert_array_equal(s1, s2)
        result = {"reproducible": True}
    elif case == "exactgp_pathwise_mean_matches_predictive_mean":
        rng_data = np.random.default_rng(7)
        X = rng_data.standard_normal((200, 2)).astype(np.float32)
        y = np.sin(X[:, 0]).astype(np.float32)
        X_test = rng_data.standard_normal((5, 2)).astype(np.float32)

        gp = SingleOutputGP(kernel=Kernel.rbf(), verbose=False)
        gp.fit(X, y, max_iterations=20)

        tr = gp._training_result
        params = np.array(tr.params, dtype=np.float32)
        noise = float(tr.noise)
        mean_val = float(tr.mean)
        X_train = gp._X_train
        K_train = gp.kernel.evaluate(X_train, X_train, params=params)
        K_cross = gp.kernel.evaluate(X_test, X_train, params=params)
        K_reg = K_train + noise * np.eye(len(X_train), dtype=np.float32)
        y_centered = y - mean_val
        alpha = np.linalg.solve(K_reg.astype(np.float64), y_centered.astype(np.float64))
        ref_mean = (K_cross.astype(np.float64) @ alpha + mean_val).astype(np.float32)

        samples = gp.sample_posterior(
            X_test,
            n_samples=256,
            method="pathwise",
            n_rff_features=2048,
            rng=np.random.default_rng(0),
        )
        sample_mean = samples.mean(axis=0)
        np.testing.assert_allclose(sample_mean, ref_mean, atol=0.1)
        result = {"max_abs_diff": float(np.max(np.abs(sample_mean - ref_mean)))}
    elif case == "exactgp_pathwise_correlated":
        X, y = generate_data(n=200, d=1)
        X_test = np.array([[0.0], [0.01], [10.0], [10.01]], dtype=np.float32)

        gp = SingleOutputGP(kernel=Kernel.rbf(), verbose=False)
        gp.fit(X, y, max_iterations=10)
        samples = gp.sample_posterior(
            X_test, n_samples=200, method="pathwise", rng=np.random.default_rng(99)
        )
        assert samples.shape == (200, 4)
        corr_close = np.corrcoef(samples[:, 0], samples[:, 1])[0, 1]
        corr_far = np.corrcoef(samples[:, 0], samples[:, 2])[0, 1]
        assert corr_close > corr_far
        result = {"corr_close": float(corr_close), "corr_far": float(corr_far)}
    elif case == "exactgp_pathwise_matern52":
        X, y = generate_data(n=200, d=2)
        X_test = np.random.randn(10, 2).astype(np.float32)

        gp = SingleOutputGP(kernel=Kernel.matern52(), verbose=False)
        gp.fit(X, y, max_iterations=10)
        samples = gp.sample_posterior(
            X_test, n_samples=5, method="pathwise", rng=np.random.default_rng(1)
        )
        assert samples.shape == (5, 10)
        assert np.all(np.isfinite(samples))
        result = {"shape": samples.shape, "finite": bool(np.all(np.isfinite(samples)))}
    elif case == "exactgp_pathwise_ard_rbf":
        X, y = generate_data(n=200, d=3)
        X_test = np.random.randn(10, 3).astype(np.float32)

        gp = SingleOutputGP(kernel=Kernel.rbf(ard=True), verbose=False)
        gp.fit(X, y, max_iterations=10)
        samples = gp.sample_posterior(
            X_test, n_samples=5, method="pathwise", rng=np.random.default_rng(2)
        )
        assert samples.shape == (5, 10)
        assert np.all(np.isfinite(samples))
        result = {"shape": samples.shape, "finite": bool(np.all(np.isfinite(samples)))}
    elif case == "exactgp_pathwise_samples_reproducible":
        X, y = generate_data(n=200, d=2)
        X_test = np.random.randn(10, 2).astype(np.float32)

        gp = SingleOutputGP(kernel=Kernel.rbf(), verbose=False)
        gp.fit(X, y, max_iterations=10)
        s_pathwise = gp.sample_posterior(
            X_test, n_samples=5, method="pathwise", rng=np.random.default_rng(3)
        )
        s_alias = gp.sample_posterior(
            X_test, n_samples=5, method="pathwise", rng=np.random.default_rng(3)
        )
        np.testing.assert_array_equal(s_pathwise, s_alias)
        assert gp.backend_sample_info["actual_sampling_method"] == "pathwise"
        result = dict(gp.backend_sample_info)
    elif case == "exactgp_pathwise_linear":
        X, y = generate_data(n=200, d=2)
        X_test = np.random.randn(10, 2).astype(np.float32)

        gp = SingleOutputGP(kernel=Kernel.linear(), verbose=False)
        gp.fit(X, y, max_iterations=10)
        samples = gp.sample_posterior(
            X_test, n_samples=5, method="pathwise", rng=np.random.default_rng(3)
        )
        assert samples.shape == (5, 10)
        assert np.all(np.isfinite(samples))
        result = {"shape": samples.shape, "finite": bool(np.all(np.isfinite(samples)))}
    elif case == "exactgp_pathwise_mixed_backend":
        rng = np.random.default_rng(13)
        X_cont, y = generate_data(n=200, d=2, seed=13)
        cat = rng.integers(0, 3, size=(X_cont.shape[0], 1), endpoint=False).astype(
            np.float32
        )
        X = np.concatenate([X_cont, cat], axis=1).astype(np.float32)
        X_test = X[:6].copy()

        gp = SingleOutputGP(
            kernel=Kernel.rbf(active_dims=[0, 1])
            * Kernel.ehh(levels=3, active_dims=[2]),
            verbose=False,
        )
        gp.fit(X, y, max_iterations=5, method="matrix_free")
        samples = gp.sample_posterior(
            X_test, n_samples=3, method="pathwise", rng=np.random.default_rng(3)
        )
        assert samples.shape == (3, 6)
        assert np.all(np.isfinite(samples))
        result = dict(gp.backend_sample_info)
    elif case == "exactgp_pathwise_save_load":
        X, y = generate_data(n=200, d=2, seed=11)
        X_test = np.random.randn(6, 2).astype(np.float32)

        gp = SingleOutputGP(kernel=Kernel.rbf(), verbose=False)
        gp.fit(X, y, max_iterations=10, method=method)
        samples = gp.sample_posterior(
            X_test, n_samples=4, method="pathwise", rng=np.random.default_rng(7)
        )
        info = dict(gp.backend_sample_info)
        assert samples.shape == (4, 6)
        assert info["actual_sampling_route"] == "provider_pathwise"
        assert info["backend_correction_route"] == "predict"
        assert info["training_route"] == method

        save_path = save_dir / f"pathwise_exactgp_{method}"
        gp.save(str(save_path))
        loaded = SingleOutputGP.load(str(save_path))
        loaded_samples = loaded.sample_posterior(
            X_test, n_samples=4, method="pathwise", rng=np.random.default_rng(7)
        )
        np.testing.assert_allclose(loaded_samples, samples, atol=1e-6)
        loaded_info = dict(loaded.backend_sample_info)
        assert loaded_info["actual_sampling_route"] == "provider_pathwise"
        assert loaded_info["training_route"] == method
        result = loaded_info
    elif case == "exactgp_pathwise_invalid_method":
        X, y = generate_data(n=200, d=2)
        X_test = np.random.randn(5, 2).astype(np.float32)

        gp = SingleOutputGP(kernel=Kernel.rbf(), verbose=False)
        gp.fit(X, y, max_iterations=5)
        try:
            gp.sample_posterior(X_test, method="bogus")
        except ValueError as exc:
            assert "method" in str(exc)
            result = {"raised": True}
        else:
            raise AssertionError("invalid sampling method did not raise ValueError")
    elif case == "multioutput_pathwise_shape_alias":
        X, Y = generate_mo_data(n=2000, d=2, T=2, seed=21)
        X_test = np.random.randn(8, 2).astype(np.float32)

        gp = MultiOutputGP(kernel=Kernel.rbf())
        gp.fit(X, Y, max_iterations=8, verbose=False, method="materialized")
        samples = gp.sample_posterior(
            X_test,
            n_samples=4,
            method="pathwise",
            n_rff_features=1024,
            rng=np.random.default_rng(5),
        )
        alias_samples = gp.sample_posterior(
            X_test,
            n_samples=4,
            method="pathwise",
            n_rff_features=1024,
            rng=np.random.default_rng(5),
        )
        assert samples.shape == (4, 8, 2)
        assert np.all(np.isfinite(samples))
        np.testing.assert_array_equal(samples, alias_samples)
        result = dict(gp.backend_sample_info)
    elif case == "multioutput_pathwise_mean_matches_predictive_mean":
        rng = np.random.default_rng(9)
        X = rng.standard_normal((2000, 2)).astype(np.float32)
        shared = np.sin(X[:, 0]).astype(np.float32)
        Y = np.column_stack(
            [
                shared + 0.05 * rng.standard_normal(2000),
                0.7 * shared + 0.3 * np.cos(X[:, 1]) + 0.05 * rng.standard_normal(2000),
            ]
        ).astype(np.float32)
        X_test = rng.standard_normal((5, 2)).astype(np.float32)

        gp = MultiOutputGP(kernel=Kernel.rbf())
        gp.fit(X, Y, max_iterations=10, verbose=False, method="materialized")
        pred = gp.predict(X_test)
        samples = gp.sample_posterior(
            X_test,
            n_samples=96,
            method="pathwise",
            n_rff_features=1536,
            rng=np.random.default_rng(17),
        )
        abs_diff = np.abs(samples.mean(axis=0) - pred.mean)
        assert float(abs_diff.mean()) < 0.2
        assert float(abs_diff.max()) < 0.45
        result = {"mean_abs_diff": float(abs_diff.mean()), "max_abs_diff": float(abs_diff.max())}
    elif case == "multioutput_pathwise_cross_task_spatial":
        rng = np.random.default_rng(33)
        X = rng.standard_normal((2000, 1)).astype(np.float32)
        latent = np.sin(X[:, 0]).astype(np.float32)
        Y = np.column_stack(
            [
                latent + 0.01 * rng.standard_normal(2000),
                1.3 * latent + 0.01 * rng.standard_normal(2000),
            ]
        ).astype(np.float32)
        X_test = np.array([[4.0], [4.02], [8.0]], dtype=np.float32)

        gp = MultiOutputGP(kernel=Kernel.rbf())
        gp.fit(X, Y, max_iterations=12, verbose=False, method="matrix_free")
        samples = gp.sample_posterior(
            X_test,
            n_samples=192,
            method="pathwise",
            n_rff_features=1024,
            rng=np.random.default_rng(99),
        )
        learned_task_cov = gp.training_result.B.astype(np.float64)
        learned_task_corr = float(
            learned_task_cov[0, 1]
            / np.sqrt(max(learned_task_cov[0, 0] * learned_task_cov[1, 1], 1e-12))
        )
        same_point_cross_task = np.corrcoef(samples[:, 0, 0], samples[:, 0, 1])[0, 1]
        close_point_corr = np.corrcoef(samples[:, 0, 0], samples[:, 1, 0])[0, 1]
        far_point_corr = np.corrcoef(samples[:, 0, 0], samples[:, 2, 0])[0, 1]
        assert close_point_corr > far_point_corr
        if abs(learned_task_corr) >= 0.1:
            assert abs(same_point_cross_task) > 0.05
            assert np.sign(same_point_cross_task) == np.sign(learned_task_corr)
        else:
            assert abs(same_point_cross_task - learned_task_corr) < 0.08
        result = {
            "learned_task_corr": learned_task_corr,
            "same_point_cross_task": float(same_point_cross_task),
            "close_point_corr": float(close_point_corr),
            "far_point_corr": float(far_point_corr),
        }
    elif case == "multioutput_pathwise_save_load":
        X, Y = generate_mo_data(n=2000, d=2, T=2, seed=41)
        X_test = np.random.randn(6, 2).astype(np.float32)

        gp = MultiOutputGP(kernel=Kernel.rbf())
        gp.fit(X, Y, max_iterations=8, verbose=False, method=method)
        samples = gp.sample_posterior(
            X_test,
            n_samples=3,
            method="pathwise",
            n_rff_features=1024,
            rng=np.random.default_rng(123),
        )
        info = dict(gp.backend_sample_info)
        assert samples.shape == (3, 6, 2)
        assert info["actual_sampling_route"] == "provider_pathwise"
        assert info["training_route"] == method

        save_path = save_dir / f"pathwise_multioutput_{method}"
        gp.save(str(save_path))
        loaded = MultiOutputGP.load(str(save_path))
        loaded_samples = loaded.sample_posterior(
            X_test,
            n_samples=3,
            method="pathwise",
            n_rff_features=1024,
            rng=np.random.default_rng(123),
        )
        np.testing.assert_allclose(samples, loaded_samples, atol=1e-6)
        loaded_info = dict(loaded.backend_sample_info)
        assert loaded_info["actual_sampling_route"] == "provider_pathwise"
        assert loaded_info["training_route"] == method
        result = loaded_info
    elif case == "multioutput_pathwise_rejects_poly2":
        X, Y = generate_mo_data(n=2000, d=2, T=2, seed=51)
        X_test = np.random.randn(4, 2).astype(np.float32)

        kernel_node = Kernel.polynomial(degree=2.0)
        gp = MultiOutputGP(kernel=kernel_node)
        gp.fit(X, Y, max_iterations=6, verbose=False, method="matrix_free")
        try:
            gp.sample_posterior(
                X_test,
                n_samples=2,
                method="pathwise",
                rng=np.random.default_rng(2),
            )
        except NotImplementedError as exc:
            assert "Polynomial Pathwise" in str(exc)
            result = {"raised": True}
        else:
            raise AssertionError("degree-2 polynomial pathwise did not raise")
    elif case == "multioutput_pathwise_mixed":
        X, Y = generate_mixed_mo_data(n=2000, d_cont=2, T=2, levels=3, seed=57)
        gp = MultiOutputGP(
            kernel=Kernel.rbf(active_dims=[0, 1])
            * Kernel.ehh(levels=3, active_dims=[2]),
        )
        gp.fit(X, Y, max_iterations=4, verbose=False, method="matrix_free")
        samples = gp.sample_posterior(
            X[:4],
            n_samples=2,
            method="pathwise",
            rng=np.random.default_rng(4),
        )
        assert samples.shape == (2, 4, 2)
        assert np.all(np.isfinite(samples))
        result = {"shape": samples.shape, "finite": bool(np.all(np.isfinite(samples)))}
    elif case == "lmc_save_load":
        X, Y = generate_mo_data(n=2000, d=2, T=2, seed=91)
        X_test = np.random.randn(6, 2).astype(np.float32)

        gp = MultiOutputLMCGP(kernels=[Kernel.rbf(), Kernel.matern52()])
        gp.fit(X, Y, max_iterations=8, verbose=False, method=method)

        samples = gp.sample_posterior(
            X_test,
            n_samples=3,
            method="pathwise",
            n_rff_features=1024,
            rng=np.random.default_rng(123),
        )
        info = dict(gp.backend_sample_info)
        assert samples.shape == (3, 6, 2)
        assert info["actual_sampling_route"] == "provider_pathwise"
        assert info["training_route"] == method

        save_path = save_dir / f"pathwise_lmc_{method}"
        gp.save(str(save_path))
        loaded = MultiOutputLMCGP.load(str(save_path))
        loaded_samples = loaded.sample_posterior(
            X_test,
            n_samples=3,
            method="pathwise",
            n_rff_features=1024,
            rng=np.random.default_rng(123),
        )
        np.testing.assert_allclose(samples, loaded_samples, atol=1e-6)
        loaded_info = dict(loaded.backend_sample_info)
        assert loaded_info["actual_sampling_route"] == "provider_pathwise"
        assert loaded_info["training_route"] == method
        result = loaded_info
    elif case == "lmc_shape_alias":
        X, Y = generate_mo_data(n=2000, d=2, T=2, seed=61)
        X_test = np.random.randn(8, 2).astype(np.float32)

        gp = MultiOutputLMCGP(kernels=[Kernel.rbf(), Kernel.matern52()])
        gp.fit(X, Y, max_iterations=8, verbose=False, method="matrix_free")

        samples = gp.sample_posterior(
            X_test,
            n_samples=4,
            method="pathwise",
            n_rff_features=1024,
            rng=np.random.default_rng(7),
        )
        alias_samples = gp.sample_posterior(
            X_test,
            n_samples=4,
            method="pathwise",
            n_rff_features=1024,
            rng=np.random.default_rng(7),
        )

        assert samples.shape == (4, 8, 2)
        assert np.all(np.isfinite(samples))
        np.testing.assert_array_equal(samples, alias_samples)
        info = dict(gp.backend_sample_info)
        assert info["actual_sampling_route"] == "provider_pathwise"
        assert info["actual_sampling_method"] == "pathwise"
        result = info
    elif case == "lmc_mean_matches_predictive_mean":
        rng = np.random.default_rng(71)
        X = rng.standard_normal((2000, 2)).astype(np.float32)
        latent = np.sin(X[:, 0]).astype(np.float32)
        Y = np.column_stack(
            [
                latent + 0.05 * rng.standard_normal(2000),
                1.1 * latent
                + 0.15 * np.cos(X[:, 1])
                + 0.05 * rng.standard_normal(2000),
            ]
        ).astype(np.float32)
        X_test = rng.standard_normal((5, 2)).astype(np.float32)

        gp = MultiOutputLMCGP(kernels=[Kernel.rbf(), Kernel.matern52()])
        gp.fit(X, Y, max_iterations=10, verbose=False, method="materialized")

        pred = gp.predict(X_test)
        samples = gp.sample_posterior(
            X_test,
            n_samples=96,
            method="pathwise",
            n_rff_features=1536,
            rng=np.random.default_rng(17),
        )
        abs_diff = np.abs(samples.mean(axis=0) - pred.mean)
        assert float(abs_diff.mean()) < 1.0
        assert float(abs_diff.max()) < 3.0
        result = {
            "mean_abs_diff": float(abs_diff.mean()),
            "max_abs_diff": float(abs_diff.max()),
            "actual_sampling_route": gp.backend_sample_info["actual_sampling_route"],
        }
    elif case == "lmc_cross_task_spatial_correlation":
        rng = np.random.default_rng(81)
        X = rng.standard_normal((2000, 1)).astype(np.float32)
        latent = np.sin(X[:, 0]).astype(np.float32)
        Y = np.column_stack(
            [
                latent + 0.03 * rng.standard_normal(2000),
                1.2 * latent + 0.03 * rng.standard_normal(2000),
            ]
        ).astype(np.float32)
        X_test = np.array([[4.0], [4.02], [8.0]], dtype=np.float32)

        gp = MultiOutputLMCGP(
            kernels=[Kernel.rbf()], num_probes=4, max_cg_iterations=50
        )
        gp.fit(
            X,
            Y,
            max_iterations=20,
            learning_rate=0.03,
            verbose=False,
            method="matrix_free",
            early_stop_tol=0.0,
        )

        samples = gp.sample_posterior(
            X_test,
            n_samples=192,
            method="pathwise",
            n_rff_features=1024,
            rng=np.random.default_rng(99),
        )

        learned_task_cov = gp.training_result.A_matrices.sum(axis=0)
        learned_cross_task = float(learned_task_cov[0, 1])
        same_point_cross_task = np.corrcoef(samples[:, 0, 0], samples[:, 0, 1])[0, 1]
        close_point_corr = np.corrcoef(samples[:, 0, 0], samples[:, 1, 0])[0, 1]
        far_point_corr = np.corrcoef(samples[:, 0, 0], samples[:, 2, 0])[0, 1]
        assert abs(learned_cross_task) > 1e-3
        assert abs(same_point_cross_task) > 0.05
        assert np.sign(same_point_cross_task) == np.sign(learned_cross_task)
        assert close_point_corr > far_point_corr
        result = {
            "learned_cross_task": learned_cross_task,
            "same_point_cross_task": float(same_point_cross_task),
            "close_point_corr": float(close_point_corr),
            "far_point_corr": float(far_point_corr),
            "actual_sampling_route": gp.backend_sample_info["actual_sampling_route"],
        }
    elif case == "lmc_polynomial_degree_two":
        rng = np.random.default_rng(91)
        X = rng.standard_normal((2000, 2)).astype(np.float32)
        base = (X[:, 0] ** 2 + 0.5 * X[:, 0] * X[:, 1]).astype(np.float32)
        Y = np.column_stack(
            [
                base + 0.05 * rng.standard_normal(2000),
                0.7 * base + 0.05 * rng.standard_normal(2000),
            ]
        ).astype(np.float32)
        X_test = rng.standard_normal((5, 2)).astype(np.float32)

        gp = MultiOutputLMCGP(
            kernels=[Kernel.polynomial(degree=2.0, offset=2.0)],
            num_probes=3,
            max_cg_iterations=30,
            use_preconditioner=False,
        )
        gp.fit(
            X,
            Y,
            max_iterations=5,
            learning_rate=0.02,
            verbose=False,
            method="matrix_free",
        )

        pred = gp.predict(X_test, variance_method="mean_only")
        samples = gp.sample_posterior(
            X_test,
            n_samples=96,
            method="pathwise",
            n_rff_features=512,
            rng=np.random.default_rng(13),
        )
        repeat = gp.sample_posterior(
            X_test,
            n_samples=96,
            method="pathwise",
            n_rff_features=512,
            rng=np.random.default_rng(13),
        )

        assert samples.shape == (96, 5, 2)
        assert np.all(np.isfinite(samples))
        np.testing.assert_array_equal(samples, repeat)
        info = dict(gp.backend_sample_info)
        assert info["actual_sampling_route"] == "provider_pathwise"
        assert info["backend_correction_route"] == "sample_lmc_pathwise"
        assert info["prior_sampler_family"] == "shared_feature_map"
        mean_abs_diff = float(np.mean(np.abs(samples.mean(axis=0) - pred.mean)))
        assert mean_abs_diff < 1.5
        result = {**info, "mean_abs_diff": mean_abs_diff}
    elif case == "lmc_fixed_observation_noise":
        rng = np.random.default_rng(115)
        X = rng.standard_normal((2000, 2)).astype(np.float32)
        base0 = np.sin(X[:, 0]) + 0.1 * X[:, 1]
        base1 = 0.8 * np.cos(X[:, 1]) - 0.2 * X[:, 0]
        fixed_noise = (0.01 + 0.02 * rng.random((X.shape[0], 2))).astype(np.float32)
        Y = np.column_stack(
            [
                base0 + rng.normal(0.0, np.sqrt(fixed_noise[:, 0])),
                base1 + rng.normal(0.0, np.sqrt(fixed_noise[:, 1])),
            ]
        ).astype(np.float32)
        X_test = rng.standard_normal((5, 2)).astype(np.float32)

        gp = MultiOutputLMCGP(
            kernels=[Kernel.rbf(), Kernel.matern52()],
            num_probes=3,
            max_cg_iterations=30,
            preconditioner_rank=6,
        )
        gp.fit(
            X,
            Y,
            fixed_observation_noise=fixed_noise,
            max_iterations=5,
            learning_rate=0.02,
            verbose=False,
            method="matrix_free",
        )

        pred = gp.predict(X_test, variance_method="mean_only")
        samples = gp.sample_posterior(
            X_test,
            n_samples=32,
            method="pathwise",
            n_rff_features=512,
            rng=np.random.default_rng(19),
        )

        assert gp.training_result.fixed_observation_noise is not None
        assert samples.shape == (32, 5, 2)
        assert np.all(np.isfinite(samples))
        info = dict(gp.backend_sample_info)
        assert info["actual_sampling_route"] == "provider_pathwise"
        assert info["backend_correction_route"] == "sample_lmc_pathwise"
        mean_abs_diff = float(np.mean(np.abs(samples.mean(axis=0) - pred.mean)))
        assert mean_abs_diff < 2.0
        result = {**info, "mean_abs_diff": mean_abs_diff}
    elif case == "lmc_polynomial_finite":
        X, Y = generate_mo_data(n=2000, d=2, T=2, seed=91)
        X_test = X[:6].copy()

        gp = MultiOutputLMCGP(kernels=[Kernel.polynomial(degree=3.0)])
        gp.fit(
            X,
            Y,
            max_iterations=5,
            learning_rate=0.01,
            verbose=False,
            method="matrix_free",
        )

        samples = gp.sample_posterior(
            X_test,
            n_samples=3,
            method="pathwise",
            rng=np.random.default_rng(3),
        )
        assert samples.shape == (3, 6, 2)
        assert np.all(np.isfinite(samples))
        info = dict(gp.backend_sample_info)
        assert info["actual_sampling_route"] == "provider_pathwise"
        assert info["backend_correction_route"] == "sample_lmc_pathwise"
        result = info
    elif case == "mixed_save_load":
        X, Y = generate_mixed_mo_data(n=2000, d_cont=2, T=2, levels=3, seed=131)
        kernels = [
            Kernel.rbf(active_dims=[0, 1]) * Kernel.ehh(levels=3, active_dims=[2]),
            Kernel.matern52(active_dims=[0, 1]),
        ]
        gp = MultiOutputLMCGP(
            kernels=kernels,
            num_probes=3,
            max_cg_iterations=30,
            preconditioner_rank=4,
        )
        gp.fit(X, Y, max_iterations=4, learning_rate=0.03, verbose=False, method=method)

        X_test = X[:6].copy()
        samples = gp.sample_posterior(
            X_test,
            n_samples=4,
            method="pathwise",
            n_rff_features=256,
            rng=np.random.default_rng(123),
        )
        info = dict(gp.backend_sample_info)
        assert samples.shape == (4, 6, 2)
        assert info["backend_correction_route"] == "sample_lmc_mixed_pathwise"
        assert info["training_route"] == method

        save_path = save_dir / f"mixed_pathwise_lmc_{method}"
        gp.save(str(save_path))
        loaded = MultiOutputLMCGP.load(str(save_path))
        loaded_samples = loaded.sample_posterior(
            X_test,
            n_samples=4,
            method="pathwise",
            n_rff_features=256,
            rng=np.random.default_rng(123),
        )
        np.testing.assert_allclose(
            loaded_samples.mean(axis=0), samples.mean(axis=0), atol=0.2, rtol=0.3
        )
        np.testing.assert_allclose(
            loaded_samples.std(axis=0), samples.std(axis=0), atol=0.2, rtol=0.3
        )
        loaded_info = dict(loaded.backend_sample_info)
        assert loaded_info["backend_correction_route"] == "sample_lmc_mixed_pathwise"
        assert loaded_info["training_route"] == method
        result = loaded_info
    elif case == "mixed_shape_alias_category_sensitivity":
        X, Y = generate_mixed_mo_data(n=2000, d_cont=2, T=2, levels=3, seed=121)
        kernels = [
            Kernel.rbf(active_dims=[0, 1]) * Kernel.ehh(levels=3, active_dims=[2]),
            Kernel.matern52(active_dims=[0, 1]),
        ]
        gp = MultiOutputLMCGP(
            kernels=kernels,
            num_probes=3,
            max_cg_iterations=30,
            preconditioner_rank=4,
        )
        gp.fit(X, Y, max_iterations=4, learning_rate=0.03, verbose=False, method="matrix_free")

        X_test = np.array(
            [
                [0.15, -0.35, 0.0],
                [0.15, -0.35, 1.0],
                [0.15, -0.35, 2.0],
            ],
            dtype=np.float32,
        )
        samples = gp.sample_posterior(
            X_test,
            n_samples=12,
            method="pathwise",
            n_rff_features=256,
            rng=np.random.default_rng(123),
        )
        alias_samples = gp.sample_posterior(
            X_test,
            n_samples=12,
            method="pathwise",
            n_rff_features=256,
            rng=np.random.default_rng(123),
        )

        assert samples.shape == (12, 3, 2)
        assert np.all(np.isfinite(samples))
        np.testing.assert_array_equal(samples, alias_samples)
        task0_ptp = float(np.ptp(samples.mean(axis=0)[:, 0]))
        task1_ptp = float(np.ptp(samples.mean(axis=0)[:, 1]))
        assert task0_ptp > 0.05
        assert task1_ptp > 0.05
        info = dict(gp.backend_sample_info)
        assert info["actual_sampling_route"] == "provider_pathwise"
        assert info["backend_correction_route"] == "sample_lmc_mixed_pathwise"
        assert info["prior_sampler_family"] == "shared_feature_map"
        result = {**info, "task0_ptp": task0_ptp, "task1_ptp": task1_ptp}
    elif case == "mixed_additive_supported":
        X, Y = generate_mixed_mo_data(n=2000, d_cont=2, T=2, levels=3, seed=141)
        kernels = [
            Kernel.rbf(active_dims=[0, 1]) + Kernel.ehh(levels=3, active_dims=[2]),
            Kernel.matern52(active_dims=[0, 1]),
        ]
        gp = MultiOutputLMCGP(
            kernels=kernels,
            num_probes=3,
            max_cg_iterations=30,
            preconditioner_rank=4,
        )
        gp.fit(X, Y, max_iterations=2, learning_rate=0.03, verbose=False, method="matrix_free")

        samples = gp.sample_posterior(
            X[:4],
            n_samples=2,
            method="pathwise",
            n_rff_features=256,
            rng=np.random.default_rng(7),
        )
        info = dict(gp.backend_sample_info)
        assert samples.shape == (2, 4, 2)
        assert np.all(np.isfinite(samples))
        assert info["backend_correction_route"] == "sample_lmc_mixed_pathwise"
        assert info["prior_sampler_family"] == "shared_feature_map"
        result = {
            "supported": True,
            "backend_correction_route": info["backend_correction_route"],
            "prior_sampler_family": info["prior_sampler_family"],
        }
    else:
        raise ValueError(f"unknown case: {case}")

    _cleanup_gpu_state()
    return {"payload": result}


def main() -> int:
    return run_child_main(_handle)


if __name__ == "__main__":
    raise SystemExit(main())
