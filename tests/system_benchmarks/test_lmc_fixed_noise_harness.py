"""System workflow tests for fixed/grouped MultiOutputLMCGP noise."""

from __future__ import annotations

import numpy as np
import pytest

from mojogp import MultiOutputLMCGP
from .conftest import assert_gpu_available, requires_cuda


def _lmc_known_noise_data(n: int = 1000, seed: int = 801):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-3.0, 3.0, size=(n, 2)).astype(np.float32)
    latent_a = np.sin(X[:, 0]) + 0.2 * X[:, 1]
    latent_b = np.cos(0.8 * X[:, 0]) - 0.1 * X[:, 1]
    latent = np.stack(
        [latent_a + 0.35 * latent_b, 0.55 * latent_a - 0.25 * latent_b],
        axis=1,
    ).astype(np.float32)
    noise = np.empty_like(latent)
    noise[:, 0] = 0.014 + 0.032 * (X[:, 0] > 0.0)
    noise[:, 1] = 0.028 + 0.04 * (X[:, 1] > 0.0)
    Y = latent + rng.normal(scale=np.sqrt(noise)).astype(np.float32)
    return X, Y.astype(np.float32), latent, noise.astype(np.float32)


@pytest.mark.system
@pytest.mark.multi_output
@pytest.mark.accuracy
@requires_cuda
@pytest.mark.parametrize("method", ["materialized", "matrix_free"])
def test_lmc_rejects_fixed_per_sample_task_noise(method: str):
    assert_gpu_available()
    X, Y, _, noise = _lmc_known_noise_data()

    gp = MultiOutputLMCGP(
        kernels=["rbf"],
        num_probes=4,
        max_cg_iterations=50,
        preconditioner_rank=10,
    )
    with pytest.raises(NotImplementedError, match="per-sample-task and grouped"):
        gp.fit(
            X,
            Y,
            observation_noise=noise,
            method=method,
            max_iterations=3,
            learning_rate=0.02,
            verbose=False,
        )


@pytest.mark.system
@pytest.mark.multi_output
@pytest.mark.accuracy
@requires_cuda
def test_lmc_rejects_grouped_noise():
    assert_gpu_available()
    X, Y, _, _ = _lmc_known_noise_data(seed=819)
    groups = (X[:, 0] > 0.0).astype(np.int32)
    group_noise = np.array([[0.014, 0.028], [0.046, 0.068]], dtype=np.float32)

    gp = MultiOutputLMCGP(
        kernels=["rbf"],
        num_probes=4,
        max_cg_iterations=50,
        preconditioner_rank=10,
    )
    with pytest.raises(NotImplementedError, match="per-sample-task and grouped"):
        gp.fit(
            X,
            Y,
            noise_model="grouped",
            noise_group_train=groups,
            group_noise=group_noise,
            method="matrix_free",
            max_iterations=3,
            learning_rate=0.02,
            verbose=False,
        )
