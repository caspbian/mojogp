"""
Shared pytest fixtures for MojoGP unit tests.
"""

import gc
from pathlib import Path

import pytest
import numpy as np
import torch
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


_SYSTEM_GPYTORCH_REFERENCE_FILE_PRIORITY = {
    "tests/system/test_ard_gpytorch_surface.py": 0,
    "tests/system/test_multi_output_gpytorch_surface.py": 1,
    "tests/system/test_prediction_accuracy_gpytorch.py": 2,
    "tests/system/test_composite_gpytorch_surface.py": 3,
    "tests/system/test_multi_output_training_gpytorch.py": 4,
    "tests/system/test_single_output_gpytorch_surface.py": 5,
}

_INTEGRATION_GPU_PRESSURE_FILE_PRIORITY = {
    "tests/integration/test_subprocess_harness_gpu_memory.py": 100,
    "tests/integration/test_gpu_memory_measurement.py": 101,
    "tests/integration/test_mojo_native_gpu_injection.py": 102,
    "tests/integration/test_notebook_workflows.py": 103,
    "tests/integration/test_validation_reporting.py": 104,
    "tests/integration/test_precond_pivot_methods.py": 105,
    "tests/integration/test_posterior_sampling_and_heterogeneous_lmc.py": 106,
}

_DEFAULT_COLLECTION_PRIORITY = 1000


@pytest.fixture(autouse=True)
def _cleanup_gpu_memory():
    """Auto-cleanup GPU memory between tests to prevent cumulative OOM.

    MojoGP wrappers own native fn-ptr providers and release them through their
    normal lifecycle. This fixture only forces Python garbage collection and
    clears PyTorch's CUDA cache after each test. Orphaned provider leases and
    bundles are safe to reclaim here because no live wrapper still owns them;
    broad live-owner revocation is intentionally avoided because it can force
    repeated native reinitialization and exhaust small GPUs sooner.
    """
    yield
    gc.collect()
    try:
        from mojogp._provider_lifecycle import revoke_orphan_provider_leases
        from mojogp._provider_runtime import reclaim_provider_bundles

        revoke_orphan_provider_leases()
        reclaim_provider_bundles(include_live_owners=False)
    except Exception:
        pass
    if torch.cuda.is_available():
        # After a CUDA OOM, one cleanup call can fail while later ones would
        # still succeed. Keep cleanup best-effort so one poisoned call does not
        # prevent the rest of the teardown from running.
        for cuda_cleanup in (
            torch.cuda.synchronize,
            torch.cuda.empty_cache,
            torch.cuda.ipc_collect,
        ):
            try:
                cuda_cleanup()
            except Exception:
                pass


@pytest.fixture
def random_seed():
    """Fixed seed for reproducibility."""
    seed = 42
    np.random.seed(seed)
    torch.manual_seed(seed)
    return seed


@pytest.fixture
def gpu_available():
    """Check if GPU is available."""
    return torch.cuda.is_available()


@pytest.fixture
def gpytorch_available():
    """Check if GPyTorch is available."""
    try:
        import gpytorch

        return True
    except ImportError:
        return False


@pytest.fixture
def linear_operator_available():
    """Check if linear_operator is available."""
    try:
        import linear_operator

        return True
    except ImportError:
        return False


@pytest.fixture
def small_dataset(random_seed):
    """Generate a small dataset for testing."""
    n = 100
    d = 5
    X = np.random.randn(n, d).astype(np.float32)
    y = np.random.randn(n).astype(np.float32)
    return X, y


@pytest.fixture
def medium_dataset(random_seed):
    """Generate a medium dataset for testing."""
    n = 500
    d = 5
    X = np.random.randn(n, d).astype(np.float32)
    y = np.random.randn(n).astype(np.float32)
    return X, y


@pytest.fixture
def rbf_kernel_matrix(small_dataset):
    """Generate RBF kernel matrix for testing."""
    from scipy.spatial.distance import cdist

    X, _ = small_dataset
    lengthscale = 1.0
    outputscale = 1.0
    noise = 0.01

    dist_sq = cdist(X, X, metric="sqeuclidean")
    K = outputscale * np.exp(-dist_sq / (2 * lengthscale**2))
    K_noisy = K + noise * np.eye(len(X))

    return K, K_noisy, lengthscale, outputscale, noise


def pytest_configure(config):
    """Configure custom markers."""
    config.addinivalue_line("markers", "gpu: marks tests as requiring GPU")
    config.addinivalue_line("markers", "slow: marks tests as slow (>5s)")
    config.addinivalue_line("markers", "gpytorch: marks tests requiring GPyTorch")
    config.addinivalue_line(
        "markers",
        "reference: marks correctness tests that compare against an oracle or trusted external reference",
    )


def pytest_addoption(parser):
    """Add shared test command-line options."""
    try:
        parser.addoption(
            "--n-override",
            type=int,
            default=None,
            help=(
                "Override n (dataset size) for test configs that accept an "
                "n_override fixture."
            ),
        )
    except ValueError:
        # Some benchmark conftests also register this option when run directly.
        pass


@pytest.fixture(scope="session")
def n_override(request):
    """Optional dataset-size override for system and benchmark tests."""
    return request.config.getoption("--n-override", default=None)


def pytest_collection_modifyitems(config, items):
    """Run GPU-hungry subprocess/reference files before parent MAX/JIT tests.

    Some large integration files are reliable in isolation but can OOM late in a
    long run if they execute after many other GPU-heavy tests. Running them
    early keeps the suite exercising the same coverage while reducing
    order-dependent memory starvation.

    Tests that intentionally launch GPU subprocesses must run before parent-
    process MAX/JIT tests in the same file. On small GPUs, the parent MAX
    runtime can retain a large device pool after first use, leaving too little
    memory for a second runtime in the child process.
    """

    del config
    priority_files = {
        **_SYSTEM_GPYTORCH_REFERENCE_FILE_PRIORITY,
        **_INTEGRATION_GPU_PRESSURE_FILE_PRIORITY,
    }

    subprocess_first_classes = {
        str(Path("tests/integration/test_posterior_sampling_and_heterogeneous_lmc.py")): {
            "TestExactGPPosteriorSampling",
            "TestMultiOutputLMCPosteriorSampling",
            "TestExactGPPathwise",
            "TestMultiOutputGPPathwise",
            "TestMultiOutputLMCPathwise",
            "TestMultiOutputLMCMixedPathwise",
        },
    }

    def _gpu_pressure_priority(item):
        file_path = str(Path(item.location[0]))
        class_name = item.cls.__name__ if item.cls is not None else ""
        if class_name in subprocess_first_classes.get(file_path, set()):
            return 0
        return 1

    items.sort(
        key=lambda item: (
            priority_files.get(str(Path(item.location[0])), _DEFAULT_COLLECTION_PRIORITY),
            _gpu_pressure_priority(item),
            str(Path(item.location[0])),
            item.location[1],
            item.name,
        )
    )
