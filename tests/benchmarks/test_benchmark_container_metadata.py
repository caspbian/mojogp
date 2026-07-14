from __future__ import annotations

import subprocess

from tests.benchmarks import preflight


def _clear_container_gpu_env(monkeypatch):
    for name in (
        "MOJOGP_GPU_NAME",
        "MOJOGP_GPU_TOTAL_VRAM_MB",
        "MOJOGP_GPU_DRIVER_VERSION",
        "MOJOGP_CUDA_VERSION",
        "MOJOGP_GPU_TARGET",
        "GPU_TARGET",
    ):
        monkeypatch.delenv(name, raising=False)


def test_container_metadata_uses_gpu_target_fallback(monkeypatch):
    _clear_container_gpu_env(monkeypatch)
    monkeypatch.setenv("GPU_TARGET", "sm_89")
    monkeypatch.setattr(preflight, "_query_torch_gpu_metadata", lambda: {})
    monkeypatch.setattr(preflight, "_query_nvidia_smi_gpu_metadata", lambda: {})

    metadata = preflight.get_container_metadata()

    assert metadata.gpu_target == "sm_89"


def test_container_metadata_uses_torch_gpu_metadata(monkeypatch):
    _clear_container_gpu_env(monkeypatch)
    monkeypatch.setattr(
        preflight,
        "_query_torch_gpu_metadata",
        lambda: {
            "gpu_name": "NVIDIA GeForce RTX 4050",
            "gpu_total_vram_mb": 6141.0,
            "cuda_version": "13.0",
            "gpu_target": "sm_89",
        },
    )
    monkeypatch.setattr(preflight, "_query_nvidia_smi_gpu_metadata", lambda: {})

    metadata = preflight.get_container_metadata()

    assert metadata.gpu_name == "NVIDIA GeForce RTX 4050"
    assert metadata.gpu_total_vram_mb == 6141.0
    assert metadata.cuda_version == "13.0"
    assert metadata.gpu_target == "sm_89"


def test_container_metadata_uses_nvidia_smi_when_torch_is_unavailable(monkeypatch):
    _clear_container_gpu_env(monkeypatch)
    monkeypatch.setattr(preflight, "_query_torch_gpu_metadata", lambda: {})
    monkeypatch.setattr(preflight.shutil, "which", lambda name: "/usr/bin/nvidia-smi")

    def fake_run(args, **kwargs):
        if "--query-gpu=name,memory.total,driver_version" in args:
            return subprocess.CompletedProcess(
                args,
                0,
                stdout="NVIDIA GeForce RTX 4050, 6141, 580.126.09\n",
                stderr="",
            )
        return subprocess.CompletedProcess(
            args,
            0,
            stdout="| NVIDIA-SMI 580.126.09    Driver Version: 580.126.09    CUDA Version: 13.0 |\n",
            stderr="",
        )

    monkeypatch.setattr(preflight.subprocess, "run", fake_run)

    metadata = preflight.get_container_metadata()

    assert metadata.gpu_name == "NVIDIA GeForce RTX 4050"
    assert metadata.gpu_total_vram_mb == 6141.0
    assert metadata.gpu_driver_version == "580.126.09"
    assert metadata.cuda_version == "13.0"


def test_explicit_container_gpu_env_overrides_detected_metadata(monkeypatch):
    _clear_container_gpu_env(monkeypatch)
    monkeypatch.setenv("MOJOGP_GPU_NAME", "Configured GPU")
    monkeypatch.setenv("MOJOGP_GPU_TOTAL_VRAM_MB", "12345")
    monkeypatch.setenv("MOJOGP_GPU_DRIVER_VERSION", "configured-driver")
    monkeypatch.setenv("MOJOGP_CUDA_VERSION", "configured-cuda")
    monkeypatch.setenv("MOJOGP_GPU_TARGET", "sm_80")
    monkeypatch.setenv("GPU_TARGET", "sm_89")
    monkeypatch.setattr(
        preflight,
        "_query_torch_gpu_metadata",
        lambda: {
            "gpu_name": "Detected GPU",
            "gpu_total_vram_mb": 6141.0,
            "cuda_version": "13.0",
            "gpu_target": "sm_89",
        },
    )
    monkeypatch.setattr(
        preflight,
        "_query_nvidia_smi_gpu_metadata",
        lambda: {
            "gpu_name": "nvidia-smi GPU",
            "gpu_total_vram_mb": 6141.0,
            "gpu_driver_version": "580.126.09",
            "cuda_version": "13.0",
        },
    )

    metadata = preflight.get_container_metadata()

    assert metadata.gpu_name == "Configured GPU"
    assert metadata.gpu_total_vram_mb == 12345.0
    assert metadata.gpu_driver_version == "configured-driver"
    assert metadata.cuda_version == "configured-cuda"
    assert metadata.gpu_target == "sm_80"
