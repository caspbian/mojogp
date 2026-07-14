"""Benchmark preflight checks and session metadata."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from importlib import import_module, metadata as importlib_metadata
from dataclasses import dataclass
from datetime import datetime, UTC
from pathlib import Path

from .paths import PROJECT_ROOT


class BenchmarkPreflightError(RuntimeError):
    pass


DIRTY_WORKTREE_COMMIT_HASH = "dirty-worktree"
DIRTY_WORKTREE_COMMIT_HASH_SHORT = "dirtywrk"


@dataclass(frozen=True)
class GitMetadata:
    branch_name: str
    commit_hash: str
    commit_hash_short: str
    git_clean: bool
    worktree_path: str


@dataclass(frozen=True)
class ProfilingMetadata:
    profiling_config_false: bool
    profiling_probe_passed: bool
    jit_cache_dir: str


@dataclass(frozen=True)
class ContainerMetadata:
    runtime: str | None = None
    image_tag: str | None = None
    image_digest: str | None = None
    image_id: str | None = None
    gpu_name: str | None = None
    gpu_total_vram_mb: float | None = None
    gpu_driver_version: str | None = None
    cuda_version: str | None = None
    gpu_target: str | None = None

    @property
    def active(self) -> bool:
        return any(
            value
            for value in (
                self.runtime,
                self.image_tag,
                self.image_digest,
                self.image_id,
            )
        )


@dataclass(frozen=True)
class ToolchainPackageMetadata:
    mojogp_version: str | None = None
    mojo_package_version: str | None = None
    mojo_cli_version: str | None = None
    max_package_version: str | None = None
    accelerator_package_name: str | None = None
    accelerator_package_version: str | None = None


def _env_git_metadata() -> GitMetadata | None:
    branch_name = os.environ.get("MOJOGP_SOURCE_BRANCH_NAME")
    commit_hash = os.environ.get("MOJOGP_SOURCE_COMMIT_HASH")
    commit_hash_short = os.environ.get("MOJOGP_SOURCE_COMMIT_HASH_SHORT")
    git_clean_raw = os.environ.get("MOJOGP_SOURCE_GIT_CLEAN")
    worktree_path = os.environ.get("MOJOGP_SOURCE_WORKTREE_PATH") or str(PROJECT_ROOT)
    if not all((branch_name, commit_hash, commit_hash_short, git_clean_raw)):
        return None
    return GitMetadata(
        branch_name=branch_name,
        commit_hash=commit_hash,
        commit_hash_short=commit_hash_short,
        git_clean=git_clean_raw.strip().lower() in {"1", "true", "yes", "on"},
        worktree_path=worktree_path,
    )


def _run_git(args: list[str], *, cwd: Path = PROJECT_ROOT) -> str:
    result = subprocess.run(["git", *args], capture_output=True, text=True, cwd=str(cwd), timeout=10)
    if result.returncode != 0:
        raise BenchmarkPreflightError(result.stderr.strip() or f"git {' '.join(args)} failed")
    return result.stdout.strip()


def get_git_metadata(*, cwd: Path = PROJECT_ROOT) -> GitMetadata:
    env_metadata = _env_git_metadata()
    if env_metadata is not None:
        return env_metadata
    branch_name = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=cwd)
    commit_hash = _run_git(["rev-parse", "HEAD"], cwd=cwd)
    commit_hash_short = _run_git(["rev-parse", "--short=8", "HEAD"], cwd=cwd)
    dirty = bool(_run_git(["status", "--porcelain"], cwd=cwd))
    return GitMetadata(
        branch_name=branch_name,
        commit_hash=commit_hash,
        commit_hash_short=commit_hash_short,
        git_clean=not dirty,
        worktree_path=str(cwd),
    )


def clean_git_enforcement_enabled() -> bool:
    raw = os.environ.get("MOJOGP_BENCHMARK_ENFORCE_CLEAN_GIT")
    if raw is not None:
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return os.environ.get("CI", "0").strip().lower() in {"1", "true", "yes", "on"}


def require_clean_git_worktree(*, cwd: Path = PROJECT_ROOT) -> GitMetadata:
    metadata = get_git_metadata(cwd=cwd)
    if not metadata.git_clean:
        raise BenchmarkPreflightError(
            "Benchmark runs require a clean git worktree; `git status --porcelain` was non-empty."
        )
    return metadata


def get_benchmark_git_metadata(*, cwd: Path = PROJECT_ROOT) -> GitMetadata:
    metadata = get_git_metadata(cwd=cwd)
    if metadata.git_clean or clean_git_enforcement_enabled():
        return require_clean_git_worktree(cwd=cwd) if not metadata.git_clean else metadata
    return GitMetadata(
        branch_name=metadata.branch_name,
        commit_hash=DIRTY_WORKTREE_COMMIT_HASH,
        commit_hash_short=DIRTY_WORKTREE_COMMIT_HASH_SHORT,
        git_clean=False,
        worktree_path=metadata.worktree_path,
    )


def get_container_metadata() -> ContainerMetadata:
    torch_metadata = _query_torch_gpu_metadata()
    nvidia_metadata = _query_nvidia_smi_gpu_metadata()
    gpu_total_vram_mb_raw = os.environ.get("MOJOGP_GPU_TOTAL_VRAM_MB")
    gpu_total_vram_mb = (
        None if gpu_total_vram_mb_raw in (None, "") else float(gpu_total_vram_mb_raw)
    )
    return ContainerMetadata(
        runtime=os.environ.get("MOJOGP_CONTAINER_RUNTIME") or None,
        image_tag=os.environ.get("MOJOGP_CONTAINER_IMAGE_TAG") or None,
        image_digest=os.environ.get("MOJOGP_CONTAINER_IMAGE_DIGEST") or None,
        image_id=os.environ.get("MOJOGP_CONTAINER_IMAGE_ID") or None,
        gpu_name=(
            os.environ.get("MOJOGP_GPU_NAME")
            or torch_metadata.get("gpu_name")
            or nvidia_metadata.get("gpu_name")
        ),
        gpu_total_vram_mb=gpu_total_vram_mb
        if gpu_total_vram_mb is not None
        else torch_metadata.get("gpu_total_vram_mb")
        or nvidia_metadata.get("gpu_total_vram_mb"),
        gpu_driver_version=os.environ.get("MOJOGP_GPU_DRIVER_VERSION")
        or nvidia_metadata.get("gpu_driver_version"),
        cuda_version=(
            os.environ.get("MOJOGP_CUDA_VERSION")
            or torch_metadata.get("cuda_version")
            or nvidia_metadata.get("cuda_version")
        ),
        gpu_target=(
            os.environ.get("MOJOGP_GPU_TARGET")
            or os.environ.get("GPU_TARGET")
            or torch_metadata.get("gpu_target")
        ),
    )


def _query_torch_gpu_metadata() -> dict[str, str | float]:
    try:
        import torch
    except Exception:
        return {}
    try:
        if not torch.cuda.is_available():
            return {}
        props = torch.cuda.get_device_properties(0)
        major, minor = torch.cuda.get_device_capability(0)
        return {
            "gpu_name": str(props.name),
            "gpu_total_vram_mb": float(props.total_memory) / (1024.0 * 1024.0),
            "cuda_version": None
            if torch.version.cuda is None
            else str(torch.version.cuda),
            "gpu_target": f"sm_{major}{minor}",
        }
    except Exception:
        return {}


def _query_nvidia_smi_gpu_metadata() -> dict[str, str | float]:
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return {}
    try:
        completed = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {}
    if completed.returncode != 0:
        return {}
    first_line = next(
        (line.strip() for line in completed.stdout.splitlines() if line.strip()), ""
    )
    if not first_line:
        return {}
    parts = [part.strip() for part in first_line.split(",")]
    if len(parts) < 3:
        return {}
    metadata: dict[str, str | float] = {
        "gpu_name": parts[0],
        "gpu_driver_version": parts[2],
    }
    try:
        metadata["gpu_total_vram_mb"] = float(parts[1])
    except ValueError:
        pass
    cuda_version = _query_nvidia_smi_cuda_version(nvidia_smi)
    if cuda_version is not None:
        metadata["cuda_version"] = cuda_version
    return metadata


def _query_nvidia_smi_cuda_version(nvidia_smi: str) -> str | None:
    try:
        completed = subprocess.run(
            [nvidia_smi],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    match = re.search(r"CUDA Version:\s*([0-9.]+)", completed.stdout)
    return None if match is None else match.group(1)


def _metadata_version(distribution_name: str) -> str | None:
    try:
        return importlib_metadata.version(distribution_name)
    except importlib_metadata.PackageNotFoundError:
        return None


def _mojo_cli_version() -> str | None:
    mojo_bin = shutil.which("mojo")
    if mojo_bin is None:
        return None
    try:
        completed = subprocess.run(
            [mojo_bin, "--version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip() or completed.stderr.strip() or None


def get_toolchain_package_metadata(gpu_target: str | None = None) -> ToolchainPackageMetadata:
    try:
        from mojogp._version import __version__ as mojogp_version
    except Exception:  # pragma: no cover - benchmark metadata should not block import diagnostics
        mojogp_version = None

    accelerator_package_name = None
    accelerator_package_version = None
    normalized_target = (gpu_target or os.environ.get("GPU_TARGET") or "").strip().lower().replace("_", "")
    if normalized_target:
        accelerator_package_name = f"mojogp-cuda-{normalized_target}"
        accelerator_package_version = _metadata_version(accelerator_package_name)
        if accelerator_package_version is None:
            try:
                accelerator_module = import_module(f"mojogp_cuda_{normalized_target}")
                accelerator_package_version = getattr(accelerator_module, "__version__", None)
            except ImportError:
                accelerator_package_version = None

    return ToolchainPackageMetadata(
        mojogp_version=os.environ.get("MOJOGP_BENCHMARK_MOJOGP_VERSION") or mojogp_version,
        mojo_package_version=os.environ.get("MOJOGP_BENCHMARK_MOJO_PACKAGE_VERSION") or _metadata_version("mojo"),
        mojo_cli_version=os.environ.get("MOJOGP_BENCHMARK_MOJO_CLI_VERSION") or _mojo_cli_version(),
        max_package_version=os.environ.get("MOJOGP_BENCHMARK_MAX_PACKAGE_VERSION") or _metadata_version("max"),
        accelerator_package_name=os.environ.get("MOJOGP_BENCHMARK_ACCELERATOR_PACKAGE") or accelerator_package_name,
        accelerator_package_version=(
            os.environ.get("MOJOGP_BENCHMARK_ACCELERATOR_PACKAGE_VERSION") or accelerator_package_version
        ),
    )


def profiling_config_is_disabled(*, project_root: Path = PROJECT_ROOT) -> bool:
    target = project_root / "mojogp" / "kernels" / "profiling_config.mojo"
    text = target.read_text(encoding="utf-8")
    return "alias PROFILING = False" in text


def _run_profiling_probe(*, cwd: Path, jit_cache_dir: Path) -> bool:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(PROJECT_ROOT), env.get("PYTHONPATH", "")]).strip(os.pathsep)
    env["MOJOGP_JIT_CACHE_DIR"] = str(jit_cache_dir)
    completed = subprocess.run(
        [sys.executable, "-m", "tests.benchmarks.profiling_probe"],
        capture_output=True,
        text=True,
        cwd=str(cwd),
        env=env,
        timeout=600,
    )
    if completed.returncode != 0:
        raise BenchmarkPreflightError(
            "Benchmark profiling probe failed\n"
            f"stdout:\n{completed.stdout}\n"
            f"stderr:\n{completed.stderr}"
        )
    combined = f"{completed.stdout}\n{completed.stderr}"
    if "@ " in combined or "ProfileBlock" in combined:
        return False
    return True


def run_profiling_preflight(*, cwd: Path = PROJECT_ROOT) -> ProfilingMetadata:
    config_false = profiling_config_is_disabled(project_root=cwd)
    jit_cache_dir = Path(tempfile.mkdtemp(prefix="mojogp_benchmark_jit_cache_"))
    probe_passed = False
    if config_false:
        probe_passed = _run_profiling_probe(cwd=cwd, jit_cache_dir=jit_cache_dir)
    return ProfilingMetadata(
        profiling_config_false=config_false,
        profiling_probe_passed=probe_passed,
        jit_cache_dir=str(jit_cache_dir),
    )


def require_benchmark_preflight(*, cwd: Path = PROJECT_ROOT) -> tuple[GitMetadata, ProfilingMetadata]:
    git = get_benchmark_git_metadata(cwd=cwd)
    profiling = run_profiling_preflight(cwd=cwd)
    if not profiling.profiling_config_false:
        raise BenchmarkPreflightError("Benchmark runs require mojogp/kernels/profiling_config.mojo to set alias PROFILING = False.")
    if not profiling.profiling_probe_passed:
        raise BenchmarkPreflightError("Benchmark profiling preflight detected active Mojo profiling output.")
    return git, profiling


def new_session_id() -> str:
    return uuid.uuid4().hex[:12]


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()
