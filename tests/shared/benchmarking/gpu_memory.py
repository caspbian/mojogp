"""GPU memory measurement utilities.

Provides lightweight memory tracking with fallback chain:
pynvml -> nvidia-smi subprocess -> torch.cuda

IMPORTANT: Memory tracking must NOT impact benchmark performance.
Accurate timing is more important than accurate memory measurement.
"""

import os
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional
import numpy as np

# Try to import torch for CUDA memory tracking
try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

# Try to import pynvml for direct GPU memory access
try:
    import pynvml

    pynvml.nvmlInit()
    HAS_PYNVML = True
except (ImportError, Exception):
    HAS_PYNVML = False


class GPUMemoryTracker:
    """Lightweight GPU memory tracker with fallback chain.

    Provides single-point snapshots (no polling overhead).
    Use GPUMemoryMonitor for continuous monitoring with statistics.
    """

    def __init__(self, device_index: int = 0):
        self._device_index = device_index
        self._method = self._detect_method()
        self._baseline_mb = 0.0

        if HAS_PYNVML:
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        else:
            self._handle = None

    def _detect_method(self) -> str:
        """Detect the best available memory tracking method."""
        if HAS_PYNVML:
            return "pynvml"

        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0:
                return "nvidia-smi"
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

        if HAS_TORCH and torch.cuda.is_available():
            return "torch.cuda"

        return "none"

    def reset(self):
        """Reset peak memory counters and record baseline."""
        if HAS_TORCH and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

        self._baseline_mb = self._get_current_gpu_mb()

    def _get_current_gpu_mb(self) -> float:
        """Get current GPU memory usage in MB."""
        if self._method == "pynvml" and self._handle:
            info = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
            return info.used / (1024 * 1024)

        elif self._method == "nvidia-smi":
            try:
                result = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.used",
                        "--format=csv,noheader,nounits",
                        f"--id={self._device_index}",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if result.returncode == 0:
                    return float(result.stdout.strip())
            except (subprocess.TimeoutExpired, ValueError):
                pass
            return 0.0

        elif self._method == "torch.cuda" and HAS_TORCH:
            return torch.cuda.memory_allocated(self._device_index) / (1024 * 1024)

        return 0.0

    def snapshot(self) -> Dict[str, float]:
        """Take a memory snapshot.

        Returns:
            dict with keys: peak_gpu_mb, current_gpu_mb, baseline_gpu_mb,
                           delta_gpu_mb, torch_peak_mb, torch_current_mb, method
        """
        current_gpu_mb = self._get_current_gpu_mb()

        torch_peak_mb = 0.0
        torch_current_mb = 0.0
        if HAS_TORCH and torch.cuda.is_available():
            torch.cuda.synchronize()
            torch_peak_mb = torch.cuda.max_memory_allocated(self._device_index) / (
                1024 * 1024
            )
            torch_current_mb = torch.cuda.memory_allocated(self._device_index) / (
                1024 * 1024
            )

        return {
            "peak_gpu_mb": current_gpu_mb,  # Best estimate of peak
            "current_gpu_mb": current_gpu_mb,
            "baseline_gpu_mb": self._baseline_mb,
            "delta_gpu_mb": max(current_gpu_mb - self._baseline_mb, 0.0),
            "torch_peak_mb": torch_peak_mb,
            "torch_current_mb": torch_current_mb,
            "method": self._method,
        }


class GPUMemoryMonitor:
    """Background thread that polls GPU memory at regular intervals.

    IMPORTANT: Uses a background thread with configurable polling interval
    to minimize performance impact. Default interval is 100ms which adds
    negligible overhead.

    For very short benchmarks (<1s), consider disabling monitoring or using
    GPUMemoryTracker for single snapshots instead.
    """

    def __init__(self, interval: float = 0.1, device_index: int = 0):
        """Initialize the memory monitor.

        Args:
            interval: Polling interval in seconds. Default 0.1 (100ms).
            device_index: GPU device index to monitor.
        """
        self._device_index = device_index
        self._method = self._detect_method()

        # Adjust interval for slow methods
        if self._method == "nvidia-smi" and interval < 0.5:
            self._interval = 0.5  # Minimum 500ms for subprocess calls
        else:
            self._interval = interval

        self._samples: List[float] = []
        self._running = False
        self._thread: Optional[threading.Thread] = None

        if HAS_PYNVML:
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        else:
            self._handle = None

    def _detect_method(self) -> str:
        """Detect the best available memory tracking method."""
        if HAS_PYNVML:
            return "pynvml"

        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0:
                return "nvidia-smi"
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

        if HAS_TORCH and torch.cuda.is_available():
            return "torch.cuda"

        return "none"

    def _get_memory_mb(self) -> float:
        """Get current GPU memory usage in MB."""
        if self._method == "pynvml" and self._handle:
            info = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
            return info.used / (1024 * 1024)

        elif self._method == "nvidia-smi":
            try:
                result = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.used",
                        "--format=csv,noheader,nounits",
                        f"--id={self._device_index}",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=2,
                )
                if result.returncode == 0:
                    return float(result.stdout.strip())
            except (subprocess.TimeoutExpired, ValueError):
                pass
            return 0.0

        elif self._method == "torch.cuda" and HAS_TORCH:
            return torch.cuda.memory_allocated(self._device_index) / (1024 * 1024)

        return 0.0

    def _monitor_loop(self):
        """Background monitoring loop."""
        while self._running:
            mem = self._get_memory_mb()
            self._samples.append(mem)
            time.sleep(self._interval)

    def start(self):
        """Start background memory monitoring."""
        if self._method == "none":
            return

        self._samples = []
        self._running = True
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()

    def stop(self):
        """Stop monitoring."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
            self._thread = None

    def get_stats(self) -> Dict[str, float]:
        """Get memory statistics (mean, min, max, var, std, samples).

        Returns:
            dict with keys: mean_mb, min_mb, max_mb, var_mb, std_mb, samples, method
        """
        if not self._samples:
            return {
                "mean_mb": 0.0,
                "min_mb": 0.0,
                "max_mb": 0.0,
                "var_mb": 0.0,
                "std_mb": 0.0,
                "samples": 0,
                "method": self._method,
            }

        arr = np.array(self._samples)
        return {
            "mean_mb": float(np.mean(arr)),
            "min_mb": float(np.min(arr)),
            "max_mb": float(np.max(arr)),
            "var_mb": float(np.var(arr)),
            "std_mb": float(np.std(arr)),
            "samples": len(arr),
            "method": self._method,
        }


def measure_gpu_phase(run_fn, *, interval: float = 0.01) -> tuple[object, Dict[str, float]]:
    """Execute one workload segment with isolated GPU memory telemetry.

    This is intentionally lightweight: reset the baseline, run the workload,
    and return both the result and a small telemetry bundle with baseline, peak,
    and delta GPU memory.
    """

    reset_torch_memory_stats()
    tracker = GPUMemoryTracker()
    tracker.reset()
    monitor = GPUMemoryMonitor(interval=interval)
    monitor.start()
    try:
        result = run_fn()
    finally:
        monitor.stop()

    snapshot = tracker.snapshot()
    stats = monitor.get_stats()
    stats.update(get_torch_memory_stats())
    phase_peak_gpu_mb = max(
        float(stats.get("max_mb", 0.0)),
        float(snapshot.get("peak_gpu_mb", 0.0)),
    )
    phase_baseline_gpu_mb = float(snapshot.get("baseline_gpu_mb", 0.0))
    stats["phase_peak_gpu_mb"] = phase_peak_gpu_mb
    stats["phase_baseline_gpu_mb"] = phase_baseline_gpu_mb
    stats["phase_delta_gpu_mb"] = max(
        phase_peak_gpu_mb - phase_baseline_gpu_mb,
        float(snapshot.get("delta_gpu_mb", 0.0)),
    )
    return result, stats


def get_torch_memory_stats(device_index: int = 0) -> Dict[str, float]:
    """Get PyTorch CUDA memory statistics.

    This is a lightweight call that doesn't require polling.
    """
    if not HAS_TORCH or not torch.cuda.is_available():
        return {
            "torch_peak_mb": 0.0,
            "torch_current_mb": 0.0,
            "torch_reserved_mb": 0.0,
        }

    try:
        torch.cuda.synchronize()
        return {
            "torch_peak_mb": torch.cuda.max_memory_allocated(device_index)
            / (1024 * 1024),
            "torch_current_mb": torch.cuda.memory_allocated(device_index)
            / (1024 * 1024),
            "torch_reserved_mb": torch.cuda.memory_reserved(device_index)
            / (1024 * 1024),
        }
    except RuntimeError:
        # No valid CUDA device
        return {
            "torch_peak_mb": 0.0,
            "torch_current_mb": 0.0,
            "torch_reserved_mb": 0.0,
        }


def reset_torch_memory_stats(device_index: int = 0):
    """Reset PyTorch CUDA peak memory statistics."""
    if HAS_TORCH and torch.cuda.is_available():
        try:
            torch.cuda.reset_peak_memory_stats(device_index)
            torch.cuda.synchronize()
        except RuntimeError:
            # No valid CUDA device
            pass


class NvidiaSMIProcessMemoryReader:
    """Read process-attributed and whole-device GPU telemetry via nvidia-smi.

    Process-attributed memory is queried from ``--query-compute-apps`` and is
    suitable for benchmark attribution when each case runs in a child process.
    Whole-device telemetry is recorded separately as context only.
    """

    def __init__(self, *, pid: int | None = None, device_index: int = 0):
        self.pid = os.getpid() if pid is None else int(pid)
        self.device_index = int(device_index)

    def process_memory_mb(self) -> float:
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return 0.0
        if result.returncode != 0:
            return 0.0

        total = 0.0
        for line in result.stdout.strip().splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) != 2:
                continue
            try:
                pid = int(parts[0])
                used_mb = float(parts[1])
            except ValueError:
                continue
            if pid == self.pid:
                total += used_mb
        return total

    def device_context(self) -> dict[str, float | str | None]:
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,memory.used,memory.free,memory.total,utilization.gpu,utilization.memory",
                    "--format=csv,noheader,nounits",
                    f"--id={self.device_index}",
                ],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return {}
        if result.returncode != 0:
            return {}
        line = result.stdout.strip().splitlines()[0] if result.stdout.strip() else ""
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 7:
            return {}
        index, name, used, free, total, gpu_util, mem_util = parts
        try:
            return {
                "device_index": float(index),
                "device_name": name,
                "device_memory_used_mb": float(used),
                "device_memory_free_mb": float(free),
                "device_memory_total_mb": float(total),
                "device_gpu_util_percent": float(gpu_util),
                "device_memory_util_percent": float(mem_util),
            }
        except ValueError:
            return {"device_name": name}


class GPUMemoryTimeline:
    """Named GPU memory timeline for benchmark phases.

    The default mode records low-overhead snapshots only. Phase polling is
    optional because polling uses repeated ``nvidia-smi`` subprocess calls and
    therefore has measurable overhead on short workloads.
    """

    def __init__(
        self,
        *,
        pid: int | None = None,
        device_index: int = 0,
        include_device_context: bool = True,
        poll_interval_s: float = 0.0,
    ):
        self.reader = NvidiaSMIProcessMemoryReader(pid=pid, device_index=device_index)
        self.include_device_context = bool(include_device_context)
        self.poll_interval_s = float(poll_interval_s)
        self.started_at = time.perf_counter()
        self.snapshots: list[dict[str, Any]] = []
        self.phases: list[dict[str, Any]] = []

    def snapshot(self, label: str) -> dict[str, Any]:
        process_mb = self.reader.process_memory_mb()
        snapshot: dict[str, Any] = {
            "label": label,
            "time_s": time.perf_counter() - self.started_at,
            "process_gpu_mb": process_mb,
            # Backward-compatible generic name for callers that only track one metric.
            "gpu_mb": process_mb,
        }
        if self.include_device_context:
            snapshot["device"] = self.reader.device_context()
        self.snapshots.append(snapshot)
        return snapshot

    def phase(self, name: str) -> "GPUMemoryTimelinePhase":
        return GPUMemoryTimelinePhase(self, name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_reader": "nvidia-smi-process",
            "poll_interval_s": self.poll_interval_s,
            "snapshots": self.snapshots,
            "phases": self.phases,
            "derived": self.derived(),
        }

    def derived(self) -> dict[str, Any]:
        by_label = {
            item["label"]: float(item.get("process_gpu_mb", 0.0))
            for item in self.snapshots
        }
        by_phase = {item["name"]: item for item in self.phases}
        baseline_label = (
            "after_warmup_cleanup"
            if "after_warmup_cleanup" in by_label
            else (
                "after_imports"
                if "after_imports" in by_label
                else "after_mojogp_import"
            )
        )
        steady_baseline = float(by_label.get(baseline_label, 0.0))
        fit_phase = by_phase.get("fit", {})
        cache_phase = by_phase.get("prediction_cache", {})
        predict_phase = by_phase.get("predict", {})
        return {
            "steady_baseline_label": baseline_label,
            "steady_baseline_mb": steady_baseline,
            "before_fit_mb": by_label.get("before_fit"),
            "model_construct_delta_mb": _optional_delta(
                by_label.get("after_data_and_model_construct"), steady_baseline
            ),
            "fit_peak_delta_from_before_mb": fit_phase.get("peak_delta_mb"),
            "fit_end_delta_from_before_mb": fit_phase.get("end_delta_mb"),
            "fit_peak_delta_from_steady_baseline_mb": _optional_delta(
                fit_phase.get("peak_mb"), steady_baseline
            ),
            "after_fit_delta_from_steady_baseline_mb": _optional_delta(
                by_label.get("after_fit"), steady_baseline
            ),
            "prediction_cache_peak_delta_from_before_mb": cache_phase.get(
                "peak_delta_mb"
            ),
            "prediction_cache_end_delta_from_before_mb": cache_phase.get(
                "end_delta_mb"
            ),
            "predict_peak_delta_from_before_mb": predict_phase.get("peak_delta_mb"),
            "predict_end_delta_from_before_mb": predict_phase.get("end_delta_mb"),
            "after_cleanup_delta_from_steady_baseline_mb": _optional_delta(
                by_label.get("after_cleanup"), steady_baseline
            ),
        }


class GPUMemoryTimelinePhase:
    def __init__(self, timeline: GPUMemoryTimeline, name: str):
        self.timeline = timeline
        self.name = name
        self.samples: list[float] = []
        self.start_mb = 0.0
        self.end_mb = 0.0
        self.started_at = 0.0
        self._running = False
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "GPUMemoryTimelinePhase":
        self.start_mb = self.timeline.reader.process_memory_mb()
        self.started_at = time.perf_counter()
        self.samples = [self.start_mb]
        self._running = self.timeline.poll_interval_s > 0.0
        if self._running:
            self._thread = threading.Thread(target=self._poll_loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=max(self.timeline.poll_interval_s * 4.0, 0.5))
        self.end_mb = self.timeline.reader.process_memory_mb()
        self.samples.append(self.end_mb)
        peak_mb = max(self.samples) if self.samples else max(self.start_mb, self.end_mb)
        self.timeline.phases.append(
            {
                "name": self.name,
                "time_s": time.perf_counter() - self.started_at,
                "start_mb": self.start_mb,
                "peak_mb": peak_mb,
                "end_mb": self.end_mb,
                "peak_delta_mb": max(peak_mb - self.start_mb, 0.0),
                "end_delta_mb": self.end_mb - self.start_mb,
                "samples": len(self.samples),
                "poll_interval_s": self.timeline.poll_interval_s,
            }
        )

    def _poll_loop(self) -> None:
        while self._running:
            self.samples.append(self.timeline.reader.process_memory_mb())
            time.sleep(self.timeline.poll_interval_s)


def _optional_delta(value: Any, baseline: float) -> float | None:
    if value is None:
        return None
    return float(value) - baseline
