"""Module Loader for MojoGP.

This module handles loading compiled Mojo shared libraries as Python modules.
"""

import importlib
import importlib.resources
import importlib.util
import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .kernel import KernelNode, KernelType, categorical_prediction_buffers
from .specialization import SpecializationDecision, translate_compile_inputs

# =============================================================================
# Production JIT Engine Loader (codegen_engine fn-ptr path)
# =============================================================================

_CORE_ENGINE_MODULE = "mojogp_jit_engine"
_ENGINE_SOURCES = {
    _CORE_ENGINE_MODULE: "jit_engine_core_module.mojo",
    "mojogp_jit_engine_prediction": "jit_engine_prediction_module.mojo",
    "mojogp_jit_engine_mixed": "jit_engine_mixed_module.mojo",
    "mojogp_jit_engine_mixed_prediction_mean": "jit_engine_mixed_prediction_mean_module.mojo",
    "mojogp_jit_engine_mixed_prediction_love": "jit_engine_mixed_prediction_love_module.mojo",
    "mojogp_jit_engine_mixed_prediction_exact": "jit_engine_mixed_prediction_exact_module.mojo",
    "mojogp_jit_engine_multi_output": "jit_engine_multi_output_module.mojo",
    "mojogp_jit_engine_lmc": "jit_engine_lmc_module.mojo",
}
_ENGINE_MODULES = tuple(_ENGINE_SOURCES)
_ENGINE_FILENAMES = tuple(f"{module_name}.so" for module_name in _ENGINE_MODULES)
_ENGINE_ATTR_MODULES = {
    "benchmark_provider_ops": "mojogp_jit_engine_prediction",
    "prepare_prediction_cache": "mojogp_jit_engine_prediction",
    "predict_with_cache": "mojogp_jit_engine_prediction",
    "destroy_prediction_cache": "mojogp_jit_engine_prediction",
    "train_mixed": "mojogp_jit_engine_mixed",
    "train_multi_output": "mojogp_jit_engine_multi_output",
    "predict_multi_output": "mojogp_jit_engine_multi_output",
    "sample_multi_output_pathwise": "mojogp_jit_engine_multi_output",
    "train_multi_output_mixed": "mojogp_jit_engine_multi_output",
    "sample_multi_output_mixed_pathwise": "mojogp_jit_engine_multi_output",
    "predict_multi_output_mixed": "mojogp_jit_engine_multi_output",
    "train_lmc_mixed": "mojogp_jit_engine_lmc",
    "train_lmc": "mojogp_jit_engine_lmc",
    "sample_lmc_pathwise": "mojogp_jit_engine_lmc",
    "sample_lmc_mixed_pathwise": "mojogp_jit_engine_lmc",
    "predict_lmc": "mojogp_jit_engine_lmc",
    "predict_lmc_mixed": "mojogp_jit_engine_lmc",
}

_MIXED_PREDICTION_MODULES = {
    0: ("mojogp_jit_engine_mixed_prediction_mean", "predict_mixed_mean_only"),
    1: ("mojogp_jit_engine_mixed_prediction_love", "predict_mixed_love"),
    2: ("mojogp_jit_engine_mixed_prediction_exact", "predict_mixed_exact"),
}

_engine_module = None  # Cached lazy engine proxy
_SUPPORTED_ACCELERATOR_TARGETS = ("sm75", "sm80", "sm86", "sm89", "sm90", "sm100", "sm120")
_PRELOADED_MOJO_RUNTIME_DIRS: set[Path] = set()


def _env_flag_enabled(name: str) -> bool:
    value = os.environ.get(name, "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _normalize_gpu_target(target: str) -> str:
    normalized = target.strip().lower().replace("_", "")
    if normalized.startswith("cuda-"):
        normalized = normalized[len("cuda-") :]
    return normalized


def _detect_gpu_target() -> str:
    gpu_target = os.environ.get("GPU_TARGET")
    if gpu_target:
        return _normalize_gpu_target(gpu_target)

    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        result = None

    if result is not None and result.returncode == 0:
        first_capability = result.stdout.strip().splitlines()[0].strip()
        digits = first_capability.replace(".", "")
        if digits.isdigit():
            return f"sm{digits}"

    supported = ", ".join(f"sm_{target[2:]}" for target in _SUPPORTED_ACCELERATOR_TARGETS)
    raise RuntimeError(
        "Could not detect a CUDA compute capability for MojoGP. Set GPU_TARGET "
        f"to one of: {supported}. Example: GPU_TARGET=sm_89 python train.py"
    )


def _accelerator_install_hint(target: str) -> str:
    return f'pip install --upgrade "mojogp[{target}]"'


def _source_build_hint(target: str) -> str:
    mojo_target = f"sm_{target[2:]}"
    return (
        f"task build GPU_TARGET={mojo_target}"
    )


def required_engine_filenames() -> tuple[str, ...]:
    """Return the split native engine filenames required for a complete build."""
    return _ENGINE_FILENAMES


def _split_engine_missing_siblings(core_engine_path: Path) -> list[Path]:
    engine_dir = core_engine_path.parent
    return [engine_dir / filename for filename in _ENGINE_FILENAMES if not (engine_dir / filename).exists()]


def _format_missing_engine_files(missing: list[Path]) -> str:
    return "\n".join(f"  {path}" for path in missing)


def _isolated_load_cache_root() -> Path:
    return Path(
        os.environ.get(
            "MOJOGP_ISOLATED_LOAD_CACHE_DIR",
            str(Path.home() / ".cache" / "mojogp" / "isolated_native_loads"),
        )
    )


def _isolated_load_path(source_path: Path, isolated_load_id: str, category: str) -> Path:
    source_path = source_path.expanduser().resolve()
    stat = source_path.stat()
    fingerprint = hashlib.sha256(
        f"{source_path}:{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8")
    ).hexdigest()[:16]
    safe_category = category.replace("/", "_").replace(" ", "_")
    isolated_dir = _isolated_load_cache_root() / safe_category / fingerprint
    isolated_dir.mkdir(parents=True, exist_ok=True)
    return isolated_dir / f"{source_path.stem}__{isolated_load_id}.so"


def _preload_mojo_runtime_libraries() -> None:
    """Load the coherent Modular runtime before importing native extensions."""
    from .compiler import _find_mojo_binary_and_env

    _mojo_bin, mojo_env = _find_mojo_binary_and_env()
    lib_dirs = [Path(part) for part in mojo_env.get("LD_LIBRARY_PATH", "").split(os.pathsep) if part]
    for lib_dir in lib_dirs:
        lib_dir = lib_dir.expanduser().resolve()
        if lib_dir in _PRELOADED_MOJO_RUNTIME_DIRS or not lib_dir.exists():
            continue
        for lib_name in (
            "libAsyncRTRuntimeGlobals.so",
            "libMSupportGlobals.so",
            "libAsyncRTMojoBindings.so",
            "libKGENCompilerRTShared.so",
            "libNVPTX.so",
        ):
            lib_path = lib_dir / lib_name
            if lib_path.exists():
                ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL)
        _PRELOADED_MOJO_RUNTIME_DIRS.add(lib_dir)


def _load_accelerator_engine_path() -> str:
    target = _detect_gpu_target()
    if target not in _SUPPORTED_ACCELERATOR_TARGETS:
        supported = ", ".join(f"sm_{item[2:]}" for item in _SUPPORTED_ACCELERATOR_TARGETS)
        raise RuntimeError(
            "MojoGP does not have a prebuilt accelerator package for "
            f"GPU_TARGET={target}. Available prebuilt targets are: {supported}. "
            "Build from source with `mojo build ... --target-accelerator <sm_xx>` or install a "
            "matching supported accelerator extra."
        )

    package_name = f"mojogp_cuda_{target}"
    distribution_name = f"mojogp-cuda-{target}"
    try:
        accelerator_module = importlib.import_module(package_name)
    except ImportError as exc:
        raise RuntimeError(
            f"MojoGP needs the {distribution_name} accelerator package for "
            f"GPU_TARGET=sm_{target[2:]}. Install it with:\n"
            f"  {_accelerator_install_hint(target)}"
        ) from exc

    from ._version import __version__ as mojogp_version

    accelerator_version = getattr(accelerator_module, "__version__", None)
    if accelerator_version != mojogp_version:
        raise RuntimeError(
            f"Installed MojoGP version is {mojogp_version}, but "
            f"{distribution_name} is {accelerator_version or 'unknown'}.\n"
            "Install matching packages with:\n"
            f"  {_accelerator_install_hint(target)}"
        )

    engine_path_func = getattr(accelerator_module, "engine_path", None)
    if engine_path_func is not None:
        candidate = Path(str(engine_path_func()))
    else:
        candidate = Path(
            str(importlib.resources.files(package_name).joinpath("mojogp_jit_engine.so"))
        )
    if not candidate.exists():
        raise RuntimeError(
            f"Installed {distribution_name}=={accelerator_version} does not contain "
            f"the expected mojogp_jit_engine.so for GPU_TARGET=sm_{target[2:]}. "
            "Reinstall the matching accelerator package with:\n"
            f"  {_accelerator_install_hint(target)}"
        )
    missing = _split_engine_missing_siblings(candidate)
    if missing:
        raise RuntimeError(
            f"Installed {distribution_name}=={accelerator_version} is missing split "
            f"MojoGP native engine modules for GPU_TARGET=sm_{target[2:]}:\n"
            f"{_format_missing_engine_files(missing)}\n"
            "Reinstall the matching accelerator package with:\n"
            f"  {_accelerator_install_hint(target)}"
        )
    return str(candidate)


def _source_checkout_engine_path(project_root: Optional[Path] = None) -> str:
    """Return the source-checkout accelerator engine for development runs."""
    target = _detect_gpu_target()
    if target not in _SUPPORTED_ACCELERATOR_TARGETS:
        supported = ", ".join(f"sm_{item[2:]}" for item in _SUPPORTED_ACCELERATOR_TARGETS)
        raise RuntimeError(
            "MojoGP source-checkout mode does not have a supported accelerator target for "
            f"GPU_TARGET={target}. Available targets are: {supported}."
        )

    if project_root is None:
        project_root = Path(__file__).parent.parent
    candidate = (
        project_root
        / "accelerator_packages"
        / target
        / "src"
        / f"mojogp_cuda_{target}"
        / "mojogp_jit_engine.so"
    )
    if not candidate.exists():
        raise RuntimeError(
            "MOJOGP_FROM_SOURCE=1 is set, but MojoGP could not find the local "
            f"accelerator engine for GPU_TARGET=sm_{target[2:]} at:\n"
            f"  {candidate}\n"
            "Build it with:\n"
            f"  {_source_build_hint(target)}"
        )
    missing = _split_engine_missing_siblings(candidate)
    if missing:
        raise RuntimeError(
            "MOJOGP_FROM_SOURCE=1 is set, but MojoGP could not find the complete "
            f"split accelerator engine set for GPU_TARGET=sm_{target[2:]}:\n"
            f"{_format_missing_engine_files(missing)}\n"
            "Build it with:\n"
            f"  {_source_build_hint(target)}"
        )
    return str(candidate)


def _engine_cache_path(module_name: str = _CORE_ENGINE_MODULE) -> Path:
    """Return the cache path for the compiled JIT engine."""
    from .compiler import get_mojo_toolchain_identity

    cache_root = Path(
        os.environ.get(
            "MOJOGP_ENGINE_CACHE_DIR",
            str(Path.home() / ".cache" / "mojogp" / "jit_engine"),
        )
    )
    target = os.environ.get("GPU_TARGET", "auto")
    target_dir = target.replace("/", "_").replace(" ", "_")
    toolchain_hash = hashlib.sha256(get_mojo_toolchain_identity().encode("utf-8")).hexdigest()[:16]
    return cache_root / toolchain_hash / target_dir / f"{module_name}.so"


def _build_engine_from_package_source(
    verbose: bool = False,
    *,
    module_name: str = _CORE_ENGINE_MODULE,
) -> str:
    """Build the JIT engine into the user cache from packaged Mojo sources."""
    package_dir = Path(__file__).parent
    source_file = _ENGINE_SOURCES[module_name]
    source_path = package_dir / "kernels" / "jit" / source_file
    if not source_path.exists():
        raise FileNotFoundError(
            "Could not find MojoGP JIT engine source in the installed package: "
            f"{source_path}"
        )

    cache_path = _engine_cache_path(module_name)
    if cache_path.exists():
        return str(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    from .compiler import _find_mojo_binary_and_env

    mojo_bin, mojo_env = _find_mojo_binary_and_env()
    cmd = [
        mojo_bin,
        "build",
        str(source_path),
        "--emit",
        "shared-lib",
        "-I",
        str(package_dir),
        "-o",
        str(cache_path),
    ]
    gpu_target = os.environ.get("GPU_TARGET")
    if gpu_target:
        cmd.extend(["--target-accelerator", gpu_target])

    if verbose:
        print(f"Building MojoGP JIT engine: {' '.join(cmd)}")

    timeout = int(os.environ.get("MOJOGP_ENGINE_BUILD_TIMEOUT", "900"))
    result = subprocess.run(
        cmd,
        env=mojo_env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Failed to build MojoGP JIT engine module {module_name} from installed Mojo sources.\n"
            f"Command: {' '.join(cmd)}\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )
    if not cache_path.exists():
        raise RuntimeError(
            "MojoGP JIT engine build completed without producing expected file: "
            f"{cache_path}"
        )
    return str(cache_path)


def _load_extension_module(
    module_name: str,
    so_path: str,
    *,
    verbose: bool = False,
    fresh_load: bool = False,
    isolated_load_id: Optional[str] = None,
) -> Any:
    """Load one native engine extension, optionally from an isolated copy."""
    load_so_path = so_path
    if fresh_load and isolated_load_id:
        source_path = Path(so_path)
        isolated_path = _isolated_load_path(source_path, isolated_load_id, "engine")
        if not isolated_path.exists():
            shutil.copy2(source_path, isolated_path)
        load_so_path = str(isolated_path)

    if fresh_load and module_name in sys.modules:
        del sys.modules[module_name]
    elif module_name in sys.modules:
        return sys.modules[module_name]

    if verbose:
        print(f"Loading engine module {module_name}: {load_so_path}")

    _preload_mojo_runtime_libraries()
    spec = importlib.util.spec_from_file_location(module_name, load_so_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create module spec for: {load_so_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _sibling_engine_path(core_so_path: str, module_name: str) -> str:
    """Resolve a split sibling engine next to the core engine."""
    env_name = "MOJOGP_JIT_ENGINE_" + module_name.removeprefix("mojogp_jit_engine_").upper() + "_PATH"
    override = os.environ.get(env_name)
    if override:
        candidate = Path(override).expanduser().resolve()
        if candidate.exists():
            return str(candidate)

    core_path = Path(core_so_path)
    sibling = core_path.with_name(f"{module_name}.so")
    if sibling.exists():
        return str(sibling)

    cached = _engine_cache_path(module_name)
    if cached.exists():
        return str(cached)

    raise RuntimeError(
        f"MojoGP native engine module {module_name}.so was not found next to the core engine:\n"
        f"  {sibling}\n"
        "Build the split engine modules with `task build GPU_TARGET=<sm_xx>`."
    )


class _SplitJITEngine:
    """Lazy facade over split native engine modules."""

    def __init__(
        self,
        core_module: Any,
        core_so_path: str,
        *,
        verbose: bool = False,
        fresh_load: bool = False,
        isolated_load_id: Optional[str] = None,
    ) -> None:
        self._core_module = core_module
        self._core_so_path = core_so_path
        self._verbose = verbose
        self._fresh_load = fresh_load
        self._isolated_load_id = isolated_load_id
        self._modules: dict[str, Any] = {_CORE_ENGINE_MODULE: core_module}

    def _load_route_module(self, module_name: str) -> Any:
        module = self._modules.get(module_name)
        if module is not None:
            return module
        so_path = _sibling_engine_path(self._core_so_path, module_name)
        module = _load_extension_module(
            module_name,
            so_path,
            verbose=self._verbose,
            fresh_load=self._fresh_load,
            isolated_load_id=self._isolated_load_id,
        )
        self._modules[module_name] = module
        return module

    def predict_mixed(
        self,
        provider_info: dict[str, Any],
        y_train: Any,
        x_test: Any,
        cat_train: Any,
        cat_test: Any,
        cont_params: Any,
        noise: float,
        mean: float,
        cat_params: Any,
        cat_specs: list[dict[str, Any]],
        variance_method: int = 1,
        max_cg_iter: int = 100,
        cg_tol: float = 1e-2,
        precond_rank: int = 10,
        lanczos_rank: int = 0,
        method_int: int = 0,
    ) -> Any:
        route = _MIXED_PREDICTION_MODULES.get(int(variance_method), _MIXED_PREDICTION_MODULES[1])
        module = self._load_route_module(route[0])
        predict_fn = getattr(module, route[1])

        cat_train_arr = np.asarray(cat_train, dtype=np.int32)
        cat_test_arr = np.asarray(cat_test, dtype=np.int32)
        if cat_train_arr.ndim != 2 or cat_test_arr.ndim != 2:
            raise ValueError("mixed categorical inputs must be 2D arrays")
        n_train, num_cat_vars = cat_train_arr.shape
        n_test = int(np.asarray(x_test).shape[0])
        dim = int(np.asarray(x_test).shape[1])

        corr_flat, offsets, levels = categorical_prediction_buffers(cat_specs, cat_params)
        cat_train_var_major = np.ascontiguousarray(cat_train_arr.T)
        cat_test_var_major = np.ascontiguousarray(cat_test_arr.T)

        return predict_fn(
            provider_info,
            np.ascontiguousarray(y_train, dtype=np.float32),
            np.ascontiguousarray(x_test, dtype=np.float32),
            cat_train_var_major,
            cat_test_var_major,
            np.ascontiguousarray(cont_params, dtype=np.float32),
            float(noise),
            float(mean),
            corr_flat,
            offsets,
            levels,
            int(n_train),
            int(n_test),
            int(dim),
            int(num_cat_vars),
            int(max_cg_iter),
            float(cg_tol),
            int(precond_rank),
            int(lanczos_rank),
            int(method_int),
        )

    def __getattr__(self, name: str) -> Any:
        if hasattr(self._core_module, name):
            return getattr(self._core_module, name)
        module_name = _ENGINE_ATTR_MODULES.get(name)
        if module_name is not None:
            module = self._load_route_module(module_name)
            return getattr(module, name)
        raise AttributeError(name)

    def __dir__(self) -> list[str]:
        return sorted(set(dir(self._core_module)) | set(_ENGINE_ATTR_MODULES) | {"predict_mixed"})


def load_engine(
    verbose: bool = False,
    *,
    fresh_load: bool = False,
    isolated_load_id: Optional[str] = None,
) -> Any:
    """Load the split JIT engine facade.

    The core engine provides single-output train/predict functions. Multi-output
    and LMC engine modules are loaded lazily when their attributes are requested.

    Returns:
        A facade with the same public attributes as the native engine modules.
    """
    module_name = _CORE_ENGINE_MODULE

    global _engine_module
    if not fresh_load and _engine_module is not None:
        return _engine_module

    # Find the engine .so. Editable checkouts can use a local build artifact,
    # while installed packages load a version-matched accelerator wheel.
    override_path = os.environ.get("MOJOGP_JIT_ENGINE_PATH")
    package_dir = Path(__file__).parent
    search_paths = [
        package_dir.parent,  # project root in editable checkouts
        package_dir,  # mojogp/
        Path.cwd(),  # current directory
    ]
    if override_path:
        search_paths.insert(0, Path(override_path).expanduser().resolve().parent)

    so_path = None
    if override_path:
        override_candidate = Path(override_path).expanduser().resolve()
        if override_candidate.exists():
            so_path = str(override_candidate)
    for search_dir in search_paths:
        if so_path is not None:
            break
        candidate = search_dir / f"{module_name}.so"
        if candidate.exists():
            so_path = str(candidate)
            break

    if so_path is None and _env_flag_enabled("MOJOGP_FROM_SOURCE"):
        so_path = _source_checkout_engine_path()

    if so_path is None:
        cached_engine = _engine_cache_path(module_name)
        if cached_engine.exists():
            so_path = str(cached_engine)
        else:
            so_path = _load_accelerator_engine_path()

    missing = _split_engine_missing_siblings(Path(so_path))
    if missing:
        raise RuntimeError(
            "MojoGP found the core native engine, but the split engine set is incomplete:\n"
            f"{_format_missing_engine_files(missing)}\n"
            "Build the split engine modules with `task build GPU_TARGET=<sm_xx>` "
            "or reinstall the matching accelerator package."
        )

    module = _load_extension_module(
        module_name,
        so_path,
        verbose=verbose,
        fresh_load=fresh_load,
        isolated_load_id=isolated_load_id,
    )
    engine = _SplitJITEngine(
        module,
        so_path,
        verbose=verbose,
        fresh_load=fresh_load,
        isolated_load_id=isolated_load_id,
    )

    if not fresh_load:
        _engine_module = engine
    return engine


def load_kernel_module_engine(
    kernel: KernelNode,
    dim: int,
    force_recompile: bool = False,
    fresh_load: bool = False,
    isolated_load_id: Optional[str] = None,
    verbose: bool = False,
    gpu_target: Optional[str] = None,
    ncols_hint: Optional[list[int]] = None,
    specialization_decision: Optional[SpecializationDecision] = None,
) -> Any:
    """Load a fn-ptr kernel module compiled by the production codegen engine.

    Uses codegen_engine to generate and compile a lightweight kernel .so
    that exports function pointers for use with the JIT engine.

    Args:
        kernel: The kernel composition tree
        dim: Input dimension
        force_recompile: If True, recompile even if cached
        fresh_load: If True, reload the Python module from the cached .so even
            when it is already present in ``sys.modules``.
        isolated_load_id: Optional token used to load from a unique copied .so
            path while keeping the same embedded PyInit module name.
        verbose: Print progress
        gpu_target: GPU target (e.g. "sm_89"), None for auto
        ncols_hint: Optional list of NCOLS values to specialize for

    Returns:
        The loaded Python module with init_provider() and materialize()
    """
    from .codegen_engine.compiler import compile_kernel as engine_compile
    from .codegen_engine.compiler import compile_kernel_from_source
    from .codegen_engine.compiler import make_module_name

    if kernel.kernel_type == KernelType.PFK and kernel.operator is None:
        from .codegen_engine.emit.pfk_fn_ptr_module import emit_pfk_fn_ptr_module

        module_name = make_module_name(kernel, dim, "fn_ptr", module_suffix="pfk")
        source = emit_pfk_fn_ptr_module(module_name)
        so_path = compile_kernel_from_source(
            source,
            module_name=module_name,
            force_recompile=force_recompile,
            gpu_target=gpu_target,
        )
        load_so_path = so_path

        if fresh_load and isolated_load_id:
            source_path = Path(so_path)
            isolated_path = _isolated_load_path(source_path, isolated_load_id, "kernel")
            if not isolated_path.exists():
                shutil.copy2(source_path, isolated_path)
            load_so_path = str(isolated_path)

        if fresh_load and module_name in sys.modules:
            del sys.modules[module_name]

        if not force_recompile and module_name in sys.modules:
            if verbose:
                print(f"Engine kernel already loaded: {module_name}")
            return sys.modules[module_name]

        if force_recompile and module_name in sys.modules:
            del sys.modules[module_name]

        if verbose:
            print(f"Loading internal PFK engine kernel: {load_so_path}")

        spec = importlib.util.spec_from_file_location(module_name, load_so_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to create module spec for: {load_so_path}")

        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module

    translation = translate_compile_inputs(specialization_decision)
    resolved_ncols_hint = translation.ncols_hint or ncols_hint
    module_suffix = translation.module_suffix
    if resolved_ncols_hint:
        ncols_suffix = "ncols_" + "_".join(str(int(n)) for n in resolved_ncols_hint)
        module_suffix = (
            ncols_suffix
            if module_suffix in (None, "")
            else f"{module_suffix}_{ncols_suffix}"
        )
    # Compile (or get from cache)
    so_path = engine_compile(
        kernel,
        dim,
        mode="fn_ptr",
        schedule_overrides=translation.schedule_overrides,
        ncols_hint=resolved_ncols_hint,
        module_suffix=module_suffix,
        force_recompile=force_recompile,
        gpu_target=gpu_target,
        verbose=verbose,
    )

    # Generate module name matching the PyInit_ function in the .so
    module_name = make_module_name(
        kernel,
        dim,
        "fn_ptr",
        module_suffix=module_suffix,
    )
    load_so_path = so_path

    if fresh_load and isolated_load_id:
        source_path = Path(so_path)
        isolated_path = _isolated_load_path(source_path, isolated_load_id, "kernel")
        if not isolated_path.exists():
            shutil.copy2(source_path, isolated_path)
        load_so_path = str(isolated_path)

    if fresh_load and module_name in sys.modules:
        del sys.modules[module_name]

    # Check if already loaded
    if not force_recompile and module_name in sys.modules:
        if verbose:
            print(f"Engine kernel already loaded: {module_name}")
        return sys.modules[module_name]

    if force_recompile and module_name in sys.modules:
        del sys.modules[module_name]

    if verbose:
        print(f"Loading engine kernel: {load_so_path}")

    spec = importlib.util.spec_from_file_location(module_name, load_so_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create module spec for: {load_so_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    return module
