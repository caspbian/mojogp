from __future__ import annotations

import re
import tomllib
from pathlib import Path

from mojogp import loader
from mojogp._version import __version__ as mojogp_version


ROOT = Path(__file__).resolve().parents[2]


def test_handwritten_jit_extension_initializers_declare_c_abi():
    for path in (ROOT / "mojogp" / "kernels" / "jit").glob("*.mojo"):
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r"^def\s+PyInit_\w+\([^)]*\).*:$", text, re.MULTILINE):
            assert 'abi("C")' in match.group(0), f"{path}:{text[:match.start()].count(chr(10)) + 1}"


def test_generated_jit_extension_initializers_declare_c_abi():
    emit_dir = ROOT / "mojogp" / "codegen_engine" / "emit"
    module_py = (emit_dir / "module.py").read_text(encoding="utf-8")
    fn_ptr_module_py = (emit_dir / "fn_ptr_module.py").read_text(encoding="utf-8")

    assert 'def PyInit_{module_name}() abi(\\"C\\") -> PythonObject:' in module_py
    assert 'def PyInit_{module_name}() abi("C") -> PythonObject:' in fn_ptr_module_py


def test_maintained_package_mojo_uses_v1_import_surface():
    legacy_import = re.compile(r"^\s*from\s+(python|gpu|memory)\b|^\s*import\s+(python|gpu|memory)\b", re.MULTILINE)
    for path in (ROOT / "mojogp").rglob("*.mojo"):
        text = path.read_text(encoding="utf-8")
        assert not legacy_import.search(text), f"legacy Mojo import in {path}"


def test_accelerator_package_metadata_matches_split_engine_contract():
    required_filenames = set(loader.required_engine_filenames())
    assert required_filenames == {
        "mojogp_jit_engine.so",
        "mojogp_jit_engine_prediction.so",
        "mojogp_jit_engine_mixed.so",
        "mojogp_jit_engine_mixed_prediction_mean.so",
        "mojogp_jit_engine_mixed_prediction_love.so",
        "mojogp_jit_engine_mixed_prediction_exact.so",
        "mojogp_jit_engine_multi_output.so",
        "mojogp_jit_engine_lmc.so",
    }
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = pyproject["project"]["optional-dependencies"]

    for target in loader._SUPPORTED_ACCELERATOR_TARGETS:
        package_name = f"mojogp-cuda-{target}"
        package_dir = ROOT / "accelerator_packages" / target
        accelerator_pyproject = tomllib.loads((package_dir / "pyproject.toml").read_text(encoding="utf-8"))
        module_dir = package_dir / "src" / f"mojogp_cuda_{target}"
        init_text = (module_dir / "__init__.py").read_text(encoding="utf-8")
        manifest_text = (package_dir / "MANIFEST.in").read_text(encoding="utf-8")

        assert extras[target] == [f"{package_name}=={mojogp_version}"]
        assert extras[f"sm_{target[2:]}"] == [f"{package_name}=={mojogp_version}"]
        assert accelerator_pyproject["project"]["version"] == mojogp_version
        assert accelerator_pyproject["project"]["dependencies"] == [f"mojogp=={mojogp_version}"]
        assert accelerator_pyproject["tool"]["setuptools"]["package-data"][f"mojogp_cuda_{target}"] == ["*.so"]
        assert f'__version__ = "{mojogp_version}"' in init_text
        assert f'SM_TARGET = "{target}"' in init_text
        assert 'with_name("mojogp_jit_engine.so")' in init_text
        assert f"include src/mojogp_cuda_{target}/*.so" in manifest_text
        assert not any((package_dir / "src").glob("*.egg-info"))
        assert not any(path.is_file() for path in module_dir.glob("__pycache__/*"))
