"""Mojo compiler environment contracts."""

from pathlib import Path

from mojogp.compiler import _complete_mojo_env


def test_complete_mojo_env_uses_modular_home_config_directory(tmp_path: Path):
    sdk = tmp_path / "max"
    mojo_bin = sdk / "bin" / "mojo"
    (sdk / "bin").mkdir(parents=True)
    (sdk / "lib" / "mojo").mkdir(parents=True)
    (sdk / "share" / "max").mkdir(parents=True)
    mojo_bin.write_text("", encoding="utf-8")

    env = _complete_mojo_env(str(mojo_bin), {})

    assert env["MODULAR_HOME"] == str(sdk / "share" / "max")
    assert env["MODULAR_MOJO_MAX_PACKAGE_ROOT"] == str(sdk)
    assert env["MODULAR_MOJO_MAX_IMPORT_PATH"] == str(sdk / "lib" / "mojo")
