#!/usr/bin/env python3
"""Validate MojoGP release package versions across package metadata."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import re
import sys

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback if available.
    import tomli as tomllib  # type: ignore[no-redef]


ACCELERATOR_TARGETS = ("sm75", "sm80", "sm86", "sm89", "sm90", "sm100", "sm120")
VERSION_RE = re.compile(r"^(?P<major>\d+)\.(?P<year>\d{2})\.(?P<month>\d{1,2})\.(?P<release>\d+)$")
PY_VERSION_RE = re.compile(r'__version__\s*=\s*["\']([^"\']+)["\']')


def _load_toml(path: Path) -> dict:
    with path.open("rb") as file:
        return tomllib.load(file)


def _python_version(path: Path) -> str:
    match = PY_VERSION_RE.search(path.read_text(encoding="utf-8"))
    if not match:
        raise ValueError(f"No __version__ assignment found in {path}")
    return match.group(1)


def _expected_version(release_date: date, major: int, intra_month_release: int) -> str:
    return f"{major}.{release_date.year % 100}.{release_date.month}.{intra_month_release}"


def _validate_version_shape(version: str) -> list[str]:
    match = VERSION_RE.match(version)
    if match is None:
        return [
            f"version {version!r} must follow <major>.<YY>.<M>.<intra_month_release>"
        ]
    month = int(match.group("month"))
    if not 1 <= month <= 12:
        return [f"version {version!r} has invalid month component {month}"]
    return []


def _check_metadata(project_root: Path, expected: str) -> list[str]:
    errors: list[str] = []
    root_pyproject = _load_toml(project_root / "pyproject.toml")
    root_version = root_pyproject["project"]["version"]
    if root_version != expected:
        errors.append(f"pyproject.toml project.version is {root_version}, expected {expected}")

    package_version = _python_version(project_root / "mojogp" / "_version.py")
    if package_version != expected:
        errors.append(f"mojogp/_version.py is {package_version}, expected {expected}")

    extras = root_pyproject["project"].get("optional-dependencies", {})
    for target in ACCELERATOR_TARGETS:
        dependency = f"mojogp-cuda-{target}=={expected}"
        for extra_name in (target, f"sm_{target[2:]}"):
            values = extras.get(extra_name)
            if values != [dependency]:
                errors.append(
                    f"pyproject.toml extra {extra_name!r} is {values}, expected [{dependency!r}]"
                )

        package_root = project_root / "accelerator_packages" / target
        accelerator_pyproject = _load_toml(package_root / "pyproject.toml")
        accelerator_version = accelerator_pyproject["project"]["version"]
        if accelerator_version != expected:
            errors.append(
                f"accelerator_packages/{target}/pyproject.toml project.version is "
                f"{accelerator_version}, expected {expected}"
            )
        dependencies = accelerator_pyproject["project"].get("dependencies", [])
        if dependencies != [f"mojogp=={expected}"]:
            errors.append(
                f"accelerator_packages/{target}/pyproject.toml dependencies are "
                f"{dependencies}, expected ['mojogp=={expected}']"
            )

        module_name = f"mojogp_cuda_{target}"
        init_version = _python_version(package_root / "src" / module_name / "__init__.py")
        if init_version != expected:
            errors.append(
                f"accelerator_packages/{target}/src/{module_name}/__init__.py is "
                f"{init_version}, expected {expected}"
            )
    return errors


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root containing pyproject.toml.",
    )
    parser.add_argument(
        "--release-date",
        default=date.today().isoformat(),
        help="Release date in YYYY-MM-DD format. Defaults to today.",
    )
    parser.add_argument(
        "--major",
        type=int,
        default=0,
        help="Major/breaking release line. Defaults to 0 for the current alpha line.",
    )
    parser.add_argument(
        "--intra-month-release",
        type=int,
        default=0,
        help="Zero-based release counter within the release month.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    release_date = date.fromisoformat(args.release_date)
    expected = _expected_version(release_date, args.major, args.intra_month_release)
    errors = _validate_version_shape(expected)
    errors.extend(_check_metadata(args.project_root, expected))

    if errors:
        print(f"Release version check failed. Expected MojoGP package version: {expected}")
        for error in errors:
            print(f"ERROR: {error}")
        return 1

    print(f"Release version check passed: {expected}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
