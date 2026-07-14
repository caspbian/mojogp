"""Run the single-output hparam reporting benchmark contract in isolation."""

from __future__ import annotations

from typing import Any

from tests.shared.subprocess_harness import run_child_main


def _handle(_payload: dict[str, Any], _session: Any) -> dict[str, object]:
    from tests.system_benchmarks.test_scaling_certification_harness import (
        _single_output_hparam_reporting_case,
    )

    return {"payload": _single_output_hparam_reporting_case()}


if __name__ == "__main__":
    raise SystemExit(run_child_main(_handle))
