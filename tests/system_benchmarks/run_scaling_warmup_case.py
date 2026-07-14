"""Run a single-output scaling warm-up in an isolated child process."""

from __future__ import annotations

from typing import Any

from tests.shared.subprocess_harness import run_child_main


def _handle(payload: dict[str, Any], _session: Any) -> dict[str, object]:
    from tests.system_benchmarks.test_scaling_certification_harness import (
        _warm_up_scaling_route_in_process,
    )

    raw_modes = payload.get("prediction_modes")
    prediction_modes = None if raw_modes is None else tuple(str(mode) for mode in raw_modes)
    _warm_up_scaling_route_in_process(
        str(payload["method"]),
        int(payload["d"]),
        prediction_modes=prediction_modes,
    )
    return {"payload": {"warmed": True}}


if __name__ == "__main__":
    raise SystemExit(run_child_main(_handle))
