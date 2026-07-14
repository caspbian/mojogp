from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_release_version_metadata_matches_july_2026_alpha_release():
    completed = subprocess.run(
        [
            sys.executable,
            "tools/check_release_version.py",
            "--release-date",
            "2026-07-05",
            "--intra-month-release",
            "0",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
