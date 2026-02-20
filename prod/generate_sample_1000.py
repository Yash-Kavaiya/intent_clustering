#!/usr/bin/env python3
"""Backward-compatible CLI wrapper for sample data generation."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from intent_clustering.sample_generator import main


if __name__ == "__main__":
    default_output = str((Path(__file__).resolve().parent / "sample_1000.csv"))
    raise SystemExit(main(default_output=default_output))
