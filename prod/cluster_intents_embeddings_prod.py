#!/usr/bin/env python3
"""Backward-compatible CLI wrapper for production embedding clustering."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from intent_clustering.embedding_clustering import main


if __name__ == "__main__":
    raise SystemExit(main())
