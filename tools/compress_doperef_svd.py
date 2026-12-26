"""Compatibility entry point for ``python -m src.compress_doperef_svd``."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.compress_doperef_svd import compress_doperef_svd, main

__all__ = ["compress_doperef_svd", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
