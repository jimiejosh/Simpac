"""Clean standalone entry point for PyInstaller single-file OS binaries."""

from __future__ import annotations

import sys

from simpac.cli import main

if __name__ == "__main__":
    sys.exit(main())
