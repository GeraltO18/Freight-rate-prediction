#!/usr/bin/env python
"""Build reports/Freight_Rate_Report.pdf (run after run_pipeline.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from freight_rate.report import build  # noqa: E402

if __name__ == "__main__":
    print("wrote", build())
