#!/usr/bin/env python
"""Run the whole solution:  python run_pipeline.py [--fast]"""
import os
import sys
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))  # silences a harmless joblib probe message

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from freight_rate.pipeline import main  # noqa: E402

if __name__ == "__main__":
    main()
