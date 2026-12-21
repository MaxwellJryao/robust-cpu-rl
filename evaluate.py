"""Run the full protocol with public development randomness outside the hidden Judge."""

import sys, os, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "core"))
from benchmark import run, panel

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -I evaluate.py candidate-directory")
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
    print(json.dumps(run(Path(sys.argv[1]), panel(412103)), allow_nan=False))
