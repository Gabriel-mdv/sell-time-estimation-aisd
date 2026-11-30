"""Re-execute the analysis notebooks headlessly, in order, and report pass/fail.

Usage:
    python scripts/run_notebooks.py                 # all notebooks, executed in place
    python scripts/run_notebooks.py 3d 3e           # only notebooks whose name contains these tags
    python scripts/run_notebooks.py --out build/nb  # write executed copies elsewhere (committed ones untouched)

Every notebook seeds its models with random_state=42 and rebuilds its data from
data/raw, so a rerun reproduces the committed numbers and figures.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = [
    "phase2_implementation/notebooks/phase2_data_analysis.ipynb",
    "phase3_modeling/notebooks/phase3_model_selection.ipynb",
    "phase3_modeling/notebooks/phase3b_calibration_uncertainty.ipynb",
    "phase3_modeling/notebooks/phase3c_error_analysis_robustness.ipynb",
    "phase3_modeling/notebooks/phase3d_data_hygiene_collinearity.ipynb",
    "phase3_modeling/notebooks/phase3e_split_integrity_leakage.ipynb",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tags", nargs="*", help="run only notebooks whose file name contains one of these tags")
    parser.add_argument("--out", type=Path, help="directory for executed copies (default: overwrite in place)")
    parser.add_argument("--timeout", type=int, default=1800, help="per-cell timeout in seconds")
    args = parser.parse_args()

    selected = [n for n in NOTEBOOKS if not args.tags or any(t in Path(n).name for t in args.tags)]
    failed = []
    for rel in selected:
        src = ROOT / rel
        nb = nbformat.read(src, as_version=4)
        t0 = time.perf_counter()
        try:
            ExecutePreprocessor(timeout=args.timeout, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(src.parent)}})
            status = "ok"
        except Exception as exc:  # report and continue with the next notebook
            status, _ = "FAILED", failed.append(rel)
            print(str(exc)[-1500:], file=sys.stderr)
        dest = (args.out / src.name) if args.out else src
        dest.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(nb, dest)
        print(f"{status:7s} {time.perf_counter() - t0:7.1f}s  {rel}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
