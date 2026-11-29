"""Fit the advisor once and save it, so the server starts in seconds instead of re-training.

Run from the repository root (the Dockerfile runs this at image build time):
    python -m mobile_app.backend.build_artifact [output_path]
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from .advisor import ROOT, Advisor

DEFAULT_ARTIFACT = ROOT / "artifacts" / "advisor.joblib"


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("MODEL_ARTIFACT", DEFAULT_ARTIFACT))
    advisor = Advisor.build()
    advisor.save(out)
    print(json.dumps({"artifact": str(out), "size_kb": round(out.stat().st_size / 1024, 1), **advisor.info}, indent=2))


if __name__ == "__main__":
    main()
