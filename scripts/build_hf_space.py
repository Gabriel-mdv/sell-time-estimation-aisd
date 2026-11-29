"""Assemble a Hugging Face Space (Docker SDK) bundle for the advisor API.

A Space needs its Dockerfile and a README with YAML front-matter at the repository root,
so this copies only what the API needs into build/hf_space/ with the same layout the
Dockerfile expects.

    python scripts/build_hf_space.py
    # then, in a clone of your Space repo:
    #   copy build/hf_space/* into it, git add -A, git commit, git push
"""

from __future__ import annotations

import os
import shutil
import stat
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build" / "hf_space"

FRONT_MATTER = """---
title: MultiCrop Sell-Timing Advisor API
emoji: 🌱
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
short_description: Sell-now-or-wait advice for Rwandan tomato and carrot farmers
---

# Multi-Crop Sell-Timing Advisor API

FastAPI service behind the Sell-Timing Advisor mobile app. Source code, notebooks and
evaluation live in the GitHub repository: https://github.com/Gabriel-mdv/sell-time-estimation-aisd

- Interactive docs: `/docs`
- Health and model fingerprint: `/api/health`
- Advice: `POST /api/advice`

The model is fitted at image build time (`random_state=42`) from the committed raw price exports.
No secrets are required.
"""


def _clear(path: Path) -> None:
    """Remove a previous bundle; tolerate read-only files and brief sync-client locks (Windows/OneDrive)."""
    def force(func, p, _exc):
        os.chmod(p, stat.S_IWRITE)
        func(p)

    for attempt in range(5):
        try:
            shutil.rmtree(path, onerror=force)
            return
        except OSError:
            if attempt == 4:
                raise
            time.sleep(1)


def main() -> None:
    if OUT.exists():
        _clear(OUT)
    (OUT / "mobile_app" / "backend").mkdir(parents=True)

    shutil.copytree(ROOT / "src", OUT / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(ROOT / "data" / "raw", OUT / "data" / "raw")
    shutil.copy2(ROOT / "mobile_app" / "__init__.py", OUT / "mobile_app" / "__init__.py")
    backend = ROOT / "mobile_app" / "backend"
    for f in [*backend.glob("*.py"), backend / "requirements.txt"]:
        shutil.copy2(f, OUT / "mobile_app" / "backend" / f.name)

    dockerfile = (backend / "Dockerfile").read_text(encoding="utf-8")
    # Same image as the tested one; only the port changes (HF Spaces routes to app_port 7860).
    dockerfile = dockerfile.replace("EXPOSE 8000", "ENV PORT=7860\nEXPOSE 7860")
    (OUT / "Dockerfile").write_text(dockerfile, encoding="utf-8")
    (OUT / "README.md").write_text(FRONT_MATTER, encoding="utf-8")

    files = sorted(p.relative_to(OUT).as_posix() for p in OUT.rglob("*") if p.is_file())
    print(f"Space bundle written to {OUT} ({len(files)} files):")
    for f in files:
        print("  ", f)


if __name__ == "__main__":
    main()
