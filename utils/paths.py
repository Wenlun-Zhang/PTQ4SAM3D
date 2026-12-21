"""Where things are. PTQ4SAM3D is the top-level repository; SAM 3D Objects is
an unmodified checkout inside it:

    <PKG_ROOT>/                 this repository (the `ptq4sam3d` package directory)
      sam-3d-objects/           SAM 3D Objects checkout (SAM3D_ROOT); pip-installed in editable mode
        notebook/inference.py   the `Inference` entry point (not a package: added to sys.path)
        checkpoints/hf/         the FP checkpoints; deployed packages live next to them
      third_party/cutlass/      CUTLASS headers for the integer GEMMs
      dataset/<name>/           benchmark datasets (or symlinks to them)

Environment overrides: SAM3D_ROOT (the checkout), CUTLASS_PATH (the CUTLASS
directory that contains include/).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
SAM3D_ROOT = Path(os.environ.get("SAM3D_ROOT", PKG_ROOT / "sam-3d-objects")).expanduser().resolve()
CHECKPOINTS_DIR = SAM3D_ROOT / "checkpoints"
NOTEBOOK_DIR = SAM3D_ROOT / "notebook"
CUTLASS_DIR = Path(os.environ["CUTLASS_PATH"]).expanduser().resolve() if os.environ.get("CUTLASS_PATH") else PKG_ROOT / "third_party" / "cutlass"


def ensure_import_paths() -> None:
    """Make `import ptq4sam3d`, `import sam3d_objects` (fallback when it is not
    pip-installed) and `from inference import Inference` work from any cwd."""
    for p in (PKG_ROOT.parent, SAM3D_ROOT, NOTEBOOK_DIR):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def check_sam3d_root() -> Path:
    if not (NOTEBOOK_DIR / "inference.py").exists():
        raise FileNotFoundError(
            f"SAM 3D Objects checkout not found at {SAM3D_ROOT} (expected {NOTEBOOK_DIR / 'inference.py'}); "
            "clone facebookresearch/sam-3d-objects into <ptq4sam3d>/sam-3d-objects or set SAM3D_ROOT"
        )
    return SAM3D_ROOT
