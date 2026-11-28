"""CAIRED dashboard. The preprocessing, evaluation and Grad-CAM code is the project's own
(config/), loaded once here so the app can never drift from the analysis in the paper."""
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parents[2]))
_cfg = str(ROOT / "config")
if _cfg not in sys.path:
    sys.path.append(_cfg)

import ecg_preprocess as pp   # noqa: E402,F401
import evaluation as ev       # noqa: E402,F401
import gradcam as gc          # noqa: E402,F401
