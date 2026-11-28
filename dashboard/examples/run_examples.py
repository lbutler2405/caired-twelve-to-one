"""Make a report for each example upload (examples/reports/)."""
import os
import sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")   # CPU, leaving the GPU to training jobs
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
from pathlib import Path
EX = Path(__file__).resolve().parent
sys.path.insert(0, str(EX.parent))
from caired_dash.analyse import analyse
from caired_dash.report import build_pdf
out = EX / "reports"; out.mkdir(exist_ok=True)
for p in sorted((EX / "uploads").iterdir()):
    files = {f.name: f.read_bytes() for f in (p.iterdir() if p.is_dir() else [p])}
    try:
        res = analyse(files)
    except Exception as e:
        print(p.name, "ERROR", type(e).__name__, e); continue
    (out / f"{p.stem}.pdf").write_bytes(build_pdf(res))
    r = res["results"][res["primary"]]
    print(f"{p.stem:38s} {res['primary']:6s} p={r['probability']:.3f} thr={r['threshold']:.3f} "
          f"age={res['age']} sex={res['sex']} flags={[f[1] for f in res['flags']]} removed={res['removed']}")
