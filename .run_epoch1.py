"""Run one epoch of the 0101 schedule.

The fence stops before an epoch whose uncached cost the balance cannot cover, and that guard
can be overridden: pass --force, or set PTA_FORCE_RUN=1, to start an epoch you know is mostly
served from tidy3d's local simulation cache while the balance sits below an uncached epoch.
Both default to strict, and both show up in the fence's own log line.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")
import numpy as np
import nbformat
import tidy3d.web as web

FORCE_ENV = "PTA_FORCE_RUN"


def forces_run(argv):
    """True when the caller wants the credits guard overridden; sets the env var it reads."""
    if "--force" in argv:
        os.environ[FORCE_ENV] = "1"
    return os.environ.get(FORCE_ENV, "").strip().lower() in {"1", "true", "yes"}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    forced = forces_run(argv)

    nb = nbformat.read("notebooks/inverse_design_multi_two_line.ipynb", as_version=4)
    codes = []
    for c in nb.cells:
        if c.cell_type == "code":
            src = "\n".join("" if l.lstrip().startswith(("%", "!")) else l for l in c.source.split("\n"))
            codes.append(src)

    markers = ["import numpy as np", "T_SIN, T_GAP", "WEIGHTS", "def build_design",
               "simulation = design.simulations[0]", "columns = int(round(DESIGN_LX / PIXEL))",
               "def geometry_report", "def load_checkpoint"]
    picked = []
    for m in markers:
        picked.append([c for c in codes if m in c][0])
    print(f"executing {len(picked)} notebook cells (skipping the cost-probe cell)")
    print(f"credits guard: {'FORCED (--force / ' + FORCE_ENV + ')' if forced else 'strict'}")

    credit_before = web.account().credit
    print(f"credit before: {credit_before:.4f}", flush=True)

    ns = {"np": np, "__name__": "__main__"}
    t0 = time.time()
    for src in picked:
        exec(compile(src, "notebook", "exec"), ns)

    fence = [c for c in nb.cells if c.cell_type == "markdown" and "## The schedule" in c.source][0].source
    body = fence.split("```python")[1].split("```")[0]

    ns["EPOCHS"] = 1
    ns["CHECKPOINT_DIR"] = Path("two_line_checkpoints_0101")
    print(f"CHECKPOINT_DIR {ns['CHECKPOINT_DIR']} | beta_schedule(1) = {ns['beta_schedule'](1):.2f}", flush=True)
    print("---- schedule output begins ----", flush=True)
    exec(compile(body, "fence", "exec"), ns)
    print("---- schedule output ends ----", flush=True)

    credit_after = web.account().credit
    print(f"credit after: {credit_after:.4f}  (spent {credit_before - credit_after:.4f})  "
          f"wall time {time.time() - t0:.0f}s", flush=True)

    out = ns["CHECKPOINT_DIR"]
    hist = json.loads((out / "history.json").read_text())
    print("files:", sorted(p.name for p in out.iterdir()))
    print("history beta:", hist["beta"])
    print("history objective:", [round(v, 6) for v in hist["objective"]])
    print("history penalty:", [round(v, 6) for v in hist["penalty"]])
    print("history target_phase:", hist["target_phase"])
    print("history epochs:", sorted(hist["jobs"]))
    print("epoch_01 beta:", float(np.load(out / "epoch_01.npz")["beta"]))
    for name, job in hist["jobs"]["epoch_01"].items():
        print(f"  {name}: overlap {job['overlap']:.4f}  amplitude {job['amplitude_ratio']:.3f}  "
              f"out {np.round(job['amplitudes'], 3).tolist()}  phase {job['phase']:+.1f} err {job['phase_error']:+.1f}")


if __name__ == "__main__":
    main()
