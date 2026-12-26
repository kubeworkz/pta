"""Submit the multi-line adjoint, then carry its density through import-em and the four runs.

The comb cannot be one inverse-design job: this ``tidy3d`` release rejects a metric with more
than one frequency, and a source-free design simulation is rejected at upload. The problem is
therefore built as ``InverseDesignMulti`` -- one simulation per (comb line, input port), each
with its own mode source -- and the objective is a differentiable ``post_process_fn`` over the
resulting ``BatchData``.

Usage::

    PTA_STEPS=1 ./.venv/Scripts/python.exe run_design_submit_v8.py
    PTA_RESUME=1 PTA_START_STEP=4 PTA_STEPS=37 ./.venv/Scripts/python.exe run_design_submit_v8.py
    PTA_ESTIMATE_ONLY=1 ./.venv/Scripts/python.exe run_design_submit_v8.py

The saved history has 3 of the 40 epochs done, so ``PTA_START_STEP=4`` with
``PTA_STEPS=37`` runs steps 4 through 40. ``PTA_STEPS`` defaults to 1, so a resume
must set it to the steps left; otherwise the loop runs one step and the script goes
on to verification.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path

sys.path.insert(0, "src")

# Tidy3D's live display writes glyphs such as the upload arrow (U+2191), which cp1252 cannot
# encode: with stdout redirected to a log on Windows the run died in rich's legacy renderer
# after its task was already uploaded, unless the caller had set PYTHONIOENCODING. Take the
# streams over as UTF-8 here, before tidy3d builds its console, so a logged run survives on
# its own.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

import numpy as np

CONFIG = Path.home() / ".config" / "tidy3d" / "config.toml"
os.environ["TIDY3D_API_KEY"] = tomllib.loads(CONFIG.read_text(encoding="utf-8"))["web"]["apikey"]

import tidy3d as td  # noqa: E402
import tidy3d.plugins.invdes as tdi  # noqa: E402
import tidy3d.web as web  # noqa: E402

from pta import blocks, pdk, polygons, t3d  # noqa: E402
from pta import layout as layout_module  # noqa: E402
from pta.config import load_config  # noqa: E402
from pta.core import build_core  # noqa: E402

_config_path = os.environ.get("PTA_CONFIG")
cfg = load_config(_config_path)
_config_args = ["--config", str(_config_path)] if _config_path else []
tidy3d_dir = Path(cfg.artifacts_dir) / "tidy3d"
tidy3d_dir.mkdir(parents=True, exist_ok=True)
pdk.install(cfg)
history_path = tidy3d_dir / "design_v8_history.hdf5"


def gds_preflight(config) -> None:
    """Build the post-solve GDS stage from the initial density, before any credits are spent.

    The v8 run solved its adjoint steps and only then died in ``blocks.freeform_core``, on a
    port path that no earlier stage had touched. The chain that failed -- density to
    polygons, core component, GDS -- costs nothing, so it runs here against the pass's own
    starting density: a port, layer or technology path that cannot be built fails in seconds
    instead of after the last paid epoch.
    """
    density0 = t3d.design_initial_density(config)
    core0 = build_core(config, density=density0, backend="tidy3d")
    polygons0 = polygons.density_to_polygons(density0, config)
    component0, landings0 = blocks.freeform_core(config, core0, polygons0, config.freqs_hz)
    with tempfile.TemporaryDirectory() as scratch:
        gds0 = layout_module.export_gds(component0, Path(scratch) / "preflight_core.gds")
        gds_bytes = gds0.stat().st_size
    print(
        f"pre-flight: GDS stage builds from the initial density -- {len(polygons0)} polygons, "
        f"stub landings {min(landings0.values()):.3f}-{max(landings0.values()):.3f} um, "
        f"{gds_bytes} B GDS",
        flush=True,
    )

core = build_core(cfg)
design, objective = t3d.build_inverse_design(cfg, core.weights)
t3d.validate_design(design)
steps = int(os.environ.get("PTA_STEPS", "1"))

print(
    f"design: {len(design.simulations)} simulations "
    f"({cfg.K} comb lines x {cfg.N} input ports), {steps} optimizer step(s)",
    flush=True,
)
print("tasks:", ", ".join(design.task_names), flush=True)

gds_preflight(cfg)

PROBE_NAME = "pta_core_cost_probe"


def clear_probe_tasks() -> int:
    """Delete the probe tasks earlier estimate runs left in the account.

    A quote needs an uploaded task, so an estimate that kept its probe would leave one draft
    behind per run; one interrupted between upload and delete leaves one too, which is how the
    cp1252 console crash contributed. Clearing first, and deleting this run's probe when the
    quote is read, leaves the account with none.
    """
    stale = [task for task in web.get_tasks() if task.get("taskName") == PROBE_NAME]
    for task in stale:
        web.delete(task["task_id"])
    return len(stale)


if os.environ.get("PTA_ESTIMATE_ONLY") == "1":
    cleared = clear_probe_tasks()
    if cleared:
        print(f"estimate: cleared {cleared} probe task(s) from earlier runs", flush=True)
    probe = web.Job(simulation=design.simulations[0], task_name=PROBE_NAME)
    probe.upload()
    task_id = probe.task_id
    try:
        per_job = probe.estimate_cost()
    finally:
        web.delete(task_id)
    print(f"estimate: {per_job} credits per simulation")
    print(f"          {per_job * len(design.simulations) * steps} credits for {steps} step(s)")
    print(f"          probe task {task_id} deleted", flush=True)
    raise SystemExit(0)

start_step = int(os.environ.get("PTA_START_STEP", "1"))
if os.environ.get("PTA_RESUME") == "1":
    result = tdi.InverseDesignResult.from_file(str(history_path))
    print(
        f"resumed from {history_path}: {len(result.objective_fn_val)} step(s) done, "
        f"continuing at scheduled step {start_step}",
        flush=True,
    )
else:
    result = None

epoch_root = tidy3d_dir / "epochs"


def epoch_saver(epoch: int):
    """Persist one epoch's SimulationData before the optimizer discards it.

    ``run_async`` keeps the results in memory and Tidy3D does not serve them afterwards, so
    without this the forward fields of every epoch are lost once the step returns.
    """

    def save(_result, step_index=None, aux_data=None):
        batch = (aux_data or {}).get("sim_data")
        if not batch:
            print(f"  epoch {epoch}: no SimulationData handed back, nothing saved", flush=True)
            return
        written = t3d.save_epoch_results(batch, epoch_root / f"epoch_{epoch:02d}")
        print(
            f"  epoch {epoch}: saved {len(written)} result(s) under "
            f"{epoch_root / f'epoch_{epoch:02d}'}",
            flush=True,
        )

    return save


# The spec's beta schedule is one beta per epoch, so each step rebuilds the design region
# at its own projection steepness rather than running one fixed beta.
started = time.time()
for offset in range(steps):
    beta = t3d.design_beta(start_step + offset)
    design, objective = t3d.build_inverse_design(cfg, core.weights, beta=beta)
    step_optimizer = tdi.AdamOptimizer(
        design=design,
        learning_rate=0.05,
        num_steps=1,
        results_cache_fname=str(history_path),
    )
    if result is None:
        params0 = t3d.design_initial_density(cfg).astype(float)[:, :, None]
        state = step_optimizer.initial_state(params0)
        result = tdi.InverseDesignResult(
            design=design, opt_state=(state,), params=(params0,)
        )
    result = step_optimizer.continue_run(
        result=result,
        num_steps=1,
        post_process_fn=objective,
        callback=epoch_saver(start_step + offset),
    )
    print(
        f"step {start_step + offset} beta={beta:.3f} "
        f"objective={float(result.objective_fn_val[-1]):.4f} "
        f"penalty={float(result.penalty[-1]):.4f}",
        flush=True,
    )
print(f"adjoint finished in {(time.time() - started) / 60:.1f} min", flush=True)
print("objective history:", [float(value) for value in result.objective_fn_val], flush=True)
print("penalty history:  ", [float(value) for value in result.penalty], flush=True)

density = t3d.design_density(cfg, result, design)
density_path = tidy3d_dir / "design_density.npz"
np.savez_compressed(density_path, density=density)
print(f"density: {density_path} {density.shape} [{density.min():.3f}, {density.max():.3f}]")

design_data = t3d.write_design_data(cfg, design, result, tidy3d_dir / "design_em.hdf5")
print(f"design data: {design_data}")

core_em = build_core(cfg, density=density, backend="tidy3d")
polygons_um = polygons.density_to_polygons(density, cfg)
component, landings = blocks.freeform_core(cfg, core_em, polygons_um, cfg.freqs_hz)
gds_path = layout_module.export_gds(component, tidy3d_dir / "core_adjoint.gds")
print(f"core GDS: {gds_path} ({len(polygons_um)} polygons)")
print("stub landings (um):", {name: round(value, 3) for name, value in landings.items()})

verify_paths = []
for index in range(cfg.N):
    simulation = t3d.build_verification_sim(cfg, gds_path, index)
    path = tidy3d_dir / f"verify_adjoint_in{index}.hdf5"
    web.run(
        simulation,
        task_name=f"pta_verify_adjoint_in{index}",
        path=str(path),
        verbose=True,
    )
    verify_paths.append(path)
    print(f"verify_in{index}: {path}")

core_out = Path(cfg.artifacts_dir) / "core_smatrix_adjoint.npz"
command = [
    sys.executable,
    "-m",
    "pta",
    "import-em",
    *_config_args,
    "--design-data",
    str(design_data),
    "--verify-data",
    *[str(path) for path in verify_paths],
    "--core-out",
    str(core_out),
]
env = dict(os.environ, PYTHONPATH="src", PYTHONIOENCODING="utf-8")
print("$", " ".join(command))
imported = subprocess.run(command, env=env, text=True)
print(imported.stdout, end="")
if imported.returncode != 0:
    raise SystemExit(f"import-em failed with exit {imported.returncode}")

run_dir = Path(cfg.artifacts_dir) / "run_core_adjoint"
command = [
    sys.executable,
    "-m",
    "pta",
    "all",
    *_config_args,
    "--core",
    str(core_out),
    "--out",
    str(run_dir),
]
print("$", " ".join(command))
final = subprocess.run(command, env=env, text=True)
print(final.stdout, end="")
raise SystemExit(final.returncode)
