"""Prepare the 31-lane Tidy3D design setup and local FlexCredit estimate.

This script builds and validates the local Tidy3D problem, writes the design and
verification specifications, checks the local GDS preflight, and estimates cost from
the measured 4-lane task costs scaled by Tidy3D grid cell count. It uploads nothing
and submits no jobs.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import tidy3d as td  # noqa: E402

from pta import blocks, pdk, polygons, t3d  # noqa: E402
from pta import layout as layout_module  # noqa: E402
from pta.config import load_config  # noqa: E402
from pta.core import build_core  # noqa: E402

CONFIG_PATH = ROOT / "configs" / "pta_31lane.yaml"

# Measured reference costs from the existing 4-lane logs:
#   0.322 credits for one design task, 24 x 28 x 2.8 um, min_steps_per_wvl=10
#     artifacts/tidy3d/design_chain_v8c.log
#   1.374 credits for one verification task, 24 x 28 x 2.8 um, min_steps_per_wvl=25
#     artifacts/tidy3d/design_chain_v8.log
# Grid cells are from Tidy3D's local GridSpec for those reference simulations.
REFERENCE = {
    "design_job_credits": 0.322,
    "design_grid_cells": 8_523_900,
    "verify_job_credits": 1.374,
    "verify_grid_cells": 87_219_000,
}


def _cells(sim: td.Simulation) -> int:
    return math.prod(int(value) for value in sim.grid.num_cells)


def _artifact_root(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def main() -> int:
    started = time.perf_counter()
    cfg = load_config(CONFIG_PATH)
    out_dir = _artifact_root(cfg.artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdk.install(cfg)

    core = build_core(cfg)
    spec_path = t3d.write_design_spec(cfg, core.weights, out_dir / "tidy3d_design_spec.json")

    design, _objective = t3d.build_inverse_design(cfg, core.weights)
    t3d.validate_design(design)
    design_tasks = t3d.design_tasks(cfg)
    design_names = list(design.task_names)
    design_cells = _cells(design.simulations[0])

    core_gds = out_dir / "pta_core.gds"
    verify_paths: list[Path] = []
    verify_cells = None
    if core_gds.exists():
        verify_paths = t3d.write_verification_specs(cfg, core_gds, out_dir / "tidy3d")
        for path in verify_paths:
            td.Simulation.model_validate_json(path.read_text(encoding="utf-8")).validate_pre_upload()
        verify_cells = _cells(t3d.build_verification_sim(cfg, core_gds, 0))
        t3d.write_straight_validation_spec(cfg, out_dir / "tidy3d" / "tidy3d_validate_straight.json")
    else:
        print(f"warning: {core_gds} is missing; verification specs were not written", flush=True)

    density0 = t3d.design_initial_density(cfg)
    core0 = build_core(cfg, density=density0, backend="tidy3d")
    polygons0 = polygons.density_to_polygons(density0, cfg)
    component0, landings0 = blocks.freeform_core(cfg, core0, polygons0, cfg.freqs_hz)
    with tempfile.TemporaryDirectory() as scratch:
        gds0 = layout_module.export_gds(component0, Path(scratch) / "preflight_core.gds")
        gds_bytes = gds0.stat().st_size

    design_ratio = design_cells / REFERENCE["design_grid_cells"]
    design_job = REFERENCE["design_job_credits"] * design_ratio
    per_epoch = design_job * len(design_tasks)
    schedule_steps = int(t3d.DESIGN_EPOCHS)
    full_adjoint = per_epoch * schedule_steps
    verify_job = None
    verify_total = None
    if verify_cells is not None:
        verify_ratio = verify_cells / REFERENCE["verify_grid_cells"]
        verify_job = REFERENCE["verify_job_credits"] * verify_ratio
        verify_total = verify_job * cfg.N
    total_full = full_adjoint + (verify_total or 0.0)

    cost = {
        "schema": "pta.tidy3d.31lane_cost_estimate.v1",
        "submitted": False,
        "method": (
            "measured 4-lane task cost scaled by Tidy3D local grid cell count; "
            "no task uploaded or submitted"
        ),
        "reference": {
            "design_job_credits": REFERENCE["design_job_credits"],
            "design_domain_um": [24.0, 28.0, 2.8],
            "design_grid_cells": REFERENCE["design_grid_cells"],
            "verify_job_credits": REFERENCE["verify_job_credits"],
            "verify_domain_um": [24.0, 28.0, 2.8],
            "verify_grid_cells": REFERENCE["verify_grid_cells"],
            "sources": [
                "artifacts/tidy3d/design_chain_v8c.log",
                "artifacts/tidy3d/design_chain_v8.log",
            ],
        },
        "design": {
            "tasks_per_epoch": len(design_tasks),
            "domain_um": list(design.simulations[0].size),
            "grid_cells": design_cells,
            "cell_scale_vs_reference": design_ratio,
            "credits_per_job": design_job,
            "credits_per_epoch": per_epoch,
            "schedule_steps": schedule_steps,
            "credits_full_schedule": full_adjoint,
            "pilot_4_epoch_credits": per_epoch * min(4, schedule_steps),
        },
        "verification": {
            "tasks": cfg.N,
            "domain_um": None if verify_cells is None else list(t3d.build_verification_sim(cfg, core_gds, 0).size),
            "grid_cells": verify_cells,
            "credits_per_job": verify_job,
            "credits_total": verify_total,
        },
        "total_full_schedule_plus_verification": total_full,
        "notes": [
            "Tidy3D estimates are maximum charges; early shutoff can lower the bill.",
            "The API cost quote was not requested because this script does not upload tasks.",
            "The 31-lane verification simulation is about 4.7x the grid cells of the old 4-lane one.",
        ],
    }
    cost_path = out_dir / "tidy3d_cost_estimate.json"
    cost_path.write_text(json.dumps(cost, indent=2) + "\n", encoding="utf-8")

    setup = {
        "schema": "pta.tidy3d.31lane_setup.v1",
        "submitted": False,
        "config": str(CONFIG_PATH.relative_to(ROOT)),
        "N": cfg.N,
        "K": cfg.K,
        "wavelengths_um": list(cfg.wavelengths_um),
        "design_region_um": [cfg.design_lx, cfg.design_ly, cfg.t_sin],
        "grid_um": cfg.dl_opt,
        "design_spec": str(spec_path.relative_to(ROOT)),
        "design_tasks": [
            {"name": name, "line": line, "input": index}
            for name, (line, index) in zip(design_names, design_tasks)
        ],
        "design_validated": True,
        "verification_specs": [str(path.relative_to(ROOT)) for path in verify_paths],
        "verification_validated": bool(verify_paths),
        "preflight": {
            "polygons": len(polygons0),
            "stub_landing_um": [min(landings0.values()), max(landings0.values())],
            "gds_bytes": gds_bytes,
        },
        "cost_estimate": str(cost_path.relative_to(ROOT)),
        "elapsed_s": round(time.perf_counter() - started, 2),
    }
    setup_path = out_dir / "tidy3d_31lane_setup.json"
    setup_path.write_text(json.dumps(setup, indent=2) + "\n", encoding="utf-8")

    print(f"setup: {setup_path}", flush=True)
    print(f"cost estimate: {cost_path}", flush=True)
    print(f"design tasks: {len(design_tasks)}, validation: ok", flush=True)
    print(f"verification specs: {len(verify_paths)}", flush=True)
    print(f"preflight: {len(polygons0)} polygons, {gds_bytes} B GDS", flush=True)
    print(f"per epoch: {per_epoch:.1f} credits", flush=True)
    print(f"full {schedule_steps}-epoch schedule: {full_adjoint:.1f} credits", flush=True)
    print(f"verification: {verify_total:.1f} credits" if verify_total is not None else "verification: not estimated", flush=True)
    print(f"total: {total_full:.1f} credits", flush=True)
    print(f"elapsed: {time.perf_counter() - started:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
