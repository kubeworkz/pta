"""Prepare the 31-lane Meep forward-verification setup from the 31-lane GDS.

This script runs in the normal Windows Python environment. It reads the existing 31-lane
GDS, records the SiN core and TFLN slab polygons, and writes a geometry bundle and setup
report under ``artifacts/meep_31lane/``. It builds no Meep simulation and runs no solves.

The companion runner is ``scripts/verify_meep_31lane.py`` in the WSL Meep environment.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import gdstk  # noqa: E402
import numpy as np  # noqa: E402

from pta import polygons as polygons_module  # noqa: E402
from pta import t3d  # noqa: E402
from pta.config import load_config  # noqa: E402

CONFIG_PATH = ROOT / "configs" / "pta_31lane.yaml"
DEFAULT_GDS = ROOT / "artifacts" / "tidy3d_31lane" / "pta_core.gds"
DEFAULT_OUT = ROOT / "artifacts" / "meep_31lane"

# Measured on this laptop (2026-12-15):
#   Windows RAM: 8.1 GB total. WSL: 5.8 GiB total, about 5.0 GiB available, 6 CPU cores.
#   GPU: Intel Iris Xe, no NVIDIA CUDA.
# Measured Meep baselines from meep/epoch1.py on the old 12 x 14 x 2.8 um cell:
#   100 nm grid: 212 MB and 222-373 s per task, serial.
#   71 nm grid (14 px/um): 335 MB and 1155 s per task, serial.
LAPTOP_LIMITS = {
    "windows_ram_gb": 7.7,
    "wsl_ram_total_gb": 5.8,
    "wsl_ram_available_gb": 5.0,
    "wsl_cpu_cores": 6,
    "gpu": "Intel Iris Xe; no NVIDIA CUDA",
    "baseline": {
        "cell_um": [12.0, 14.0, 2.8],
        "resolution_100nm": 10.0,
        "cells_100nm": 470400,
        "memory_mb_100nm": 212.0,
        "solve_s_100nm": [222.0, 373.0],
        "resolution_71nm": 14.0,
        "cells_71nm": 1284192,
        "memory_mb_71nm": 335.0,
        "solve_s_71nm": 1155.0,
        "source": "meep/epoch1.py docstring measurements on the old 6 x 6 um region",
    },
}


def _cells(cell_um: list[float], resolution: float) -> int:
    return (
        max(1, round(cell_um[0] * resolution))
        * max(1, round(cell_um[1] * resolution))
        * max(1, round(cell_um[2] * resolution))
    )


def _limits(cell_um: list[float], tidy3d_cells: int) -> dict:
    base = LAPTOP_LIMITS["baseline"]
    rows = []
    for label, resolution, base_cells, memory_mb, solve_s in (
        ("100nm", 10.0, base["cells_100nm"], base["memory_mb_100nm"], base["solve_s_100nm"]),
        ("71nm", 14.0, base["cells_71nm"], base["memory_mb_71nm"], [base["solve_s_71nm"], base["solve_s_71nm"]]),
    ):
        cells = _cells(cell_um, resolution)
        ratio = cells / base_cells
        rows.append(
            {
                "name": label,
                "resolution_px_per_um": resolution,
                "grid_cells": cells,
                "cell_scale_vs_baseline": ratio,
                "memory_gb_est": memory_mb * ratio / 1024.0,
                "solve_s_serial_est": [round(seconds * ratio, 1) for seconds in solve_s],
                "solve_min_serial_est": [round(seconds * ratio / 60.0, 1) for seconds in solve_s],
                "fits_wsl_memory": memory_mb * ratio / 1024.0 <= LAPTOP_LIMITS["wsl_ram_available_gb"],
            }
        )
    tidy3d_memory_gb = base["memory_mb_71nm"] * tidy3d_cells / base["cells_71nm"] / 1024.0
    return {
        "laptop": {key: value for key, value in LAPTOP_LIMITS.items() if key != "baseline"},
        "baseline": base,
        "resolution_estimates": rows,
        "tidy3d_like_grid": {
            "grid_cells": tidy3d_cells,
            "memory_gb_est": round(tidy3d_memory_gb, 2),
            "fits_wsl_memory": False,
            "note": "same cell count as the 31-lane Tidy3D verification grid",
        },
        "verdict": (
            "The 100nm single task is near the WSL memory limit and must run alone. "
            "The 71nm and Tidy3D-like grids exceed WSL memory. The 31 forward tasks "
            "would take many hours even on the 100nm grid."
        ),
    }


def main() -> int:
    cfg = load_config(CONFIG_PATH)
    gds_path = DEFAULT_GDS
    out_dir = DEFAULT_OUT
    if not gds_path.exists():
        raise SystemExit(f"31-lane GDS not found: {gds_path}")

    library = gdstk.read_gds(str(gds_path))
    cell = next(iter(library.cells))
    sin_layer = cfg.layer("sin_core")
    tfln_layer = cfg.layer("tfln_slab")

    def polygons_for(layer: tuple[int, int]) -> list[list[list[float]]]:
        polygons = [
            [[float(x), float(y)] for x, y in polygon.points]
            for polygon in cell.polygons
            if (polygon.layer, polygon.datatype) == layer
        ]
        if not polygons:
            raise SystemExit(f"GDS {gds_path} has no polygons on layer {layer}")
        return polygons

    sin_polygons = polygons_for(sin_layer)
    tfln_polygons = polygons_for(tfln_layer)
    if any(len(polygon) < 3 for polygon in sin_polygons + tfln_polygons):
        raise SystemExit(f"GDS {gds_path} has a polygon with fewer than 3 points")
    all_points = [point for polygon in sin_polygons + tfln_polygons for point in polygon]
    x_min = min(point[0] for point in all_points)
    x_max = max(point[0] for point in all_points)
    y_min = min(point[1] for point in all_points)
    y_max = max(point[1] for point in all_points)

    density = np.asarray(t3d.design_initial_density(cfg), dtype=float)
    if density.shape != (cfg.nx, cfg.ny):
        raise SystemExit(
            f"density shape {density.shape} does not match config {(cfg.nx, cfg.ny)}"
        )
    if not np.all(np.isfinite(density)) or float(density.min()) < -1e-9 or float(density.max()) > 1.0 + 1e-9:
        raise SystemExit("density map has non-finite or out-of-range values")
    freeform_polygons = polygons_module.density_to_polygons(density, cfg)

    def _key(points: list[list[float]]) -> tuple[tuple[float, float], ...]:
        return tuple((round(float(x), 6), round(float(y), 6)) for x, y in points)

    gds_polygon_keys = {_key(points) for points in sin_polygons}
    expected_keys = {_key(points) for points in freeform_polygons}
    missing = expected_keys - gds_polygon_keys
    if missing:
        raise SystemExit(
            f"density polygons do not match the GDS: {len(missing)} freeform polygons missing"
        )
    stub_count = len(sin_polygons) - len(expected_keys)
    if stub_count != 2 * cfg.N:
        raise SystemExit(
            f"density polygons match the GDS, but expected {2 * cfg.N} stub polygons, got {stub_count}"
        )

    wavelengths = list(cfg.wavelengths_um)
    freqs_hz = [float(value) for value in cfg.freqs_hz]
    cell_um = [cfg.design_lx + 2 * cfg.stub_len + 3.0, cfg.design_ly + 8.0, 2.8]
    x_source = -cfg.design_lx / 2 - 1.0
    x_monitor = cfg.design_lx / 2 + 1.0
    x_input_monitor = -cfg.design_lx / 2 - 0.7
    freq0 = sum(1.0 / value for value in wavelengths) / len(wavelengths)

    out_dir.mkdir(parents=True, exist_ok=True)
    density_path = out_dir / "optimized_density.npz"
    np.savez(density_path, density=density)

    setup = {
        "schema": "pta.meep.31lane_setup.v1",
        "submitted": False,
        "gds": str(gds_path.relative_to(ROOT)),
        "gds_sha256": hashlib.sha256(gds_path.read_bytes()).hexdigest(),
        "density": {
            "path": str(density_path.relative_to(ROOT)),
            "shape": list(density.shape),
            "min": float(density.min()),
            "max": float(density.max()),
            "source": "pta.t3d.design_initial_density",
            "matches_gds": True,
            "freeform_polygons_matched": len(expected_keys),
            "stub_polygons": stub_count,
            "gds_sin_polygons": len(sin_polygons),
        },
        "cell": {
            "name": cell.name,
            "sin_polygons": len(sin_polygons),
            "tfln_polygons": len(tfln_polygons),
            "bounds_um": [x_min, x_max, y_min, y_max],
            "layers": [list(sin_layer), list(tfln_layer)],
        },
        "stack": {
            "t_sin_um": cfg.t_sin,
            "t_sio2_gap_um": cfg.t_gap,
            "t_tfln_um": cfg.t_tfln,
            "n_sio2": cfg.n_sio2,
            "n_sin": cfg.n_sin,
            "n_tfln_o": cfg.n_tfln_o,
            "n_tfln_e": cfg.n_tfln_e,
        },
        "simulation": {
            "cell_um": cell_um,
            "design_region_um": [cfg.design_lx, cfg.design_ly, cfg.t_sin],
            "port_pitch_um": cfg.port_pitch,
            "port_y_um": [cfg.port_y(index) for index in range(cfg.N)],
            "wavelengths_um": wavelengths,
            "freqs_hz": freqs_hz,
            "source_center_frequency_meep": freq0,
            "source_fwidth_fraction": 0.15,
            "periods": 500.0,
            "pml_um": 0.6,
            "source_x_um": x_source,
            "input_monitor_x_um": x_input_monitor,
            "output_monitor_x_um": x_monitor,
            "monitor_width_um": 2.0,
            "monitor_height_um": cfg.t_sin + 1.5,
            "source_width_um": 2.5,
            "output_names": [f"out_{index}" for index in range(cfg.N)],
            "input_names": [f"in_{index}" for index in range(cfg.N)],
            "normalization": "divide each output mode amplitude by the input monitor at the same line",
        },
        "geometry": {
            "sin_core_polygons": sin_polygons,
            "tfln_slab_polygons": tfln_polygons,
        },
        "geometry_checks": {
            "object_count": len(sin_polygons) + len(tfln_polygons),
            "bounds_um": {
                "x_um": [x_min, x_max],
                "y_um": [y_min, y_max],
            },
            "all_polygons_have_3_points": True,
        },
        "forward_tasks": [
            {
                "name": f"verify_in{index}",
                "input": index,
                "source_center_um": [x_source, cfg.port_y(index), 0.0],
                "outputs": [
                    {"name": f"out_{out}", "center_um": [x_monitor, cfg.port_y(out), 0.0]}
                    for out in range(cfg.N)
                ],
            }
            for index in range(cfg.N)
        ],
        "resource_limits": _limits(cell_um, 39128760),
        "run_commands": {
            "import_em": (
                "PYTHONPATH=src python -m pta import-em --config configs/pta_31lane.yaml "
                "--density artifacts/meep_31lane/optimized_density.npz "
                "--monitors artifacts/meep_31lane/monitors"
            ),
            "dry_run": (
                "MAMBA_ROOT_PREFIX=$HOME/.mamba micromamba run -n meep "
                "python scripts/verify_meep_31lane.py --resolution 10"
            ),
            "run_one_input": (
                "MAMBA_ROOT_PREFIX=$HOME/.mamba micromamba run -n meep "
                "python scripts/verify_meep_31lane.py --resolution 10 --input 0 --run"
            ),
            "run_all_inputs": (
                "MAMBA_ROOT_PREFIX=$HOME/.mamba micromamba run -n meep "
                "python scripts/verify_meep_31lane.py --resolution 10 --all-inputs --run"
            ),
        },
    }

    geometry_path = out_dir / "meep_31lane_geometry.json"
    setup_path = out_dir / "meep_31lane_setup.json"
    geometry_path.write_text(json.dumps(setup["geometry"], separators=(",", ":")), encoding="utf-8")
    setup_path.write_text(json.dumps(setup, indent=2) + "\n", encoding="utf-8")
    print(f"geometry: {geometry_path} ({len(sin_polygons)} SiN polygons, {len(tfln_polygons)} TFLN polygons)")
    print(
        f"density: {density_path} shape {density.shape}, "
        f"{len(expected_keys)} freeform polygons match the GDS"
    )
    print(f"setup: {setup_path}")
    print("tasks: %d forward input runs, each with %d outputs x %d lines" % (cfg.N, cfg.N, cfg.K))
    for row in setup["resource_limits"]["resolution_estimates"]:
        print(
            f"  {row['name']}: {row['grid_cells']} cells, ~{row['memory_gb_est']:.2f} GB, "
            f"{row['solve_min_serial_est']} min serial per task, fits WSL: {row['fits_wsl_memory']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
