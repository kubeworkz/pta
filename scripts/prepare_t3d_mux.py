"""Prepare the Tidy3D setup and local cost estimate for the WDM mux solve.

The drawn mux has K identical rings, so their cold resonances fall at the same
wavelengths.  The comb lines are 5 nm apart.  To place ring k on comb line k,
each ring gets its own small radius offset (keeping the 0.3 um coupling gap by
moving both buses with the ring).  The radius follows from the resonance
condition ``m * lambda = 2 pi R n_eff(lambda)`` for one fixed azimuthal mode
order, with ``n_eff`` from a local Tidy3D mode solve of the SiN strip.

One Tidy3D simulation is built for each ring case and launch port (through bus
left, drop bus left).  Nothing is uploaded and no job is submitted.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import gdstk  # noqa: E402
import numpy as np  # noqa: E402
import tidy3d as td  # noqa: E402
from tidy3d.plugins.mode import ModeSolver  # noqa: E402

from pta import variation  # noqa: E402
from pta.config import load_config  # noqa: E402

CONFIG_PATH = ROOT / "configs" / "pta.yaml"
OUT_DIR = ROOT / "artifacts" / "tidy3d_mux"

# Fit notes for the ring radius offsets in configs/pta.yaml (wide-band Meep
# fits at 16 px/um). The first trials gave ring 0 1544.507 nm at 12.029932 um
# (Q 263.01), ring 1 1549.150 nm at 12.074020 um (Q 261.41), and ring 2
# 1553.836 nm at 12.118145 um (Q 260.59). Fresh trials at the first config radii
# measured the remaining detuning and the wavelength-versus-radius slope; the
# offsets correct each radius onto its comb line. A second ring 1 trial at
# 12.082028 um fitted 1550.022 nm (+22.4 pm); the same 106.2 nm/um slope moved
# the offset by -0.211 nm. Verification trials at the final radii fitted
# 1545.015 nm (+15.3 pm, Q 251.84) for ring 0, 1549.994 nm (-5.6 pm, Q 248.92)
# for ring 1, and 1555.000 nm (+0.3 pm, Q 245.98) for ring 2, all within 20 pm.
# The radii themselves come from cfg.ring_radius_offsets_nm, so setup and
# schematic use the same numbers.
RING_RADIUS_CALIBRATION_META = {
    0: {
        "source": "Meep 16 px/um wide-band ring 0 fit",
        "trial": "artifacts/meep_mux/ring0_r16_band15_fit12",
        "fitted_wavelength_nm": 1544.507100782081,
        "fitted_q": 263.01,
        "fresh_trial": "artifacts/meep_mux/ring0_r16_band15_fit12_config",
        "fresh_fitted_wavelength_nm": 1544.9152678654316,
        "fresh_fitted_q": 251.43,
        "verification_trial": "artifacts/meep_mux/ring0_r16_band15_fit12_corrected",
        "verification_fitted_wavelength_nm": 1545.015270998682,
        "verification_fitted_q": 251.84,
        "verification_detuning_pm": 15.270998681899073,
        "verification_tolerance_pm": 20.0,
        "verification_accepted": True,
        "slope_nm_per_um": 106.3179494136745,
        "target_wavelength_nm": 1545.0,
        "mode_order": 81,
    },
    1: {
        "source": "Meep 16 px/um wide-band ring 1 fit",
        "trial": "artifacts/meep_mux/ring1_r16_band15_fit12",
        "fitted_wavelength_nm": 1549.1496373281043,
        "fitted_q": 261.41,
        "fresh_trial": "artifacts/meep_mux/ring1_r16_band15_fit12_config",
        "fresh_fitted_wavelength_nm": 1549.8528843410027,
        "fresh_fitted_q": 248.37,
        "second_trial": "artifacts/meep_mux/ring1_r16_band15_fit12_corrected",
        "second_fitted_wavelength_nm": 1550.022378955407,
        "second_fitted_q": 249.08,
        "second_radius_shift_nm": -0.21077027394474454,
        "verification_trial": "artifacts/meep_mux/ring1_r16_band15_fit12_corrected2",
        "verification_fitted_wavelength_nm": 1549.9944029575076,
        "verification_fitted_q": 248.92,
        "verification_detuning_pm": -5.597042492354376,
        "verification_tolerance_pm": 20.0,
        "verification_accepted": True,
        "slope_nm_per_um": 106.17700014418399,
        "target_wavelength_nm": 1550.0,
        "mode_order": 81,
    },
    2: {
        "source": "Meep 16 px/um wide-band ring 2 fit",
        "trial": "artifacts/meep_mux/ring2_r16_band15_fit12",
        "fitted_wavelength_nm": 1553.835923195882,
        "fitted_q": 260.59,
        "fresh_trial": "artifacts/meep_mux/ring2_r16_band15_fit12_config",
        "fresh_fitted_wavelength_nm": 1554.7959813934153,
        "fresh_fitted_q": 245.32,
        "verification_trial": "artifacts/meep_mux/ring2_r16_band15_fit12_corrected",
        "verification_fitted_wavelength_nm": 1555.000314132448,
        "verification_fitted_q": 245.98,
        "verification_detuning_pm": 0.3141324480111507,
        "verification_tolerance_pm": 20.0,
        "verification_accepted": True,
        "slope_nm_per_um": 105.75111201277277,
        "target_wavelength_nm": 1555.0,
        "mode_order": 81,
    },
}

# Measured 31-lane core verification task (same reference as
# prepare_t3d_31lane.py): 410,801,490 grid cells, run time 500/freq0 at the
# comb centre, 6.47154 credits.
REFERENCE_CREDITS = 6.47154
REFERENCE_CELLS = 410_801_490

# Local cell half-length: the drawn straight waveguides around every ring run
# at least 35 um to the right and 40 um to the left of the ring centre.
X_HALF = 23.0
WAVEGUIDE_HALF = 21.5
MONITOR_X = 21.0
SOURCE_X = -19.5
Y_HALF = 16.5
Z_SIZE = 2.8

# Dense monitor bands: +/-1.0 nm around each comb line, 10 pm step.
BAND_HALF_NM = 1.0
WAVELENGTH_STEP_NM = 0.01

# Number of ring photon lifetimes the run must last for the high-Q ring to
# decay (Q = cfg.ring_q).
RING_LIFETIMES = 10.0


def _mode_neff(cfg) -> np.ndarray:
    """Effective index of the SiN strip at every comb line, from a local mode solve."""
    sio2 = td.Medium(permittivity=cfg.n_sio2**2)
    sin = td.Medium(permittivity=cfg.n_sin**2)
    waveguide = td.Structure(
        geometry=td.Box(center=(0.0, 0.0, 0.0), size=(cfg.wg_width, 30.0, cfg.t_sin)),
        medium=sin,
    )
    sim = td.Simulation(
        center=(0.0, 0.0, 0.0),
        size=(0.0, 6.0, 3.0),
        grid_spec=td.GridSpec.auto(min_steps_per_wvl=40, wavelength=1.55),
        structures=[waveguide],
        medium=sio2,
        boundary_spec=td.BoundarySpec(
            x=td.Boundary.periodic(),
            y=td.Boundary.pml(),
            z=td.Boundary.pml(),
        ),
        run_time=1e-13,
    )
    freqs = [float(value) for value in cfg.freqs_hz]
    solver = ModeSolver(
        simulation=sim,
        plane=td.Box(center=(0.0, 0.0, 0.0), size=(0.0, 6.0, 3.0)),
        mode_spec=td.ModeSpec(num_modes=1),
        freqs=freqs,
        direction="+",
    )
    data = solver.solve()
    neff = np.asarray(data.n_eff, dtype=float).reshape(len(freqs), -1)[:, 0]
    return neff


def _ring_radii(cfg, neff: np.ndarray) -> tuple[int, np.ndarray]:
    """Mode order and radii that put each ring on its comb line.

    Choose the integer mode order closest to the drawn radius (largest absolute
    offset from ``cfg.ring_radius_um`` kept as small as possible).
    """
    wavelengths = np.asarray(cfg.wavelengths_um, dtype=float)
    estimate = 2.0 * math.pi * cfg.ring_radius_um * neff[0] / wavelengths[0]
    candidates = range(max(1, round(estimate) - 2), round(estimate) + 3)
    best: tuple[float, int, np.ndarray] | None = None
    for order in candidates:
        radii = order * wavelengths / (2.0 * math.pi * neff)
        score = float(np.max(np.abs(radii - cfg.ring_radius_um)))
        if best is None or score < best[0]:
            best = (score, order, radii)
    assert best is not None
    return best[1], best[2]


def _ring_gds(cfg, path: Path, radius: float) -> Path:
    """Write one local add-drop ring cell for a given ring radius.

    Both buses move with the radius so the 0.3 um coupling gap stays exact.
    """
    library = gdstk.Library()
    cell = gdstk.Cell("MUX_ADD_DROP")
    layer = cfg.layer("sin_core")
    width = cfg.wg_width
    gap = cfg.drc_min_gap + 0.05
    y_side = radius + gap + width

    outer = gdstk.ellipse((0.0, 0.0), radius + width / 2)
    inner = gdstk.ellipse((0.0, 0.0), radius - width / 2)
    ring = gdstk.boolean(outer, inner, "not", layer=layer[0], datatype=layer[1])
    for polygon in ring:
        cell.add(polygon)
    for sign in (1.0, -1.0):
        cell.add(
            gdstk.rectangle(
                (-WAVEGUIDE_HALF, sign * y_side - width / 2),
                (WAVEGUIDE_HALF, sign * y_side + width / 2),
                layer=layer[0],
                datatype=layer[1],
            )
        )
    library.add(cell)
    path.parent.mkdir(parents=True, exist_ok=True)
    library.write_gds(str(path))
    return path


def _monitor_freqs(cfg) -> np.ndarray:
    """Dense frequencies around each comb line, merged into one sorted array."""
    wavelengths_nm = []
    for centre_nm in np.asarray(cfg.wavelengths_um, dtype=float) * 1e3:
        band = np.arange(
            centre_nm - BAND_HALF_NM,
            centre_nm + BAND_HALF_NM + 0.5 * WAVELENGTH_STEP_NM,
            WAVELENGTH_STEP_NM,
        )
        wavelengths_nm.extend(band.tolist())
    unique_nm = np.unique(np.round(np.asarray(wavelengths_nm), 6))
    return np.sort((299792458.0 / (unique_nm * 1e-9)).astype(float))


def build_simulation(cfg, gds_path: Path, radius: float, launch: str) -> td.Simulation:
    """Build one add-drop simulation with the source on ``launch``.

    ``launch`` is ``"bus"`` (upper bus, through guide) or ``"drop"`` (lower
    bus, the CH_IN_k side of the drawn mux).
    """
    sio2 = td.Medium(permittivity=cfg.n_sio2**2, name="SiO2")
    sin = td.Medium(permittivity=cfg.n_sin**2, name="SiN")
    layer = cfg.layer("sin_core")
    gap = cfg.drc_min_gap + 0.05
    y_side = radius + gap + cfg.wg_width
    y_launch = y_side if launch == "bus" else -y_side
    y_other = -y_side if launch == "bus" else y_side

    library = gdstk.read_gds(str(gds_path))
    cell = next(iter(library.cells))
    geometry = td.Geometry.from_gds(
        gds_cell=cell,
        gds_layer=layer[0],
        gds_dtype=layer[1],
        axis=2,
        slab_bounds=(-cfg.t_sin / 2, cfg.t_sin / 2),
    )
    structure = td.Structure(geometry=geometry, medium=sin, name="SiN")

    freq0 = float(np.mean(cfg.freqs_hz))
    freqs = _monitor_freqs(cfg)
    source = td.ModeSource(
        center=(SOURCE_X, y_launch, 0.0),
        size=(0.0, 2.5, cfg.t_sin + 1.5),
        source_time=td.GaussianPulse(freq0=freq0, fwidth=0.05 * freq0),
        direction="+",
        mode_spec=td.ModeSpec(num_modes=1),
        name="input",
    )
    monitors = [
        td.ModeMonitor(
            center=(MONITOR_X, y_launch, 0.0),
            size=(0.0, 2.5, cfg.t_sin + 1.5),
            freqs=freqs,
            mode_spec=td.ModeSpec(num_modes=1),
            name="launch_right",
        ),
        td.ModeMonitor(
            center=(MONITOR_X, y_other, 0.0),
            size=(0.0, 2.5, cfg.t_sin + 1.5),
            freqs=freqs,
            mode_spec=td.ModeSpec(num_modes=1),
            name="other_right",
        ),
        td.ModeMonitor(
            center=(-MONITOR_X, y_other, 0.0),
            size=(0.0, 2.5, cfg.t_sin + 1.5),
            freqs=freqs,
            mode_spec=td.ModeSpec(num_modes=1),
            name="other_left",
        ),
        td.ModeMonitor(
            center=(-MONITOR_X, y_launch, 0.0),
            size=(0.0, 2.5, cfg.t_sin + 1.5),
            freqs=freqs,
            mode_spec=td.ModeSpec(num_modes=1),
            name="launch_reflection",
        ),
    ]

    tau = cfg.ring_q / (2.0 * math.pi * freq0)
    sim = td.Simulation(
        center=(0.0, 0.0, 0.0),
        size=(2.0 * X_HALF, 2.0 * Y_HALF, Z_SIZE),
        run_time=RING_LIFETIMES * tau,
        grid_spec=td.GridSpec.auto(min_steps_per_wvl=25, wavelength=1.55),
        structures=[structure],
        sources=[source],
        monitors=monitors,
        medium=sio2,
        boundary_spec=td.BoundarySpec.all_sides(boundary=td.PML()),
        plot_length_units="um",
    )
    return sim


def _trim_reach(cfg) -> dict:
    """Heater trim reach in nm at the model and design pi-per-mW efficiencies."""
    centre = len(cfg.wavelengths_um) // 2
    mw_per_nm = float(
        variation.tuning_power_mw(cfg, np.ones(len(cfg.wavelengths_um)))[centre]
    )
    reach_model = float(cfg.trim_budget_mw) / mw_per_nm
    design_mw_per_pi = float(getattr(cfg, "heater_mw_per_pi_design", variation.HEATER_MW_PER_PI * 10.0))
    divisor = design_mw_per_pi / float(variation.HEATER_MW_PER_PI)
    return {
        "budget_mw": float(cfg.trim_budget_mw),
        "mw_per_nm": mw_per_nm,
        "reach_model_nm": reach_model,
        "reach_design_nm": reach_model / divisor,
        "design_mw_per_pi": design_mw_per_pi,
    }


def main() -> int:
    started = time.perf_counter()
    cfg = load_config(CONFIG_PATH)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    spec_dir = OUT_DIR / "tidy3d"
    spec_dir.mkdir(parents=True, exist_ok=True)

    neff = _mode_neff(cfg)
    mode_order, mode_radii = _ring_radii(cfg, neff)
    mode_radii = np.array(mode_radii, dtype=float, copy=True)
    offsets = tuple(float(value) for value in cfg.ring_radius_offsets_nm)
    if len(offsets) == cfg.K:
        radii = np.array(
            [cfg.ring_radius_um + offset * 1e-3 for offset in offsets], dtype=float
        )
    else:
        radii = mode_radii
    freq0 = float(np.mean(cfg.freqs_hz))
    tau = cfg.ring_q / (2.0 * math.pi * freq0)
    run_time = RING_LIFETIMES * tau
    reference_run_time = 500.0 / freq0
    freqs = _monitor_freqs(cfg)
    gap = cfg.drc_min_gap + 0.05

    specs = []
    rings = []
    job_credits = []
    for k in range(cfg.K):
        radius = float(radii[k])
        gds_path = _ring_gds(cfg, OUT_DIR / f"mux_add_drop_k{k}.gds", radius)
        ring_specs = []
        for launch in ("bus", "drop"):
            sim = build_simulation(cfg, gds_path, radius, launch)
            sim.validate_pre_upload()
            cells = math.prod(int(value) for value in sim.grid.num_cells)
            credits = (
                REFERENCE_CREDITS
                * (cells / REFERENCE_CELLS)
                * (run_time / reference_run_time)
            )
            path = spec_dir / f"tidy3d_mux_k{k}_in_{launch}.json"
            path.write_text(sim.model_dump_json(indent=2), encoding="utf-8")
            entry = {
                "ring": k,
                "launch": launch,
                "spec": str(path.relative_to(ROOT)),
                "grid_cells": cells,
                "credits": credits,
                "validated": True,
            }
            specs.append(entry)
            ring_specs.append(entry)
            job_credits.append(credits)
        y_side = radius + gap + cfg.wg_width
        ring_entry = {
            "ring": k,
            "comb_line_um": float(cfg.wavelengths_um[k]),
            "target_wavelength_nm": float(cfg.wavelengths_um[k] * 1e3),
            "mode_order": mode_order,
            "n_eff_mode": float(neff[k]),
            "radius_um": radius,
            "radius_offset_nm": (radius - cfg.ring_radius_um) * 1e3,
            "bus_centers_y_um": [y_side, -y_side],
            "gds": str(gds_path.relative_to(ROOT)),
            "specs": [entry["spec"] for entry in ring_specs],
        }
        if k in RING_RADIUS_CALIBRATION_META and len(offsets) == cfg.K:
            calibration = dict(RING_RADIUS_CALIBRATION_META[k])
            calibration["radius_shift_nm"] = float((radius - mode_radii[k]) * 1e3)
            ring_entry["radius_calibration"] = calibration
        rings.append(ring_entry)

    cost = {
        "schema": "pta.tidy3d.mux_cost_estimate.v2",
        "submitted": False,
        "method": (
            "31-lane core verification cost scaled by Tidy3D grid cell count and run time; "
            "no task uploaded or submitted"
        ),
        "reference": {
            "credits": REFERENCE_CREDITS,
            "grid_cells": REFERENCE_CELLS,
            "run_time_s": reference_run_time,
            "sources": ["artifacts/tidy3d_31lane/tidy3d_cost_estimate.json"],
        },
        "simulation": {
            "domain_um": [2.0 * X_HALF, 2.0 * Y_HALF, Z_SIZE],
            "run_time_s": run_time,
            "photon_lifetime_s": tau,
            "ring_lifetimes": RING_LIFETIMES,
            "time_scale_vs_reference": run_time / reference_run_time,
            "jobs_per_ring": 2,
            "jobs": len(specs),
            "grid_cells_max": max(int(entry["grid_cells"]) for entry in specs),
            "credits_per_job": job_credits[0],
            "credits_total": float(sum(job_credits)),
        },
        "specs": [
            {
                "ring": entry["ring"],
                "launch": entry["launch"],
                "grid_cells": entry["grid_cells"],
                "credits": entry["credits"],
            }
            for entry in specs
        ],
        "notes": [
            "Each ring has its own radius offset and its own pair of launch tasks.",
            "Tidy3D estimates are maximum charges; early shutoff can lower the bill.",
            "The API cost quote was not requested because this script does not upload tasks.",
        ],
    }
    cost_path = OUT_DIR / "tidy3d_mux_cost_estimate.json"
    cost_path.write_text(json.dumps(cost, indent=2) + "\n", encoding="utf-8")

    setup = {
        "schema": "pta.tidy3d.mux_setup.v2",
        "submitted": False,
        "config": str(CONFIG_PATH.relative_to(ROOT)),
        "K": cfg.K,
        "wavelengths_um": list(cfg.wavelengths_um),
        "ring_radius_um": cfg.ring_radius_um,
        "ring_q": cfg.ring_q,
        "ring_width_um": cfg.wg_width,
        "ring_gap_um": gap,
        "local_cell_um": [2.0 * X_HALF, 2.0 * Y_HALF, Z_SIZE],
        "mode_order": mode_order,
        "n_eff_mode": [float(value) for value in neff],
        "rings": rings,
        "launch_ports": ["bus", "drop"],
        "monitor_ports": ["launch_right", "other_right", "other_left", "launch_reflection"],
        "monitor_bands_nm": [
            [float(centre * 1e3 - BAND_HALF_NM), float(centre * 1e3 + BAND_HALF_NM)]
            for centre in cfg.wavelengths_um
        ],
        "monitor_points": len(freqs),
        "specs": specs,
        "cost_estimate": str(cost_path.relative_to(ROOT)),
        "trim_rule": {
            "method": "radius offset per ring at fixed mode order; buses move with the ring",
            "mode_order": mode_order,
            "heater_fine_trim": _trim_reach(cfg),
            "note": (
                "The radius offset is the coarse placement. After the run, fit each "
                "ring resonance; a residual inside the heater reach is trimmed by the "
                "heater, a larger residual moves the ring radius and reruns the case."
            ),
        },
        "acceptance": {
            "drop_loss_db": "from the launched channel port to the bus output, at each line",
            "through_rejection_db": "power left at the through port, relative to the dropped channel",
            "resonance_tolerance_nm": 0.020,
        },
        "elapsed_s": round(time.perf_counter() - started, 2),
    }
    setup_path = OUT_DIR / "tidy3d_mux_setup.json"
    setup_path.write_text(json.dumps(setup, indent=2) + "\n", encoding="utf-8")

    print(f"mode order: {mode_order}; n_eff: {[round(float(v), 6) for v in neff]}")
    for k in range(cfg.K):
        radius = float(radii[k])
        print(
            f"ring {k}: line {cfg.wavelengths_um[k] * 1e3:.0f} nm, "
            f"radius {radius:.6f} um, offset {(radius - cfg.ring_radius_um) * 1e3:+.1f} nm"
        )
    print(f"run time: {run_time:.3e} s ({RING_LIFETIMES:g} lifetimes, tau={tau:.3e} s)")
    print(f"monitor points: {len(freqs)}")
    print(f"specs: {len(specs)} validated")
    print(f"cost per job: {job_credits[0]:.2f} credits; total: {sum(job_credits):.2f}")
    print(f"setup: {setup_path}")
    print(f"cost estimate: {cost_path}")
    print(f"elapsed: {time.perf_counter() - started:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
