"""Run one Meep 3D WDM mux ring case and fit its drop resonance.

The geometry comes from ``artifacts/tidy3d_mux/tidy3d_mux_setup.json``:
one add-drop ring with its two straight buses.  The source launches the
fundamental mode on the drop (lower) bus.  Three broadband mode monitors record
the launched wave and the drop wave at both ends of the upper bus.  Meep's
coefficient index 0 is the +x mode and index 1 is the -x mode, so the left drop
monitor uses index 1 and the right drop monitor uses index 0.  The outgoing drop
amplitudes are divided by the launched amplitude, and a Lorentzian is fitted to
the drop power only inside a narrow local window around the target line to report
the resonance wavelength, detuning from the target comb line and Q.

This is a trial script only.  It does not modify the mux import path or any
existing Tidy3D artifacts.

Example (on EC2, with the Meep environment):
    mpirun -np 16 python scripts/run_meep_mux_ring.py --ring 0 --resolution 16
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import curve_fit

try:
    import meep as mp
except ImportError:  # pragma: no cover - depends on the host
    mp = None

try:
    import resource
except ImportError:  # Windows dry runs do not have resource
    resource = None

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SETUP = ROOT / "artifacts" / "tidy3d_mux" / "tidy3d_mux_setup.json"
DEFAULT_OUT = ROOT / "artifacts" / "meep_mux"

# Local cell: enough room for the ring and both buses, with a small buffer
# outside the PML.  The Tidy3D cell is 46 x 33 x 2.8 um with longer straight
# waveguide sections; the ring response is local.
CELL_UM = (34.0, 30.0, 2.8)
PML_UM = 0.6
WG_LENGTH_UM = CELL_UM[0]
SOURCE_X_UM = -15.0
REF_X_UM = -13.7
MONITOR_X_UM = 15.0
MONITOR_WIDTH_UM = 2.0
MONITOR_HEIGHT_UM = 1.5
SOURCE_FWIDTH_FRACTION = 0.05
DEFAULT_BAND_NM = 2.0
DEFAULT_FIT_WINDOW_NM = 1.0
DEFAULT_FREQ_POINTS = 401
DEFAULT_TOLERANCE_PM = 20.0


def _require_meep() -> None:
    if mp is None:
        raise SystemExit(
            "meep is not importable. Run this in the EC2 Meep environment."
        )


def load_ring(setup_path: Path, ring: int) -> tuple[dict[str, Any], dict[str, Any]]:
    setup = json.loads(setup_path.read_text(encoding="utf-8"))
    rings = setup.get("rings", [])
    if not 0 <= ring < len(rings):
        raise SystemExit(f"ring {ring} is outside 0..{len(rings) - 1}")
    return setup, rings[ring]


def _frequency_grid(target_nm: float, band_nm: float, nfreq: int) -> tuple[np.ndarray, float, float]:
    # Meep's add_mode_monitor takes a uniform frequency grid from fcen-df/2 to
    # fcen+df/2.  Build the same grid here, then convert its points to nm.
    f_low = 1000.0 / (target_nm + band_nm)
    f_high = 1000.0 / (target_nm - band_nm)
    freqs = np.linspace(f_low, f_high, nfreq)
    fcen = 0.5 * (f_low + f_high)
    df = f_high - f_low
    return freqs, fcen, df


def build_simulation(setup: dict[str, Any], ring: dict[str, Any], resolution: float, band_nm: float, nfreq: int):
    _require_meep()
    cfg_wl = float(ring["target_wavelength_nm"])
    radius = float(ring["radius_um"])
    width = float(setup["ring_width_um"])
    gap = float(setup["ring_gap_um"])
    t_sin = 0.300
    n_sio2 = 1.444
    n_sin = 1.980
    y_side = radius + gap + width
    y_launch = -y_side
    y_other = y_side

    sio2 = mp.Medium(index=n_sio2)
    sin = mp.Medium(index=n_sin)

    # Later objects take precedence in Meep, so the inner cylinder cuts the
    # SiO2 hole out of the SiN annulus.
    geometry = [
        mp.Cylinder(center=mp.Vector3(0, 0, 0), radius=radius + width / 2, height=t_sin, material=sin),
        mp.Cylinder(center=mp.Vector3(0, 0, 0), radius=radius - width / 2, height=t_sin, material=sio2),
        mp.Block(center=mp.Vector3(0, y_side, 0), size=mp.Vector3(WG_LENGTH_UM, width, t_sin), material=sin),
        mp.Block(center=mp.Vector3(0, -y_side, 0), size=mp.Vector3(WG_LENGTH_UM, width, t_sin), material=sin),
    ]

    freqs, fcen, df = _frequency_grid(cfg_wl, band_nm, nfreq)
    source = mp.EigenModeSource(
        src=mp.GaussianSource(frequency=fcen, fwidth=SOURCE_FWIDTH_FRACTION * fcen),
        center=mp.Vector3(SOURCE_X_UM, y_launch, 0.0),
        size=mp.Vector3(0.0, MONITOR_WIDTH_UM, MONITOR_HEIGHT_UM),
        direction=mp.X,
        eig_band=1,
        eig_match_freq=True,
    )
    sim = mp.Simulation(
        cell_size=mp.Vector3(*CELL_UM),
        geometry=geometry,
        sources=[source],
        default_material=sio2,
        boundary_layers=[mp.PML(PML_UM)],
        resolution=resolution,
        dimensions=3,
        force_complex_fields=False,
    )

    regions = {
        "reference": (REF_X_UM, y_launch),
        "drop_left": (REF_X_UM, y_other),
        "drop_right": (MONITOR_X_UM, y_other),
    }
    monitors = {}
    for name, (x, y) in regions.items():
        monitors[name] = sim.add_mode_monitor(
            fcen,
            df,
            nfreq,
            mp.ModeRegion(
                center=mp.Vector3(x, y, 0.0),
                size=mp.Vector3(0.0, MONITOR_WIDTH_UM, MONITOR_HEIGHT_UM),
            ),
            yee_grid=False,
        )
    return sim, monitors, freqs, fcen


def _lorentzian_power(wavelength_nm, centre_nm, fwhm_nm, peak, baseline):
    offset = 2.0 * (wavelength_nm - centre_nm) / fwhm_nm
    return baseline + peak / (1.0 + offset * offset)


def fit_resonance(
    wavelength_nm: np.ndarray,
    power: np.ndarray,
    target_nm: float,
    design_q: float,
    fit_window_nm: float = DEFAULT_FIT_WINDOW_NM,
) -> dict[str, Any]:
    all_w = np.asarray(wavelength_nm, dtype=float)
    all_p = np.asarray(power, dtype=float)
    mask = np.abs(all_w - target_nm) <= fit_window_nm
    w = all_w[mask]
    p = all_p[mask]
    if w.size < 5:
        return {
            "fit_ok": False,
            "fit_error": f"only {w.size} points in +/-{fit_window_nm:g} nm fit window",
        }
    peak_index = int(np.argmax(p))
    if peak_index in (0, w.size - 1):
        return {"fit_ok": False, "fit_error": "peak is at the fit-window edge"}
    peak_guess = float(p[peak_index])
    baseline_guess = float(np.min(p))
    centre_guess = float(w[peak_index])
    nominal_fwhm_nm = max(target_nm / design_q, 1e-4)
    width = float(w.max() - w.min())
    lower = [float(w.min()), 1e-6, 0.0, -0.1]
    upper = [float(w.max()), 2.0 * width, max(1.1, 2.0 * peak_guess), max(1.1, peak_guess)]
    best = None
    for scale in (0.25, 0.5, 1.0, 2.0, 4.0):
        p0 = [
            centre_guess,
            min(max(nominal_fwhm_nm * scale, 1e-4), 0.5 * width),
            max(peak_guess - baseline_guess, 1e-6),
            max(baseline_guess, 0.0),
        ]
        try:
            params, _ = curve_fit(
                _lorentzian_power,
                w,
                p,
                p0=p0,
                bounds=(lower, upper),
                maxfev=20000,
            )
        except (RuntimeError, ValueError):
            continue
        residual = float(np.sum((p - _lorentzian_power(w, *params)) ** 2))
        if best is None or residual < best[0]:
            best = (residual, params)
    if best is None:
        return {"fit_ok": False, "fit_error": "Lorentzian fit did not converge"}
    residual, params = best
    centre_nm, fwhm_nm, peak, baseline = (float(value) for value in params)
    if not np.all(np.isfinite(params)) or fwhm_nm <= 0.0:
        return {"fit_ok": False, "fit_error": "fit produced non-finite values or zero width"}
    if peak <= 0.0:
        return {"fit_ok": False, "fit_error": "fit has no peak inside the band"}
    if fwhm_nm >= width:
        return {"fit_ok": False, "fit_error": "peak is too broad for the fit window"}
    step_nm = float(np.mean(np.diff(w))) if w.size > 1 else 0.0
    edge_margin = max(fwhm_nm, step_nm)
    if centre_nm <= float(w.min()) + edge_margin or centre_nm >= float(w.max()) - edge_margin:
        return {
            "fit_ok": False,
            "fit_error": "fit peak is cut off by the fit-window edge",
        }
    return {
        "fit_ok": True,
        "fitted_wavelength_nm": centre_nm,
        "fwhm_pm": fwhm_nm * 1e3,
        "q": centre_nm / fwhm_nm,
        "detuning_pm": (centre_nm - target_nm) * 1e3,
        "peak_power": peak + baseline,
        "baseline_power": baseline,
        "peak_height": peak,
        "fit_rms": float(np.sqrt(residual / w.size)),
        "fit_points": int(w.size),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", type=Path, default=DEFAULT_SETUP)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--ring", type=int, default=0)
    parser.add_argument("--resolution", type=float, default=16.0, help="pixels per um")
    parser.add_argument("--lifetimes", type=float, default=10.0, help="run time in ring photon lifetimes")
    parser.add_argument("--band-nm", type=float, default=DEFAULT_BAND_NM, help="half-width of monitor band")
    parser.add_argument(
        "--fit-window-nm",
        type=float,
        default=DEFAULT_FIT_WINDOW_NM,
        help="half-width of local fit window around the target line",
    )
    parser.add_argument("--nfreq", type=int, default=DEFAULT_FREQ_POINTS)
    parser.add_argument("--run", action="store_true", help="run the solve; default is a dry run")
    args = parser.parse_args(argv)

    if args.fit_window_nm <= 0.0:
        parser.error("--fit-window-nm must be positive")
    if args.fit_window_nm > args.band_nm:
        parser.error("--fit-window-nm must not exceed --band-nm")

    setup, ring = load_ring(args.setup, args.ring)
    target_nm = float(ring["target_wavelength_nm"])
    design_q = float(setup["ring_q"])
    args.out.mkdir(parents=True, exist_ok=True)

    if not args.run:
        print(
            f"dry-run: ring {args.ring} | target {target_nm:g} nm | radius {ring['radius_um']:.6f} um "
            f"| resolution {args.resolution:g} px/um | lifetimes {args.lifetimes:g} | "
            f"band +/-{args.band_nm:g} nm ({args.nfreq} points) | fit +/-{args.fit_window_nm:g} nm "
            f"| cell {CELL_UM} um | no solve run",
            flush=True,
        )
        return 0

    sim, monitors, freqs, fcen = build_simulation(setup, ring, args.resolution, args.band_nm, args.nfreq)
    tau_meep = design_q / (2.0 * np.pi * fcen)
    run_time = args.lifetimes * tau_meep
    started = time.time()
    sim.init_sim()
    sim.run(until=run_time)
    elapsed = time.time() - started

    # Read forward (+x) and backward (-x) mode coefficients at all monitors.
    coeffs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, mon in monitors.items():
        alpha = np.asarray(
            sim.get_eigenmode_coefficients(mon, [1], direction=mp.X).alpha
        )
        coeffs[name] = (alpha[0, :, 0], alpha[0, :, 1])

    ref_fwd = coeffs["reference"][0]
    if not np.all(np.isfinite(ref_fwd)) or float(np.max(np.abs(ref_fwd))) <= 0.0:
        raise SystemExit("reference mode monitor has no finite incident amplitude")
    wavelength_nm = 1000.0 / np.asarray(freqs, dtype=float)
    order = np.argsort(wavelength_nm)
    wavelength_nm = wavelength_nm[order]

    def normalized(pair: tuple[np.ndarray, np.ndarray], direction: int) -> np.ndarray:
        amp = pair[direction]
        if not np.all(np.isfinite(amp)):
            raise SystemExit("mode monitor contains a non-finite amplitude")
        return np.abs(amp / ref_fwd) ** 2

    drop_left = normalized(coeffs["drop_left"], 1)[order]  # -x on upper bus
    drop_right = normalized(coeffs["drop_right"], 0)[order]  # +x on upper bus

    fit_left = fit_resonance(wavelength_nm, drop_left, target_nm, design_q, args.fit_window_nm)
    fit_right = fit_resonance(wavelength_nm, drop_right, target_nm, design_q, args.fit_window_nm)
    # Pick the port with the larger fitted peak height, not the larger raw
    # level, so a baseline or noise floor cannot select the wrong port.
    def _peak_height(fit: dict[str, Any]) -> float:
        return float(fit.get("peak_height", float("-inf"))) if fit.get("fit_ok") else float("-inf")

    max_left = float(np.max(drop_left))
    max_right = float(np.max(drop_right))
    if _peak_height(fit_left) >= _peak_height(fit_right):
        chosen_name, chosen_fit = "drop_left", fit_left
    else:
        chosen_name, chosen_fit = "drop_right", fit_right

    if chosen_fit.get("fit_ok"):
        detuning_pm = float(chosen_fit["detuning_pm"])
        accepted = abs(detuning_pm) <= DEFAULT_TOLERANCE_PM
    else:
        detuning_pm = None
        accepted = False

    npz_path = args.out / f"ring{args.ring}_drop_trial.npz"
    np.savez(
        npz_path,
        wavelength_nm=wavelength_nm,
        drop_left_power=drop_left,
        drop_right_power=drop_right,
    )

    maxrss_kb = (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource is not None else 0
    )
    report = {
        "schema": "pta.meep.mux_ring_trial.v1",
        "setup": str(args.setup),
        "ring": args.ring,
        "target_nm": target_nm,
        "radius_um": float(ring["radius_um"]),
        "resolution_px_per_um": args.resolution,
        "cell_um": list(CELL_UM),
        "grid_cells": int(round(CELL_UM[0] * args.resolution) * round(CELL_UM[1] * args.resolution) * round(CELL_UM[2] * args.resolution)),
        "lifetimes": args.lifetimes,
        "tau_meep": tau_meep,
        "run_time_meep": run_time,
        "elapsed_s": elapsed,
        "rank_maxrss_mb": maxrss_kb / 1024.0,
        "monitor_band_nm": args.band_nm,
        "fit_window_nm": args.fit_window_nm,
        "nfreq": args.nfreq,
        "drop_port": chosen_name,
        "max_drop_left_power": max_left,
        "max_drop_right_power": max_right,
        "fit_left": fit_left,
        "fit_right": fit_right,
        "fit": chosen_fit,
        "detuning_pm": detuning_pm,
        "tolerance_pm": DEFAULT_TOLERANCE_PM,
        "accepted": bool(accepted),
        "npz": str(npz_path),
    }
    report_path = args.out / f"ring{args.ring}_meep_trial.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"ring {args.ring} Meep trial: {npz_path}")
    print(f"elapsed_s={elapsed:.1f} rank_maxrss_mb={maxrss_kb / 1024.0:.1f} cells={report['grid_cells']}")
    print(
        f"drop port={chosen_name} max_left={max_left:.4g} max_right={max_right:.4g} "
        f"fit_ok={chosen_fit.get('fit_ok')} detuning_pm={detuning_pm} accepted={accepted}"
    )
    print(f"report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
