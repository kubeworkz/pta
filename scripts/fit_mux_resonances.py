"""Fit the WDM mux ring resonances from the EC2 Tidy3D results.

Each ring's drop-launch result, ``ring{k}_drop.hdf5``, holds a dense mode-monitor
band around its comb line.  The script reads ``other_right`` from that file,
fits a Lorentzian to the drop power around the ring's target line, and reports:

- the fitted resonance wavelength and its offset from the target line;
- the fitted full width at half maximum (FWHM) and Q = wavelength / FWHM;
- whether the offset is inside the 20 pm acceptance limit.

Run it with the workspace virtual environment::

    .venv/Scripts/python.exe scripts/fit_mux_resonances.py

The script exits with code 1 if any ring fit fails or misses the acceptance
limit.  It writes ``artifacts/tidy3d_mux/mux_resonance_fit.json`` by default.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pta.config import load_config  # noqa: E402

DEFAULT_MUX_DIR = ROOT / "incoming" / "ec2" / "mux"
DEFAULT_OUT = ROOT / "artifacts" / "tidy3d_mux" / "mux_resonance_fit.json"
DEFAULT_TOLERANCE_PM = 20.0
DEFAULT_BAND_NM = 1.0
SPEED_OF_LIGHT_M_S = 299792458.0
MONITOR_NAME = "other_right"


def _lorentzian_power(wavelength_nm, centre_nm, fwhm_nm, peak, baseline):
    """Power transmission of a Lorentzian drop resonance."""
    offset = 2.0 * (wavelength_nm - centre_nm) / fwhm_nm
    return baseline + peak / (1.0 + offset * offset)


def load_drop_power(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read ``other_right`` from one SimulationData file as wavelength and power."""
    import tidy3d as td

    if not path.is_file():
        raise SystemExit(f"mux drop result not found: {path}")
    try:
        sim_data = td.SimulationData.from_file(path, monitor_names=[MONITOR_NAME])
    except Exception as exc:
        raise SystemExit(f"cannot read SimulationData {path}: {exc}") from exc
    try:
        monitor_data = sim_data[MONITOR_NAME]
    except Exception as exc:
        available = [
            monitor.name
            for monitor in getattr(
                getattr(sim_data, "simulation", None), "monitors", ()
            )
            or ()
        ]
        raise SystemExit(
            f"{path} has no monitor {MONITOR_NAME!r} (available: {available})"
        ) from exc

    amps = monitor_data.amps
    if "direction" in amps.dims:
        directions = [str(value) for value in amps.coords["direction"].values]
        if "+" not in directions:
            raise SystemExit(f"{path} monitor has directions {directions}, expected '+'")
        amps = amps.sel(direction="+")
    if "mode_index" in amps.dims:
        modes = [int(value) for value in amps.coords["mode_index"].values]
        if 0 not in modes:
            raise SystemExit(f"{path} monitor has no fundamental mode")
        amps = amps.sel(mode_index=0)
    if set(amps.dims) != {"f"}:
        raise SystemExit(
            f"{path} monitor amplitudes have dimensions {tuple(amps.dims)}, "
            "expected (f,) after selecting direction and mode 0"
        )
    freqs = np.asarray(amps.coords["f"].values, dtype=float)
    values = np.asarray(amps.values, dtype=complex)
    if freqs.size < 5:
        raise SystemExit(f"{path} monitor has too few frequency samples ({freqs.size})")
    if not np.all(np.isfinite(values)):
        raise SystemExit(f"{path} monitor contains non-finite amplitudes")
    wavelength_nm = SPEED_OF_LIGHT_M_S / freqs * 1e9
    power = np.abs(values) ** 2
    order = np.argsort(wavelength_nm)
    return wavelength_nm[order], power[order]


def fit_ring_resonance(
    wavelength_nm: np.ndarray,
    power: np.ndarray,
    *,
    target_nm: float,
    design_q: float,
    band_nm: float,
) -> dict[str, Any]:
    """Fit one Lorentzian drop peak near ``target_nm`` and return its numbers."""
    mask = np.abs(wavelength_nm - target_nm) <= band_nm
    w = wavelength_nm[mask]
    p = power[mask]
    if w.size < 5:
        raise SystemExit(
            f"ring target {target_nm:.3f} nm: only {w.size} monitor points inside "
            f"+/-{band_nm:g} nm; cannot fit"
        )

    peak_guess = float(np.max(p))
    baseline_guess = float(np.min(p))
    centre_guess = float(w[int(np.argmax(p))])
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
        raise SystemExit(f"ring target {target_nm:.3f} nm: Lorentzian fit did not converge")

    residual, params = best
    centre_nm, fwhm_nm, peak, baseline = (float(value) for value in params)
    if fwhm_nm <= 0.0 or not np.all(np.isfinite(params)):
        raise SystemExit(f"ring target {target_nm:.3f} nm: fit produced non-finite values")
    detuning_pm = (centre_nm - target_nm) * 1e3
    q = centre_nm / fwhm_nm
    rms = float(np.sqrt(residual / w.size))
    return {
        "fitted_wavelength_nm": centre_nm,
        "fwhm_pm": fwhm_nm * 1e3,
        "q": q,
        "detuning_pm": detuning_pm,
        "peak_power": peak + baseline,
        "baseline_power": baseline,
        "fit_points": int(w.size),
        "fit_rms": rms,
        "fit_ok": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mux-dir", type=Path, default=DEFAULT_MUX_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--tolerance-pm",
        type=float,
        default=DEFAULT_TOLERANCE_PM,
        help="acceptance limit on |fitted - target| in pm (default: 20)",
    )
    parser.add_argument(
        "--band-nm",
        type=float,
        default=DEFAULT_BAND_NM,
        help="half-width of the fitting window around each target line (default: 1.0)",
    )
    args = parser.parse_args(argv)

    cfg = load_config(ROOT / "configs" / "pta.yaml")
    tolerance_nm = args.tolerance_pm * 1e-3
    rings = []
    all_passed = True
    for ring in range(cfg.K):
        target_nm = float(cfg.wavelengths_um[ring]) * 1e3
        path = args.mux_dir / f"ring{ring}_drop.hdf5"
        wavelength_nm, power = load_drop_power(path)
        fit = fit_ring_resonance(
            wavelength_nm,
            power,
            target_nm=target_nm,
            design_q=float(cfg.ring_q),
            band_nm=args.band_nm,
        )
        accepted = abs(fit["detuning_pm"]) <= args.tolerance_pm
        all_passed = all_passed and accepted
        rings.append(
            {
                "ring": ring,
                "file": str(path),
                "target_nm": target_nm,
                "accepted": bool(accepted),
                **fit,
            }
        )

    report = {
        "schema": "pta.tidy3d.mux_resonance_fit.v1",
        "mux_dir": str(args.mux_dir),
        "monitor": MONITOR_NAME,
        "fit_band_nm": args.band_nm,
        "tolerance_pm": args.tolerance_pm,
        "tolerance_nm": tolerance_nm,
        "design_q": float(cfg.ring_q),
        "design_fwhm_pm": float(np.mean(cfg.wavelengths_um) * 1e3 / cfg.ring_q * 1e3),
        "all_passed": bool(all_passed),
        "rings": rings,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"fit band: +/-{args.band_nm:g} nm; acceptance: +/-{args.tolerance_pm:g} pm")
    print(
        "ring | target (nm) | fitted (nm) | detuning (pm) | FWHM (pm) | Q      | status"
    )
    for entry in rings:
        status = "PASS" if entry["accepted"] else "FAIL"
        print(
            f"{entry['ring']:4d} | {entry['target_nm']:11.3f} | "
            f"{entry['fitted_wavelength_nm']:11.4f} | "
            f"{entry['detuning_pm']:+12.2f} | {entry['fwhm_pm']:9.2f} | "
            f"{entry['q']:6.0f} | {status}"
        )
    print(f"report: {args.out}")
    print(f"acceptance: {'PASS' if all_passed else 'FAIL'}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
