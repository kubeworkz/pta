"""Compare two Meep 31-lane resolution archives and apply the acceptance rule.

Reads ``verify_in{input}.npz`` from the coarse and fine folders (default: 30 and
40 px/um), prints the lane metrics, changes and a pass/fail verdict per input.
It only prints: it does not change any report or ``convergence_summary.md``.

Each archive must store scalar ``resolution`` and ``periods`` metadata. An input
is rejected when that metadata is missing, the resolution does not match the
expected coarse or fine resolution, or the period counts differ.

Metrics (0-based lane indices):
- Peak lane: lane with the largest mean |amplitude| over the 3 lines.
- Second lane: second largest |amplitude| on each line.
- Peak strength: mean over the 3 lines of |amplitude| at the peak lane.
- Lane ratio: second lane |amplitude| / peak lane |amplitude| on each line.
- Mean lane ratio: mean of the 3 line ratios.
- Correlation: mean over the 3 lines of the Pearson correlation of the lane
  amplitudes (absolute value) against the coarse resolution.

Acceptance rule for the coarse to fine change:
- Peak strength: within +/-20%.
- Mean lane ratio: within +/-15%.
- Lane order: no change, unless the swapped lane ratio at the coarse resolution
  is within 0.05 of the old lane (a near tie). A near tie does not count as a flip.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = ROOT / "artifacts" / "meep_31lane"
DEFAULT_INPUTS = (2, 3, 11, 12, 16, 19, 23)

STRENGTH_LIMIT = 0.20
RATIO_LIMIT = 0.15
TIE_GAP = 0.05


def _load_scalar_metadata(data, key: str, path: Path) -> float | None:
    if key not in data:
        return None
    value = np.asarray(data[key])
    if value.shape != ():
        raise SystemExit(f"{path}: {key} must be a scalar, got shape {value.shape}")
    try:
        scalar = float(value)
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"{path}: {key} is not a number") from exc
    if not np.isfinite(scalar):
        raise SystemExit(f"{path}: {key} is not finite")
    return scalar


def load_archive(directory: Path, input_index: int) -> dict | None:
    path = directory / f"verify_in{input_index}.npz"
    if not path.exists():
        return None
    with np.load(path) as data:
        amplitudes = np.asarray(data["amplitudes"], dtype=complex)
        resolution = _load_scalar_metadata(data, "resolution", path)
        periods = _load_scalar_metadata(data, "periods", path)
    if amplitudes.ndim != 2 or amplitudes.shape[0] != 3 or amplitudes.shape[1] < 2:
        raise SystemExit(f"{path}: expected shape (3, lanes), got {amplitudes.shape}")
    if not np.isfinite(amplitudes).all():
        raise SystemExit(f"{path}: archive has non-finite values")
    return {
        "amplitudes": amplitudes,
        "resolution": resolution,
        "periods": periods,
    }


def metadata_problems(
    coarse: dict,
    fine: dict,
    coarse_resolution: float,
    fine_resolution: float,
) -> list[str]:
    problems = []
    for label, archive, expected_resolution in (
        ("coarse", coarse, coarse_resolution),
        ("fine", fine, fine_resolution),
    ):
        resolution = archive["resolution"]
        periods = archive["periods"]
        if resolution is None:
            problems.append(f"{label} archive has no resolution")
        elif not np.isclose(resolution, expected_resolution, rtol=0.0, atol=1e-9):
            problems.append(
                f"{label} resolution {resolution:g} does not match expected "
                f"{expected_resolution:g} px/um"
            )
        if periods is None:
            problems.append(f"{label} archive has no periods")
        elif periods <= 0.0:
            problems.append(f"{label} periods {periods:g} is not positive")

    if coarse["periods"] is not None and fine["periods"] is not None:
        if not np.isclose(coarse["periods"], fine["periods"], rtol=0.0, atol=1e-9):
            problems.append(
                f"period counts differ: coarse {coarse['periods']:g} vs "
                f"fine {fine['periods']:g}"
            )
    return problems


def metrics(amplitudes: np.ndarray) -> dict:
    mag = np.abs(amplitudes)
    mean_lane = mag.mean(axis=0)
    peak_lane = int(np.argmax(mean_lane))
    peak_strength = float(mag[:, peak_lane].mean())

    line_peaks = []
    second_lanes = []
    line_ratios = []
    for line in range(mag.shape[0]):
        order = np.argsort(-mag[line], kind="stable")
        peak = int(order[0])
        second = int(order[1])
        line_peaks.append(peak)
        second_lanes.append(second)
        line_ratios.append(float(mag[line, second] / mag[line, peak]))
    return {
        "peak_lane": peak_lane,
        "line_peaks": line_peaks,
        "second_lanes": second_lanes,
        "mean_ratio": float(np.mean(line_ratios)),
        "peak_strength": peak_strength,
        "mag": mag,
    }


def correlation(coarse: np.ndarray, fine: np.ndarray) -> float:
    coarse_mag = np.abs(coarse)
    fine_mag = np.abs(fine)
    values = [
        float(np.corrcoef(coarse_mag[line], fine_mag[line])[0, 1])
        for line in range(coarse_mag.shape[0])
    ]
    if not np.isfinite(values).all():
        raise SystemExit("correlation is not finite (a line has constant amplitude)")
    return float(np.mean(values))


def compare(coarse: np.ndarray, fine: np.ndarray) -> dict:
    c = metrics(coarse)
    f = metrics(fine)
    strength_change = f["peak_strength"] / c["peak_strength"] - 1.0
    ratio_change = f["mean_ratio"] / c["mean_ratio"] - 1.0
    corr = correlation(coarse, fine)

    failures = []
    if abs(strength_change) > STRENGTH_LIMIT:
        failures.append(
            f"peak strength change {strength_change:+.1%} (limit +/-{STRENGTH_LIMIT:.0%})"
        )
    if abs(ratio_change) > RATIO_LIMIT:
        failures.append(
            f"mean lane ratio change {ratio_change:+.1%} (limit +/-{RATIO_LIMIT:.0%})"
        )

    flips = []
    notes = []
    cmag = c["mag"]
    cmean = cmag.mean(axis=0)
    for line in range(cmag.shape[0]):
        cpeak = c["line_peaks"][line]
        fpeak = f["line_peaks"][line]
        if fpeak != cpeak:
            gap = 1.0 - float(cmag[line, fpeak] / cmag[line, cpeak])
            text = f"line {line} peak lane {cpeak} -> {fpeak} (ratio gap {gap:.4f})"
            if gap > TIE_GAP:
                flips.append(text)
            else:
                notes.append(text + " near tie")
        csecond = c["second_lanes"][line]
        fsecond = f["second_lanes"][line]
        if fsecond != csecond:
            gap = abs(float(cmag[line, csecond] - cmag[line, fsecond]) / cmag[line, cpeak])
            text = f"line {line} second lane {csecond} -> {fsecond} (ratio gap {gap:.4f})"
            if gap > TIE_GAP:
                flips.append(text)
            else:
                notes.append(text + " near tie")

    cmean_peak = c["peak_lane"]
    fmean_peak = f["peak_lane"]
    if fmean_peak != cmean_peak:
        gap = 1.0 - float(cmean[fmean_peak] / cmean[cmean_peak])
        text = f"mean peak lane {cmean_peak} -> {fmean_peak} (ratio gap {gap:.4f})"
        if gap > TIE_GAP:
            flips.append(text)
        else:
            notes.append(text + " near tie")

    failures.extend(flips)
    return {
        "coarse": c,
        "fine": f,
        "strength_change": strength_change,
        "ratio_change": ratio_change,
        "corr": corr,
        "failures": failures,
        "notes": notes,
        "passed": not failures,
    }


def _second_lane_text(second_lanes: list[int]) -> str:
    if len(set(second_lanes)) == 1:
        return str(second_lanes[0])
    return ", ".join(str(lane) for lane in second_lanes)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coarse", type=Path, default=DEFAULT_BASE / "monitors_r30")
    parser.add_argument("--fine", type=Path, default=DEFAULT_BASE / "monitors_r40")
    parser.add_argument("--coarse-label", default="30")
    parser.add_argument("--fine-label", default="40")
    parser.add_argument("--coarse-resolution", type=float, default=30.0)
    parser.add_argument("--fine-resolution", type=float, default=40.0)
    parser.add_argument("--inputs", type=int, nargs="+", default=list(DEFAULT_INPUTS))
    args = parser.parse_args(argv)

    print(
        f"Compare {args.coarse_label} px/um ({args.coarse}) -> "
        f"{args.fine_label} px/um ({args.fine})"
    )
    print(
        f"Expected archive resolutions: coarse {args.coarse_resolution:g} px/um, "
        f"fine {args.fine_resolution:g} px/um; period counts must match"
    )
    print(
        f"Acceptance rule: peak strength +/-{STRENGTH_LIMIT:.0%}, "
        f"mean lane ratio +/-{RATIO_LIMIT:.0%}, lane order unchanged "
        f"(near tie gap <= {TIE_GAP:g} does not count)"
    )
    print()
    print(
        "| Input | Resolution | Peak lane | Second lane | Mean lane ratio "
        "| Peak strength | Strength change | Ratio change | Correlation |"
    )
    print("|---|---|---|---|---|---|---|---|---|")

    passed = []
    failed = []
    missing = []
    rejected = []
    for index in args.inputs:
        coarse = load_archive(args.coarse, index)
        fine = load_archive(args.fine, index)
        if coarse is None:
            print(f"Input {index}: no {args.coarse_label} px/um archive in {args.coarse} (skipped)")
            missing.append(index)
            continue
        if fine is None:
            c = metrics(coarse["amplitudes"])
            print(
                f"| {index} | {args.coarse_label} | {c['peak_lane']} "
                f"| {_second_lane_text(c['second_lanes'])} | {c['mean_ratio']:.4f} "
                f"| {c['peak_strength']:.5f} | | | |"
            )
            print(f"| {index} | {args.fine_label} | missing archive | | | | | | |")
            missing.append(index)
            continue
        problems = metadata_problems(
            coarse,
            fine,
            args.coarse_resolution,
            args.fine_resolution,
        )
        if problems:
            print(f"Input {index}: REJECTED")
            for problem in problems:
                print(f"  reject: {problem}")
            print()
            rejected.append(index)
            continue
        c = metrics(coarse["amplitudes"])
        print(
            f"| {index} | {args.coarse_label} | {c['peak_lane']} "
            f"| {_second_lane_text(c['second_lanes'])} | {c['mean_ratio']:.4f} "
            f"| {c['peak_strength']:.5f} | | | |"
        )
        result = compare(coarse["amplitudes"], fine["amplitudes"])
        f = result["fine"]
        print(
            f"| {index} | {args.fine_label} | {f['peak_lane']} "
            f"| {_second_lane_text(f['second_lanes'])} | {f['mean_ratio']:.4f} "
            f"| {f['peak_strength']:.5f} "
            f"| {result['strength_change']:+.1%} | {result['ratio_change']:+.1%} "
            f"| {result['corr']:.4f} |"
        )

        verdict = "PASS" if result["passed"] else "FAIL"
        print()
        print(
            f"Input {index}: {verdict} "
            f"(peak lane {c['peak_lane']} -> {f['peak_lane']}, "
            f"second lane {_second_lane_text(c['second_lanes'])} -> "
            f"{_second_lane_text(f['second_lanes'])}, "
            f"strength {result['strength_change']:+.1%}, "
            f"mean ratio {result['ratio_change']:+.1%}, "
            f"correlation {result['corr']:.4f})"
        )
        for note in result["notes"]:
            print(f"  note: {note}")
        for failure in result["failures"]:
            print(f"  fail: {failure}")
        (passed if result["passed"] else failed).append(index)
        print()

    print(
        f"Pass: {', '.join(str(i) for i in passed) or 'none'} | "
        f"Fail: {', '.join(str(i) for i in failed) or 'none'} | "
        f"Rejected: {', '.join(str(i) for i in rejected) or 'none'} | "
        f"Missing {args.fine_label} archive: {', '.join(str(i) for i in missing) or 'none'}"
    )
    return 1 if rejected else 0


if __name__ == "__main__":
    raise SystemExit(main())
