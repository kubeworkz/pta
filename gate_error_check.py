#!/usr/bin/env python
"""The signed-MVM gate's error, evaluated in numpy on a stored core.

`pta verify` grades what the receiver reads: the pilot-calibrated balanced-homodyne readout
of the signed MVM. `pta.verify.gate_accounting` is that one implementation -- lane trims, LO
lock, port map, photocurrents and the pilot-weighted readout error -- and this script runs it
on a stored chip S-matrix, with no FDTD solve and no chip build, so a candidate objective can
be graded against the gate it has to pass.

    u_i = sum_j s_ij e^{i(angle W[0,j] - angle s_0j)} x_j
    p_i = s_i0 e^{i(angle W[0,0] - angle s_00)}
    a_i = (W x_k)_i / W[i,0]

    sketch  E_k = || Re(u_i / p_i) - Re(a_i) || / || Re(a_i) ||
    gate    E_k = || f_i (Re(u_i / p_i) - Re(a_i)) || / || f_i Re(a_i) ||

The difference is the norm's weight: every photocurrent carries its output's pilot beat
amplitude ``f_i``, so a strong-pilot output weighs more. Read flat, the same two cores give
19.75/19.12 % instead of the recorded 18.56/21.46 %; with ``f_i`` the two agree to the printed
digits. Either form is invariant to a common scale, to per-row phases and to per-lane phases,
but ``f_i`` makes the norm depend on each row's pilot amplitude ``|s_i0|``, so scaling one row
does move the gate error.

Usage::

    python gate_error_check.py                 # both recorded cores
    python gate_error_check.py --out gate_error.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pta.verify import chip_s_matrix, gate_accounting, gate_error, gate_readout, lane_trim

# The (N, K) input matrix the two recorded verification runs used, one column per comb line.
INPUTS = np.array(
    [
        [-0.20138846156485446, 0.43482935857643223],
        [-0.4383533439279932, -0.8345501640037674],
    ]
)

# (label, core npz directory, chip npz directory) for the two gate lines.
ROWS = (
    ("step 43 overlap", "artifacts_verify_raw", "artifacts_verify_raw"),
    ("step 44 phase", "artifacts_verify_short", "artifacts_verify_short"),
)


def core_gate(core_path: str | Path, inputs: np.ndarray):
    """The same gate on the core transmission alone, ``s_ij = T[k, out i, in j]``.

    A bare core has no LO path, so the pilot weight is its own ``|s_i0|``: the lock supplies
    one common positive factor per line, which the norm divides out.
    """
    data = np.load(Path(core_path), allow_pickle=False)
    weights = np.asarray(data["weights"], dtype=float)
    s_matrix = np.asarray(data["s_matrix"], dtype=complex)
    n = weights.shape[1]
    transmission = s_matrix[:, n:, :n]
    trim, _ = lane_trim(weights, transmission[:, 0, :])
    trimmed = transmission * trim
    readout, ratio = gate_readout(trimmed, weights, inputs)
    pilot = [np.abs(trimmed[k][:, 0]) for k in range(trimmed.shape[0])]
    return readout, ratio, gate_error(readout, ratio, pilot)


def run_row(label: str, core_dir: str, chip_dir: str, inputs: np.ndarray) -> dict:
    core_path = Path(core_dir) / "core_smatrix.npz"
    chip_path = Path(chip_dir) / "chip_smatrix.npz"
    record_path = Path(chip_dir) / "verification.json"

    weights = np.asarray(np.load(core_path, allow_pickle=False)["weights"], dtype=float)
    chip = np.load(chip_path, allow_pickle=False)
    ledger = gate_accounting(chip_s_matrix(chip["ports"], chip["s_matrix"]), weights, inputs)

    sketch = gate_error(ledger.readout, ledger.ratio)
    _, _, core = core_gate(core_path, inputs)
    recorded = json.loads(record_path.read_text(encoding="utf-8"))
    recorded_errors = [line["relative_error"] for line in recorded["lines"]]

    print(f"{label}: {core_path}")
    print(
        f"  {'line':>9} {'recorded':>9} {'gate':>9} {'sketch':>9} {'core':>9}  {'d(gate)':>8}"
    )
    for k in range(len(recorded_errors)):
        nm = recorded["lines"][k]["wavelength_nm"]
        print(
            f"  {nm:7.0f} nm {100 * recorded_errors[k]:8.2f}% {100 * ledger.errors[k]:8.2f}% "
            f"{100 * sketch[k]:8.2f}% {100 * core[k]:8.2f}% "
            f"{100 * (ledger.errors[k] - recorded_errors[k]):+7.2f}pp"
        )
    for k in range(len(recorded_errors)):
        print(
            f"  Re(u/p) at {recorded['lines'][k]['wavelength_nm']:7.0f} nm: "
            f"{np.round(ledger.readout[k], 3)}  ideal {np.round(ledger.ratio[k], 3)}"
        )
    print(
        "  photocurrent norm: "
        + "/".join(f"{100 * value:.2f}%" for value in ledger.photocurrent_errors)
        + "  |  pilot weights: "
        + "/".join(f"{value:.3f}" for value in ledger.pilot_weight[0])
    )
    gauge = gauge_probe(core_path, inputs)
    print(
        "  gauge: "
        + ", ".join(
            f"{name} {100 * value[0]:.2f}/{100 * value[1]:.2f}%"
            for name, value in gauge.items()
        )
    )

    return {
        "label": label,
        "core": str(core_path),
        "recorded": recorded_errors,
        "gate_pilot_weighted": ledger.errors.tolist(),
        "photocurrent_norm": ledger.photocurrent_errors.tolist(),
        "sketch_unweighted": sketch.tolist(),
        "core_pilot_weighted": core.tolist(),
        "pilot_weights": ledger.pilot_weight.tolist(),
        "read_re_u_over_p": ledger.readout.tolist(),
        "ideal_ratio": ledger.ratio.tolist(),
        "gauge": {name: value.tolist() for name, value in gauge.items()},
    }


def gauge_probe(core_path: str | Path, inputs: np.ndarray) -> dict:
    """Which transforms leave ``E_k`` alone, on the core's transmission matrix."""
    data = np.load(Path(core_path), allow_pickle=False)
    weights = np.asarray(data["weights"], dtype=float)
    s_matrix = np.asarray(data["s_matrix"], dtype=complex)
    n = weights.shape[1]
    transmission = s_matrix[:, n:, :n]

    def error(signals: np.ndarray) -> np.ndarray:
        trim, _ = lane_trim(weights, signals[:, 0, :])
        trimmed = signals * trim
        readout, ratio = gate_readout(trimmed, weights, inputs)
        pilot = [np.abs(trimmed[k][:, 0]) for k in range(trimmed.shape[0])]
        return gate_error(readout, ratio, pilot)

    return {
        "common scale": error(1.3 * transmission),
        "row phases": error(transmission * np.exp(1j * np.linspace(0.4, -0.9, n))[None, :, None]),
        "lane phases": error(transmission * np.exp(1j * np.linspace(0.3, -1.1, n))[None, None, :]),
        "row 0 magnitude": error(
            transmission * np.array([1.3] + [1.0] * (n - 1))[None, :, None]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", help="npz with an (N, K) 'inputs' array")
    parser.add_argument("--out", help="write the per-line errors to this JSON")
    args = parser.parse_args()

    inputs = INPUTS
    if args.inputs:
        inputs = np.asarray(np.load(args.inputs, allow_pickle=False)["inputs"], dtype=float)

    rows = [run_row(label, core_dir, chip_dir, inputs) for label, core_dir, chip_dir in ROWS]

    raw, phase = rows
    print()
    worst = lambda key: 100 * max(max(row[key]) for row in rows)  # noqa: E731
    print(
        f"worst line: recorded {worst('recorded'):.2f}%, gate {worst('gate_pilot_weighted'):.2f}%, "
        f"sketch {worst('sketch_unweighted'):.2f}%"
    )
    for key in ("recorded", "gate_pilot_weighted", "sketch_unweighted", "core_pilot_weighted"):
        move = [100 * (b - a) for a, b in zip(raw[key], phase[key], strict=True)]
        print(f"step 43 -> 44 {key:22s}: {move[0]:+.2f} / {move[1]:+.2f} pp")

    if args.out:
        Path(args.out).write_text(
            json.dumps({"inputs": inputs.tolist(), "rows": rows}, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
