#!/usr/bin/env python
"""The signed-MVM gate's error, evaluated in numpy on a stored core.

The epoch objective grades the complex-field error ``||S - alpha e^{i phi} W||``; the gate
the design has to pass (`pta verify`) grades what the receiver reads, the pilot-calibrated
balanced-homodyne readout of the signed MVM. With the lane trims set on the reference output
row and the LO locked to lane 0's pilot, that readout is

    u_i = sum_j s_ij e^{i(angle W[0,j] - angle s_0j)} x_j
    p_i = s_i0 e^{i(angle W[0,0] - angle s_00)}
    a_i = (W x_k)_i / W[i,0]

    sketch  E_k = || Re(u_i / p_i) - Re(a_i) || / || Re(a_i) ||
    gate    E_k = || f_i (Re(u_i / p_i) - Re(a_i)) || / || f_i Re(a_i) ||

with ``f_i`` the pilot's beat amplitude at output ``i``. The difference matters: the circuit
solve reports ``||measured - ideal|| / ||ideal||`` on photocurrents, and every photocurrent
carries its output's pilot power, so a strong-pilot output weighs more in the norm. The
sketch's plain ratio drops that weighting and reads a different worst line on the same cores
(19.75/19.12 % against the recorded 18.56/21.46 %); with ``f_i`` restored the two agree to
the printed digits.

Either form is shape-only where the sketch said it is: a common scale cancels, and the lane
trim removes the per-lane phase, but ``f_i`` makes the norm depend on each row's pilot
amplitude ``|s_i0|``, so scaling one row does move the gate error.

This script evaluates both from a stored core with numpy alone -- no FDTD solve, no chip
build -- and prints them beside the line the circuit solve recorded for the same run.

Usage::

    python gate_error_check.py                 # both recorded cores
    python gate_error_check.py --out gate_error.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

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


def _chip_element(s_matrix, ports, src: str, dst: str, k: int) -> complex:
    """``S[dst, src]`` at comb line ``k`` from the stored chip's port list."""
    index = {str(name): i for i, name in enumerate(ports)}
    return complex(s_matrix[k, index[dst], index[src]])


def _chip_fields(s_matrix, ports, n: int, k_count: int):
    """Signal and LO fields at both hybrid outputs, after the lane trims of `verify_mvm`."""
    pos = np.zeros((k_count, n, n), dtype=complex)
    neg = np.zeros((k_count, n, n), dtype=complex)
    pos_lo = np.zeros((k_count, n), dtype=complex)
    neg_lo = np.zeros((k_count, n), dtype=complex)
    for k in range(k_count):
        for i in range(n):
            pos_lo[k, i] = _chip_element(s_matrix, ports, f"COMB_LO_IN_{i}", f"PD_POS_{i}", k)
            neg_lo[k, i] = _chip_element(s_matrix, ports, f"COMB_LO_IN_{i}", f"PD_NEG_{i}", k)
            for j in range(n):
                pos[k, i, j] = _chip_element(
                    s_matrix, ports, f"COMB_SIG_IN_{j}_{k}", f"PD_POS_{i}", k
                )
                neg[k, i, j] = _chip_element(
                    s_matrix, ports, f"COMB_SIG_IN_{j}_{k}", f"PD_NEG_{i}", k
                )
    return pos, neg, pos_lo, neg_lo


def _lane_trim(weights: np.ndarray, pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """``exp(i (angle W[0,j] - angle s_0j))`` per lane and line, as `verify_mvm` sets it."""
    reference = pos[:, 0, :] + neg[:, 0, :]
    return np.exp(1j * (np.angle(weights[:, 0, :]) - np.angle(reference)))[:, None, :]


def readouts(sig: np.ndarray, weights: np.ndarray, inputs: np.ndarray):
    """``Re(u_i / p_i)`` and the ideal ratio ``Re((W x)_i / W[i,0])`` per line."""
    k_count = sig.shape[0]
    reads, ideals = [], []
    for k in range(k_count):
        read = np.real((sig[k] @ inputs[:, k]) / sig[k][:, 0])
        ideal = (weights[k] @ inputs[:, k]) / weights[k][:, 0]
        reads.append(read)
        ideals.append(ideal)
    return reads, ideals


def gate_error(reads, ideals, weights_per_output=None) -> list:
    """``E_k``: the readout's spread against the ideal ratio, optionally pilot-weighted."""
    errors = []
    for k, (read, ideal) in enumerate(zip(reads, ideals, strict=True)):
        weight = 1.0 if weights_per_output is None else weights_per_output[k]
        denominator = float(np.linalg.norm(weight * ideal))
        errors.append(
            float(np.linalg.norm(weight * (read - ideal)) / denominator) if denominator else 0.0
        )
    return errors


def chip_pilot_weights(pos, neg, pos_lo, neg_lo, weights, inputs) -> list:
    """The photocurrent scale ``f_i = 2 Re(p_i conj(lp_i - ln_i))`` the recorded error carries."""
    k_count, n, _ = pos.shape
    out = []
    for k in range(k_count):
        f = np.zeros(n)
        for i in range(n):
            pilot = pos[k, i, 0] + neg[k, i, 0]
            phase = float(np.angle(pilot * np.conj(pos_lo[k, i])))
            lo = pos_lo[k, i] * np.exp(1j * phase) - neg_lo[k, i] * np.exp(1j * phase)
            f[i] = 2.0 * float(np.real(pilot * np.conj(lo)))
        out.append(f)
    return out


def core_fields(core_path: str | Path, inputs: np.ndarray):
    """The same gate on the core transmission alone, ``s_ij = T[k, out i, in j]``."""
    data = np.load(Path(core_path), allow_pickle=False)
    weights = np.asarray(data["weights"], dtype=float)
    s_matrix = np.asarray(data["s_matrix"], dtype=complex)
    n = weights.shape[1]
    transmission = s_matrix[:, n:, :n]
    trimmed = transmission * _lane_trim(weights, transmission, np.zeros_like(transmission))
    reads, ideals = readouts(trimmed, weights, inputs)
    pilot = [np.abs(trimmed[k][:, 0]) for k in range(trimmed.shape[0])]
    return reads, ideals, pilot


def gauge_probe(core_path: str | Path, inputs: np.ndarray) -> dict:
    """Which transforms leave ``E_k`` alone, on the core's transmission matrix."""
    data = np.load(Path(core_path), allow_pickle=False)
    weights = np.asarray(data["weights"], dtype=float)
    s_matrix = np.asarray(data["s_matrix"], dtype=complex)
    k_count, n = weights.shape[0], weights.shape[1]
    transmission = s_matrix[:, n:, :n]

    def error(transmission_k: np.ndarray) -> list:
        trimmed = transmission_k * _lane_trim(weights, transmission_k, np.zeros_like(transmission_k))
        reads, ideals = readouts(trimmed, weights, inputs)
        return gate_error(reads, ideals, [np.abs(trimmed[k][:, 0]) for k in range(k_count)])

    base = error(transmission)
    variants = {
        "common scale": error(1.3 * transmission),
        "row phases": error(transmission * np.exp(1j * np.linspace(0.4, -0.9, n))[None, :, None]),
        "lane phases": error(transmission * np.exp(1j * np.linspace(0.3, -1.1, n))[None, None, :]),
        "row 0 magnitude": error(transmission * np.array([1.3] + [1.0] * (n - 1))[None, :, None]),
    }
    return {"base": base, **{name: value for name, value in variants.items()}}


def run_row(label: str, core_dir: str, chip_dir: str, inputs: np.ndarray) -> dict:
    core_path = Path(core_dir) / "core_smatrix.npz"
    chip_path = Path(chip_dir) / "chip_smatrix.npz"
    record_path = Path(chip_dir) / "verification.json"

    core = np.load(core_path, allow_pickle=False)
    weights = np.asarray(core["weights"], dtype=float)
    k_count, n = weights.shape[0], weights.shape[1]

    chip = np.load(chip_path, allow_pickle=False)
    pos, neg, pos_lo, neg_lo = _chip_fields(np.asarray(chip["s_matrix"]), chip["ports"], n, k_count)
    trim = _lane_trim(weights, pos, neg)
    pos, neg = pos * trim, neg * trim

    reads, ideals = readouts(pos + neg, weights, inputs)
    weights_per_output = chip_pilot_weights(pos, neg, pos_lo, neg_lo, weights, inputs)
    gate = gate_error(reads, ideals, weights_per_output)
    sketch = gate_error(reads, ideals)

    core_reads, core_ideals, core_pilot = core_fields(core_path, inputs)
    core_gate = gate_error(core_reads, core_ideals, core_pilot)

    recorded = json.loads(record_path.read_text(encoding="utf-8"))
    recorded_errors = [line["relative_error"] for line in recorded["lines"]]

    print(f"{label}: {core_path}")
    print(
        f"  {'line':>9} {'recorded':>9} {'gate':>9} {'sketch':>9} {'core':>9}  {'d(gate)':>8}"
    )
    for k in range(k_count):
        nm = recorded["lines"][k]["wavelength_nm"]
        print(
            f"  {nm:7.0f} nm {100 * recorded_errors[k]:8.2f}% {100 * gate[k]:8.2f}% "
            f"{100 * sketch[k]:8.2f}% {100 * core_gate[k]:8.2f}% "
            f"{100 * (gate[k] - recorded_errors[k]):+7.2f}pp"
        )
    for k in range(k_count):
        print(
            f"  Re(u/p) at {recorded['lines'][k]['wavelength_nm']:7.0f} nm: "
            f"{np.round(reads[k], 3)}  ideal {np.round(ideals[k], 3)}"
        )
    gauge = gauge_probe(core_path, inputs)
    print(
        "  gauge: "
        + ", ".join(
            f"{name} {100 * value[0]:.2f}/{100 * value[1]:.2f}%"
            for name, value in gauge.items()
            if name != "base"
        )
    )

    return {
        "label": label,
        "core": str(core_path),
        "recorded": recorded_errors,
        "gate_pilot_weighted": gate,
        "sketch_unweighted": sketch,
        "core_pilot_weighted": core_gate,
        "pilot_weights": weights_per_output,
        "read_re_u_over_p": reads,
        "ideal_ratio": ideals,
        "gauge": gauge,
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
            json.dumps(
                {"inputs": inputs.tolist(), "rows": rows},
                indent=2,
                default=lambda value: value.tolist(),
            )
            + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
