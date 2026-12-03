"""Circuit-level verification of coherent homodyne signed matrix-vector multiplication.

The chip S-matrix is solved at every comb line with the MZMs biased for the chosen input
vector. Balanced detection is then evaluated exactly as the hardware does it, on the two
hybrid output fields:

``E_pos = sum_j S[PD_POS, SIG_j] x_j + S[PD_POS, LO] E_LO``
``E_neg = sum_j S[PD_NEG, SIG_j] x_j + S[PD_NEG, LO] E_LO``
``y     = R (|E_pos|^2 - |E_neg|^2)``

The signal alone is common-mode and cancels; the sign of the computation lives in the beat
between the signal field and the phase-locked LO, which is exactly why the architecture
needs coherent detection.

The LO thermo-optic tuner is locked to a pilot tone from lane 0, as the startup calibration
does on the chip. The pilot also measures the end-to-end link gain, so the ideal reference is
built from the measured pilot rather than from assumed loss numbers. The reported error is
therefore the real spread of the optical weight matrix - element phase and amplitude errors
plus crosstalk - and not an artefact of a global phase or an assumed power budget.

That error has two equivalent forms, and both live here so they cannot drift apart. The
hardware form is the norm of the photocurrent difference. The gate form is the same number
written on the readout ``Re(u_i / p_i)``: with the lane trims set on the reference row and the
LO locked, every photocurrent is the readout scaled by its output's pilot beat amplitude
``f_i``, so ``E_k = ||f_i (read_i - (W x)_i / W[i,0])|| / ||f_i (W x)_i / W[i,0]||``. The
gate form is the one an objective can grade -- it is a function of the S-matrix alone, no
square-law detection, no responsivity -- and `gate_accounting` returns it beside the
photocurrents the circuit solve records.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import AcceleratorConfig
from .core import CoreModel


def _element(s_matrix, in_name: str, out_name: str) -> np.ndarray:
    return np.asarray(s_matrix[(f"{in_name}@0", f"{out_name}@0")], dtype=complex)


def chip_s_matrix(ports, s_matrix) -> dict[tuple[str, str], np.ndarray]:
    """Key a stored ``(K, P, P)`` chip S-matrix the way `gate_accounting` reads it.

    `io.save_smatrix` writes ``[line, out, in]`` while the layout's own S-matrix is keyed
    ``(source, target)`` with one value per comb line. Re-keying a saved chip here keeps the
    offline gate check on the same port names and orientation as the circuit solve.
    """
    index = {str(name): i for i, name in enumerate(ports)}
    array = np.asarray(s_matrix, dtype=complex)
    return {
        (f"{source}@0", f"{target}@0"): array[:, target_index, source_index]
        for source, source_index in index.items()
        for target, target_index in index.items()
    }


def signal_fields(s_matrix, n: int, k_count: int):
    """Signal and LO fields at both hybrid outputs, ``(K, N, N)`` and ``(K, N)`` each."""
    pos = np.zeros((k_count, n, n), dtype=complex)
    neg = np.zeros((k_count, n, n), dtype=complex)
    pos_lo = np.zeros((k_count, n), dtype=complex)
    neg_lo = np.zeros((k_count, n), dtype=complex)
    for k in range(k_count):
        for i in range(n):
            pos_lo[k, i] = _element(s_matrix, f"COMB_LO_IN_{i}", f"PD_POS_{i}")[k]
            neg_lo[k, i] = _element(s_matrix, f"COMB_LO_IN_{i}", f"PD_NEG_{i}")[k]
            for j in range(n):
                pos[k, i, j] = _element(s_matrix, f"COMB_SIG_IN_{j}_{k}", f"PD_POS_{i}")[k]
                neg[k, i, j] = _element(s_matrix, f"COMB_SIG_IN_{j}_{k}", f"PD_NEG_{i}")[k]
    return pos, neg, pos_lo, neg_lo


def lane_trim(weights: np.ndarray, reference: np.ndarray):
    """The lane trims and the phases they apply, one scalar per lane and comb line.

    Each input lane carries a thermo-optic phase trimmer. The startup routine drives one
    lane at a time and trims it until the field arriving at the core matches the sign of the
    target weight in a reference output row. One scalar per lane and line is enough: the
    output route phase is common to all lanes and is absorbed by the LO lock.
    """
    phase = np.angle(weights[:, 0, :]) - np.angle(reference)
    return np.exp(1j * phase)[:, None, :], phase


def gate_readout(pos: np.ndarray, weights: np.ndarray, inputs: np.ndarray):
    """The gate's readout ``Re(u_i / p_i)`` and the ideal ratio ``(W x)_i / W[i,0]``.

    ``pos`` is the trimmed signal field, ``(K, N, N)`` as ``[line, output, lane]`` -- both
    hybrids added for a chip, the transmission alone for a bare core. The pilot ``p_i`` is
    lane 0's field at that output, so its link gain divides out and a common scale leaves the
    readout untouched.
    """
    k_count, n, _ = pos.shape
    readout = np.zeros((k_count, n))
    ratio = np.zeros((k_count, n))
    for k in range(k_count):
        if np.any(np.abs(pos[k][:, 0]) < 1e-12):
            raise ValueError(f"comb line {k} has a dark pilot; the gate cannot be read")
        readout[k] = np.real((pos[k] @ inputs[:, k]) / pos[k][:, 0])
        ratio[k] = (weights[k] @ inputs[:, k]) / weights[k][:, 0]
    return readout, ratio


def gate_error(readout, ratio, pilot_weight=None) -> np.ndarray:
    """``E_k``: the gate's per-line error of the readout against the ideal ratio.

    ``E_k = ||f_i (read_i - ratio_i)|| / ||f_i ratio_i||``, with ``f_i`` the pilot's beat
    amplitude at output ``i``. Every photocurrent carries its output's pilot power, so a
    strong-pilot output weighs more in the norm; passing no weight drops that and is a
    different number (19.75/19.12 % on the Meep cores against the recorded 18.56/21.46 %).
    """
    errors = np.zeros(np.asarray(readout).shape[0])
    for k, (read, ideal) in enumerate(zip(readout, ratio, strict=True)):
        weight = 1.0 if pilot_weight is None else np.asarray(pilot_weight)[k]
        denominator = float(np.linalg.norm(weight * ideal))
        if denominator:
            errors[k] = float(np.linalg.norm(weight * (read - ideal)) / denominator)
    return errors


@dataclass
class GateLedger:
    """Every number the signed-MVM gate reads, for all comb lines at once."""

    lane_phase: np.ndarray  # (K, N) rad, the lane trims
    lo_phase: np.ndarray  # (K, N) rad, the LO lock per output
    measured: np.ndarray  # (K, N) balanced photocurrent, responsivity not applied
    ideal: np.ndarray  # (K, N) same, from the target matrix and the measured pilot
    readout: np.ndarray  # (K, N) Re(u_i / p_i)
    ratio: np.ndarray  # (K, N) (W x)_i / W[i,0]
    pilot_weight: np.ndarray  # (K, N) f_i, the pilot's beat amplitude per output
    errors: np.ndarray  # (K,) pilot-weighted readout error
    photocurrent_errors: np.ndarray  # (K,) ||measured - ideal|| / ||ideal||


def gate_accounting(s_matrix, weights, inputs) -> GateLedger:
    """Run the whole gate once: lane trims, LO lock, photocurrents, readout and its error."""
    inputs = np.asarray(inputs, dtype=float)
    weights = np.asarray(weights, dtype=float)
    k_count, n = weights.shape[0], weights.shape[1]

    pos, neg, pos_lo, neg_lo = signal_fields(s_matrix, n, k_count)
    trim, lane_phase = lane_trim(weights, pos[:, 0, :] + neg[:, 0, :])
    pos, neg = pos * trim, neg * trim
    signals = pos + neg

    lo_phase = np.zeros((k_count, n))
    measured = np.zeros((k_count, n))
    ideal = np.zeros((k_count, n))
    pilot_weight = np.zeros((k_count, n))
    for k in range(k_count):
        for i in range(n):
            pilot = signals[k, i, 0]
            phase = float(np.angle(pilot * np.conj(pos_lo[k, i])))
            lo_phase[k, i] = phase
            lp = pos_lo[k, i] * np.exp(1j * phase)
            ln = neg_lo[k, i] * np.exp(1j * phase)
            a = pos[k, i, :] @ inputs[:, k]
            b = neg[k, i, :] @ inputs[:, k]
            measured[k, i] = abs(a + lp) ** 2 - abs(b + ln) ** 2
            reference = float(weights[k, i] @ inputs[:, k]) / weights[k, i, 0]
            a_ideal = pos[k, i, 0] * reference
            b_ideal = neg[k, i, 0] * reference
            ideal[k, i] = abs(a_ideal + lp) ** 2 - abs(b_ideal + ln) ** 2
            pilot_weight[k, i] = 2.0 * float(np.real(pilot * np.conj(lp - ln)))

    readout, ratio = gate_readout(signals, weights, inputs)
    errors = gate_error(readout, ratio, pilot_weight)
    photocurrent_errors = np.array(
        [
            float(np.linalg.norm(measured[k] - ideal[k]) / np.linalg.norm(ideal[k]))
            if np.linalg.norm(ideal[k])
            else 0.0
            for k in range(k_count)
        ]
    )
    return GateLedger(
        lane_phase=lane_phase,
        lo_phase=lo_phase,
        measured=measured,
        ideal=ideal,
        readout=readout,
        ratio=ratio,
        pilot_weight=pilot_weight,
        errors=errors,
        photocurrent_errors=photocurrent_errors,
    )


def verify_mvm(
    s_matrix,
    cfg: AcceleratorConfig,
    core: CoreModel,
    inputs: np.ndarray,
    pass_threshold: float = 0.10,
) -> dict[str, Any]:
    """Run the signed MVM across all comb lines and report measured vs ideal outputs."""
    inputs = np.asarray(inputs, dtype=float).reshape(cfg.N, cfg.K)
    weights = np.asarray(core.weights, dtype=float)
    n, k_count = cfg.N, cfg.K

    ledger = gate_accounting(s_matrix, weights, inputs)

    lines: list[dict[str, Any]] = []
    for k in range(k_count):
        lines.append(
            {
                "wavelength_nm": float(core.wavelengths_um[k] * 1e3),
                "inputs": [float(value) for value in inputs[:, k]],
                "measured": [float(value) for value in cfg.responsivity * ledger.measured[k]],
                "ideal": [float(value) for value in cfg.responsivity * ledger.ideal[k]],
                "relative_error": float(ledger.errors[k]),
                "lo_phase_rad": [float(value) for value in ledger.lo_phase[k]],
                "lane_phase_rad": [float(value) for value in ledger.lane_phase[k]],
            }
        )

    worst = float(np.max(ledger.errors))
    return {
        "lines": lines,
        "worst_relative_error": worst,
        "mean_relative_error": float(np.mean(ledger.errors)),
        "pass_threshold": pass_threshold,
        "passes": worst <= pass_threshold,
        "ops_per_symbol": 2.0 * n * n * k_count,
        "notes": [
            "Measured values are balanced photocurrents from the solved chip S-matrix.",
            "Ideal values use the pilot-calibrated link gain and the target weight matrix.",
            "Per-lane phase trimmers are calibrated on the reference output row before the MVM.",
            "Residual error is dominated by the modelled fabrication phase spread.",
        ],
    }
