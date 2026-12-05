"""Circuit-level verification of coherent homodyne signed matrix-vector multiplication.

The chip S-matrix is solved at every comb line, once, at the single MZM evaluation point of
``docs/compact-model.md`` §2.1.1 (``V = V_pi``, unit field transmission), so the same matrix
is the linear kernel for every input vector. The operand is applied to that matrix as a
signed modulation depth -- a drive swinging about the null -- not by re-solving the chip per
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
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    # Annotation-only: the Meep solve environment has no yaml, and `pta.verify` has to
    # import there to grade the epoch's map (see `pta.__init__`).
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
        # The ideal ratio is real: a per-line LO-lock phase on the target weights cancels
        # in it, so `np.real` drops only that phase's round-off.
        ratio[k] = np.real((weights[k] @ inputs[:, k]) / weights[k][:, 0])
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


def gate_read_from_transmission(transmission, weights, inputs) -> np.ndarray:
    """``E_k`` read directly from a core's ``(K, N, N)`` transmission matrix.

    This is the core form of the gate (`gate_error_check.core_gate`): the lane trims are
    fitted on the transmission's reference row and the pilot beat amplitude is the core's
    own ``|s_i0|``, because a bare core has no LO path. `gate_error_check.py` and the
    epoch's identity check both read here, so the two cannot drift apart.
    """
    weights = np.asarray(weights, dtype=complex)
    transmission = np.asarray(transmission, dtype=complex)
    trim, _ = lane_trim(weights, transmission[:, 0, :])
    trimmed = transmission * trim
    readout, ratio = gate_readout(trimmed, weights, inputs)
    return gate_error(readout, ratio, np.abs(trimmed[:, :, 0]))


def gate_objective(s_matrix, weights, inputs) -> np.ndarray:
    """The coupled four-task gate: the epoch's columns assembled into one S-matrix.

    An epoch has one task per comb line and input: the solve drives that input lane and
    reads every output, i.e. one column of the S-matrix. The gate is not four scores --
    line ``k``'s readout sums over every input lane -- so the four columns are assembled
    here, keyed the way `io.save_smatrix` keys a chip (``(in@0, out@0) -> (K,)``), and
    scored as a core: the pilot beat amplitude is the assembled ``|S[i,0]|``.

    The weights may carry the target's per-line LO-lock phase: it is one scalar factor
    per line, so it cancels in the ideal ratio and `lane_trim` absorbs it, as the lock
    does. Returns the per-line errors ``E_k``, whose sum is the epoch's one gate number.
    """
    weights = np.asarray(weights, dtype=complex)
    inputs = np.asarray(inputs, dtype=float)
    k_count, n = weights.shape[0], weights.shape[1]
    pos = np.zeros((k_count, n, n), dtype=complex)
    for k in range(k_count):
        for i in range(n):
            for j in range(n):
                pos[k, i, j] = _element(s_matrix, f"COMB_SIG_IN_{j}_{k}", f"PD_POS_{i}")[k]
    trim, _ = lane_trim(weights, pos[:, 0, :])
    trimmed = pos * trim
    readout, ratio = gate_readout(trimmed, weights, inputs)
    return gate_error(readout, ratio, np.abs(trimmed[:, :, 0]))


def gate_value_identity(transmission, weights, inputs, tolerance: float = 1e-12):
    """Check, in numpy with no solve, that the four-task assembly reads E_k itself.

    The epoch's gate is the four task columns assembled into one S-matrix; the offline
    check reads a core's transmission matrix directly. Running both on `transmission` and
    requiring the same per-line errors catches a transposed column, a wrong input order
    or a trim on the wrong axis before any solve is spent. It pins the assembly -- not a
    map, which no solve has measured yet.

    Returns the assembled errors and the largest difference between the two reads.
    """
    transmission = np.asarray(transmission, dtype=complex)
    weights = np.asarray(weights, dtype=complex)
    k_count, n = weights.shape[0], weights.shape[1]
    expected = (k_count, n, n)
    if transmission.shape != expected:
        raise ValueError(f"transmission must have shape {expected}, got {transmission.shape}")
    columns = {
        (f"COMB_SIG_IN_{j}_{k}@0", f"PD_POS_{i}@0"): np.array(
            transmission[:, i, j], dtype=complex
        )
        for k in range(k_count)
        for i in range(n)
        for j in range(n)
    }
    assembled = gate_objective(columns, weights, inputs)
    direct = gate_read_from_transmission(transmission, weights, inputs)
    difference = float(np.max(np.abs(assembled - direct)))
    if difference > tolerance:
        raise ValueError(
            f"the four-task assembly reads E_k {difference:.3e} away from the transmission's "
            f"own read (tolerance {tolerance:g}): the columns, their order or the lane trim "
            "is not the direct read's"
        )
    return assembled, difference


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
