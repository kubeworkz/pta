"""The signed-MVM gate's accounting, on a small synthetic chip S-matrix.

The gate is built from a stored ``(K, P, P)`` S-matrix by the same code `pta verify` runs, so
these cases pin the parts that used to live only in the driver: the port map and its
``[line, out, in]`` orientation, the lane trims, the LO lock, and the pilot weighting that
makes the readout error the photocurrent norm.
"""

from __future__ import annotations

import numpy as np

from pta import verify

N = 2
K = 2
ALPHA = 0.5
WEIGHTS = np.array([[[1.0, 1.0], [1.0, -1.0]]] * K)
INPUTS = np.array([[-0.2, 0.43], [-0.44, -0.83]])
PERTURBATION = np.array([[0.10, -0.05], [0.02, 0.08]])


def ports() -> list[str]:
    return (
        [f"COMB_LO_IN_{i}" for i in range(N)]
        + [f"COMB_SIG_IN_{j}_{k}" for k in range(K) for j in range(N)]
        + [f"PD_NEG_{i}" for i in range(N)]
        + [f"PD_POS_{i}" for i in range(N)]
    )


def chip(signals: np.ndarray) -> dict:
    """A small chip whose hybrids see ``signals`` and an LO rail of +-1.

    The hybrid is balanced the way the block library builds it: both photodiodes see the
    same signal field and opposite LO fields.
    """
    names = ports()
    index = {name: i for i, name in enumerate(names)}
    array = np.zeros((K, len(names), len(names)), dtype=complex)
    for k in range(K):
        for i in range(N):
            array[k, index[f"PD_POS_{i}"], index[f"COMB_LO_IN_{i}"]] = 1.0
            array[k, index[f"PD_NEG_{i}"], index[f"COMB_LO_IN_{i}"]] = -1.0
            for j in range(N):
                element = signals[k, i, j]
                array[k, index[f"PD_POS_{i}"], index[f"COMB_SIG_IN_{j}_{k}"]] = element
                array[k, index[f"PD_NEG_{i}"], index[f"COMB_SIG_IN_{j}_{k}"]] = element
    return verify.chip_s_matrix(names, array)


def test_port_map_reads_the_stored_out_by_in_layout():
    mapping = chip(ALPHA * WEIGHTS)
    for k in range(K):
        for i in range(N):
            for j in range(N):
                key = (f"COMB_SIG_IN_{j}_{k}@0", f"PD_POS_{i}@0")
                np.testing.assert_allclose(mapping[key][k], ALPHA * WEIGHTS[k, i, j])
            np.testing.assert_allclose(mapping[(f"COMB_LO_IN_{i}@0", f"PD_NEG_{i}@0")][k], -1.0)


def test_a_perfect_kernel_reads_the_ideal_ratio():
    ledger = verify.gate_accounting(chip(ALPHA * WEIGHTS), WEIGHTS, INPUTS)
    np.testing.assert_allclose(ledger.errors, 0.0, atol=1e-12)
    np.testing.assert_allclose(ledger.readout, ledger.ratio, atol=1e-12)


def test_gate_error_is_the_photocurrent_norm_on_a_balanced_hybrid():
    ledger = verify.gate_accounting(chip(ALPHA * WEIGHTS * (1.0 + PERTURBATION)), WEIGHTS, INPUTS)
    assert np.all(ledger.errors > 0.005)
    np.testing.assert_allclose(ledger.errors, ledger.photocurrent_errors, atol=1e-12)


def test_pilot_weighting_changes_the_reading():
    """The flat norm is a different number: the pilot power decides each line's weight."""
    ledger = verify.gate_accounting(chip(ALPHA * WEIGHTS * (1.0 + PERTURBATION)), WEIGHTS, INPUTS)
    flat = verify.gate_error(ledger.readout, ledger.ratio)
    assert float(np.max(np.abs(flat - ledger.errors))) > 1e-3


def test_four_task_columns_assemble_into_the_transmission_read():
    transmission = ALPHA * WEIGHTS * (1.0 + PERTURBATION)
    errors, difference = verify.gate_value_identity(transmission, WEIGHTS, INPUTS)
    assert difference <= 1e-12
    np.testing.assert_allclose(
        errors, verify.gate_read_from_transmission(transmission, WEIGHTS, INPUTS), atol=1e-15
    )
    assert np.all(errors > 0.005)


def test_the_gate_couples_a_line_s_two_inputs():
    """One input column alone moves a line's readout, because `read_i` sums both lanes."""
    transmission = ALPHA * WEIGHTS.copy()
    transmission[:, :, 1] = transmission[:, :, 1] * (1.0 + PERTURBATION[:, 1])
    errors = verify.gate_read_from_transmission(transmission, WEIGHTS, INPUTS)
    assert np.all(errors > 1e-6)


def test_common_scale_and_row_magnitudes():
    signals = ALPHA * WEIGHTS * (1.0 + PERTURBATION)
    base = verify.gate_accounting(chip(signals), WEIGHTS, INPUTS).errors
    scaled = verify.gate_accounting(chip(1.3 * signals), WEIGHTS, INPUTS).errors
    np.testing.assert_allclose(scaled, base, atol=1e-12)
    # f_i carries |s_i0|, so one row's magnitude moves the norm even though the readout
    # of that row is unchanged.
    row = signals * np.array([1.3, 1.0])[None, :, None]
    moved = verify.gate_accounting(chip(row), WEIGHTS, INPUTS).errors
    assert float(np.max(np.abs(moved - base))) > 1e-3
