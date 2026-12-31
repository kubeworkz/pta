"""Gate G6 checker: 2 % MVM error and EM-versus-surrogate kernel agreement.

`verify.verify_mvm` keeps a 10 % default pass threshold and does not compare the solved
kernel with the analytic surrogate. Gate G6 is stricter: the core must come from an EM
solve, its pilot-weighted core MVM error must be below 2 %, and its transmission elements
must agree with the surrogate within 60 mrad and 0.2 dB.

A single complex scalar per comb line is fitted out before the kernel comparison. The
receiver calibrates the common link gain and LO phase per line, as `core.fidelity` does,
so the comparison is on the complex shape of the kernel.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .config import AcceleratorConfig
from .core import CoreModel, build_core
from .verify import gate_read_from_transmission
from .weights import target_matrices, weights_match_target

MVM_LIMIT = 0.02
PHASE_LIMIT_RAD = 0.060
AMPLITUDE_LIMIT_DB = 0.2
EM_BACKENDS = ("tidy3d", "meep", "fdtd")
_EPS = 1e-15


class G6Error(ValueError):
    """A core or surrogate cannot be scored."""


def load_core(path: str | Any) -> CoreModel:
    """Read a core npz and turn any read failure into a G6 error."""
    try:
        return CoreModel.from_npz(path)
    except Exception as exc:  # missing file, bad archive, missing key, ...
        raise G6Error(f"cannot read core {path}: {exc}") from exc


def _validate(core: CoreModel, cfg: AcceleratorConfig, name: str) -> None:
    if core.weights.shape != (cfg.K, cfg.N, cfg.N):
        raise G6Error(
            f"{name} weights have shape {core.weights.shape}, expected "
            f"{(cfg.K, cfg.N, cfg.N)}"
        )
    if core.s_matrix.shape != (cfg.K, 2 * cfg.N, 2 * cfg.N):
        raise G6Error(
            f"{name} S-matrix has shape {core.s_matrix.shape}, expected "
            f"{(cfg.K, 2 * cfg.N, 2 * cfg.N)}"
        )


def _kernel_agreement(core: CoreModel, surrogate: CoreModel) -> dict[str, Any]:
    em = core.transmission()
    reference = surrogate.transmission()
    if em.shape != reference.shape:
        raise G6Error(
            f"EM kernel has shape {em.shape}, surrogate has shape {reference.shape}"
        )
    if not np.allclose(core.weights, surrogate.weights, rtol=0.0, atol=1e-12):
        raise G6Error("surrogate weights do not match the core weights")

    lines: list[dict[str, Any]] = []
    for k in range(em.shape[0]):
        measured = em[k].ravel()
        expected = reference[k].ravel()
        denominator = float(np.vdot(expected, expected).real)
        if denominator <= _EPS:
            raise G6Error(f"surrogate kernel is zero at comb line {k}")
        scale = complex(np.vdot(expected, measured) / denominator)
        fitted = scale * expected

        amp_measured = np.abs(measured)
        amp_fitted = np.abs(fitted)
        valid = (amp_measured > _EPS) & (amp_fitted > _EPS)
        only_one = (amp_measured > _EPS) ^ (amp_fitted > _EPS)

        phase = np.zeros_like(amp_measured)
        phase[valid] = np.angle(measured[valid] * np.conj(fitted[valid]))
        phase[only_one] = np.pi

        amplitude_db = np.zeros_like(amp_measured)
        amplitude_db[valid] = 20.0 * np.log10(
            amp_measured[valid] / amp_fitted[valid]
        )
        amplitude_db[only_one] = np.inf

        lines.append(
            {
                "wavelength_nm": float(core.wavelengths_um[k] * 1e3),
                "phase_error_rad": float(np.max(np.abs(phase))),
                "amplitude_error_db": float(np.max(np.abs(amplitude_db))),
                "scale_amplitude": float(abs(scale)),
                "scale_phase_rad": float(np.angle(scale)),
            }
        )

    worst_phase = max(line["phase_error_rad"] for line in lines)
    worst_amplitude = max(line["amplitude_error_db"] for line in lines)
    phase_passes = bool(worst_phase <= PHASE_LIMIT_RAD)
    amplitude_passes = bool(worst_amplitude <= AMPLITUDE_LIMIT_DB)
    return {
        "lines": lines,
        "phase_limit_rad": PHASE_LIMIT_RAD,
        "phase_error_rad": worst_phase,
        "phase_passes": phase_passes,
        "amplitude_limit_db": AMPLITUDE_LIMIT_DB,
        "amplitude_error_db": worst_amplitude,
        "amplitude_passes": amplitude_passes,
        "kernel_passes": bool(phase_passes and amplitude_passes),
    }


def check_g6(
    core: CoreModel,
    cfg: AcceleratorConfig,
    *,
    inputs: np.ndarray | None = None,
    surrogate: CoreModel | None = None,
) -> dict[str, Any]:
    """Score ``core`` against gate G6 and return the report dictionary."""
    _validate(core, cfg, "core")
    if not weights_match_target(core.weights, cfg):
        raise G6Error(
            "core weights do not match the configuration target matrices "
            f"(target_mode={cfg.target_mode!r}); re-export the core for the golden target"
        )
    expected_weights = target_matrices(cfg)
    if surrogate is None:
        surrogate = build_core(cfg, weights=expected_weights)
    else:
        _validate(surrogate, cfg, "surrogate")
    if inputs is None:
        from .pipeline import default_inputs

        inputs = default_inputs(cfg)
    inputs = np.asarray(inputs, dtype=float)
    if inputs.shape != (cfg.N, cfg.K):
        raise G6Error(f"inputs must have shape {(cfg.N, cfg.K)}, got {inputs.shape}")

    errors = gate_read_from_transmission(core.transmission(), core.weights, inputs)
    mvm_worst = float(np.max(errors))
    mvm_passes = bool(mvm_worst <= MVM_LIMIT)

    kernel = _kernel_agreement(core, surrogate)
    em_extracted = core.backend in EM_BACKENDS

    lines = []
    for k, row in enumerate(kernel["lines"]):
        lines.append(
            {
                "wavelength_nm": row["wavelength_nm"],
                "relative_error": float(errors[k]),
                "phase_error_rad": row["phase_error_rad"],
                "amplitude_error_db": row["amplitude_error_db"],
                "scale_amplitude": row["scale_amplitude"],
                "scale_phase_rad": row["scale_phase_rad"],
            }
        )

    return {
        "backend": core.backend,
        "em_extracted": em_extracted,
        "mvm_limit": MVM_LIMIT,
        "mvm_worst_relative_error": mvm_worst,
        "mvm_passes": mvm_passes,
        "phase_limit_rad": kernel["phase_limit_rad"],
        "phase_error_rad": kernel["phase_error_rad"],
        "phase_passes": kernel["phase_passes"],
        "amplitude_limit_db": kernel["amplitude_limit_db"],
        "amplitude_error_db": kernel["amplitude_error_db"],
        "amplitude_passes": kernel["amplitude_passes"],
        "kernel_passes": kernel["kernel_passes"],
        "lines": lines,
        "passes": bool(
            em_extracted and mvm_passes and kernel["kernel_passes"]
        ),
    }
