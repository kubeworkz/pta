"""Process-variation margin: what fab, laser and heater tolerance do to the link.

The build is one nominal point. This module puts a distribution around it and reports what
survives: the six knobs are independent and enter the effective index linearly, so their
sigmas add in quadrature and the detuning of a ring against its line is a single Gaussian.
Detuning against a ring is an absolute value of that, i.e. a folded normal, which puts every
number in this report in closed form:

- inside a window of ``w``: ``P = 2*Phi(w/sigma) - 1``;
- at the 99th percentile: ``2.576*sigma``;
- at the median: ``0.674*sigma``.

There is nothing to sample, so there is no seed, no draw count and no averaging noise. The
figure that matters is the mux, not the electronics: a ring at ``Q = 20000`` has a 77 pm
channel on a 5 nm comb grid, so a few nanometres of resonance drift is tens of linewidths and
the channel stops dropping unless a trimmer pulls it back.

Every sensitivity below is an *assumption*, in the same spirit as ``docs/compact-model.md``
§6 refusing to invent a heater efficiency: the numbers are order-of-magnitude fits for the
800 x 300 nm SiN strip, good enough to size a margin and to rank the knobs, not good enough to
certify a shuttle. An EM sweep of the cross-section replaces them, and the report echoes every
coefficient it used so a stale assumption is visible rather than implicit.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .config import AcceleratorConfig

#: Core effective index per um of waveguide width. Assumed, not measured.
D_WG_WIDTH = 0.40
#: Core effective index per um of SiN thickness. Assumed, not measured.
D_T_SIN = 0.15
#: Core effective index per um of bonded TFLN slab thickness -- only its evanescent tail
#: reaches the core, so it moves the index far less than the SiN does. Assumed.
D_T_TFLN = 0.02
#: Thermo-optic coefficient of the SiN/SiO2 stack, per K. Assumed (SiN sits in 1-2.5e-5).
D_TEMPERATURE = 1.5e-5
#: Group index, the anchor ``docs/compact-model.md`` §8 records from the straight guide.
N_GROUP = 2.186
#: The heater nominal §6 states: pi of phase per 2.5 mW, not a measured efficiency.
HEATER_MW_PER_PI = 2.5
#: A quarter of a linewidth: the detuning at which a Lorentzian drop has lost about 1 dB
#: (3 dB is at half a linewidth), so this is the window a link budget can absorb.
WINDOW_FWHM = 0.25
#: 99th percentile of the two-sided folded normal: ``P(|N(0,1)| <= 2.576) = 0.99``.
Z_P99 = 2.576
#: Median of the two-sided folded normal: ``P(|N(0,1)| <= 0.674) = 0.5``.
Z_P50_FOLDED = 0.674


@dataclass(frozen=True)
class Variation:
    """One-sigma tolerances, per knob, for a single shuttle.

    ``heater_efficiency`` is relative (a fraction of the nominal pi per 2.5 mW); it derates the
    trim budget by its own 1 sigma rather than being a seventh resonance term, which keeps the
    yield one folded normal instead of a ratio of two. The rest are absolute, in the unit
    their name carries.
    """

    t_sin_nm: float = 5.0
    t_tfln_nm: float = 5.0
    wg_width_nm: float = 10.0
    index: float = 1.0e-3
    heater_efficiency: float = 0.05
    laser_grid_nm: float = 0.010
    temperature_k: float = 1.0


def fwhm_nm(cfg: AcceleratorConfig) -> np.ndarray:
    """Linewidth of each mux channel, ``lambda / Q``."""
    return np.asarray(cfg.wavelengths_um, dtype=float) * 1e3 / cfg.ring_q


def knob_sigmas(variation: Variation) -> dict[str, float]:
    """One-sigma effective-index change each physical knob contributes.

    Thicknesses are given in nm and enter per um, so the 1e-3 converts.
    """
    return {
        "wg_width": D_WG_WIDTH * variation.wg_width_nm * 1e-3,
        "t_sin": D_T_SIN * variation.t_sin_nm * 1e-3,
        "t_tfln": D_T_TFLN * variation.t_tfln_nm * 1e-3,
        "index": variation.index,
        "temperature": D_TEMPERATURE * variation.temperature_k,
    }


def detuning_nm(cfg: AcceleratorConfig, delta_n_eff: np.ndarray) -> np.ndarray:
    """Resonance shift for an index change, ``dlambda = lambda * dn / n_g``.

    Shape is ``(draws, K)`` for an array of index changes: every comb line shifts by its own
    wavelength.
    """
    wavelength_nm = np.asarray(cfg.wavelengths_um, dtype=float) * 1e3
    return np.multiply.outer(np.asarray(delta_n_eff, dtype=float), wavelength_nm) / N_GROUP


def sigma_detuning_nm(cfg: AcceleratorConfig, variation: Variation) -> np.ndarray:
    """One-sigma detuning of each line: the index terms and the laser grid in quadrature."""
    sigma_index = math.sqrt(sum(value * value for value in knob_sigmas(variation).values()))
    wavelength_nm = np.asarray(cfg.wavelengths_um, dtype=float) * 1e3
    return np.sqrt(
        (wavelength_nm * sigma_index / N_GROUP) ** 2 + variation.laser_grid_nm**2
    )


def drop_penalty_db(detuning: np.ndarray, fwhm: np.ndarray) -> np.ndarray:
    """Power the channel loses when its ring is detuned by ``detuning`` (nm)."""
    ratio = 2.0 * np.abs(np.asarray(detuning, dtype=float)) / np.asarray(fwhm, dtype=float)
    return 10.0 * np.log10(1.0 + ratio**2)


def tuning_power_mw(
    cfg: AcceleratorConfig,
    detuning: np.ndarray,
    efficiency: np.ndarray | float = 1.0,
) -> np.ndarray:
    """Heater power to pull a ring back onto its line.

    Shifting a resonance by ``dlambda`` needs a phase change ``2*pi*L*n_g*dlambda/lambda^2``;
    at the nominal pi per :data:`HEATER_MW_PER_PI` mW that is the power below, and an
    ``efficiency`` of 0.9 costs 1/0.9 times as much.
    """
    wavelength_um = np.asarray(cfg.wavelengths_um, dtype=float)
    length_um = 2.0 * np.pi * cfg.ring_radius_um
    shift_um = np.abs(np.asarray(detuning, dtype=float)) * 1e-3
    pips = 2.0 * length_um * N_GROUP * shift_um / wavelength_um**2  # pi units of phase
    return pips * HEATER_MW_PER_PI / np.asarray(efficiency, dtype=float)


def _cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def folded_fraction(z: float) -> float:
    """``P(|N(0,1)| <= z) = 2*Phi(z) - 1``, clamped to [0, 1] for ``z < 0`` or huge."""
    return min(1.0, max(0.0, 2.0 * _cdf(z) - 1.0))


def report(
    cfg: AcceleratorConfig,
    heater_mw: float = 2.5,
    variation: Variation | None = None,
) -> dict[str, Any]:
    """Nominal-point-relative margin: detuning, trim power and yield, all in closed form.

    ``heater_mw`` is the power the build already budgets per trimmer; the yield is the
    probability that the worst line can be pulled back inside :data:`WINDOW_FWHM` of a
    linewidth for no more than that budget, derated by the trimmer efficiency 1 sigma.
    """
    variation = variation or Variation()
    sigmas = knob_sigmas(variation)
    fwhm = fwhm_nm(cfg)

    # The worst line is the one with the most detuning; lines differ only by their wavelength.
    per_line = sigma_detuning_nm(cfg, variation)
    worst_line = int(np.argmax(per_line))
    sigma = float(per_line[worst_line])
    line_fwhm = float(fwhm[worst_line])

    centre = len(cfg.wavelengths_um) // 2
    centre_nm = float(np.asarray(cfg.wavelengths_um[centre], dtype=float) * 1e3)
    per_knob = {
        name: centre_nm * value / N_GROUP for name, value in sigmas.items()
    }
    rss = math.sqrt(sum(value * value for value in per_knob.values()))
    worst = sum(per_knob.values())

    budget = float(heater_mw)
    # The trimmer's phase per mW has its own tolerance; derating the budget by its 1 sigma
    # keeps the criterion a single folded normal instead of a ratio of two distributions.
    effective = max(0.0, budget * (1.0 - variation.heater_efficiency))
    mw_per_nm = float(tuning_power_mw(cfg, np.ones(len(cfg.wavelengths_um)))[worst_line])
    window = WINDOW_FWHM * line_fwhm

    if sigma == 0.0 or mw_per_nm == 0.0:
        trim_p50 = trim_p99 = 0.0
        headroom = None
        yield_pre = yield_post = 1.0
        penalty_p50 = penalty_p99 = 0.0
        z_pre = z_post = None  # infinite z, which JSON must not carry
    else:
        trim_p50 = mw_per_nm * Z_P50_FOLDED * sigma
        trim_p99 = mw_per_nm * Z_P99 * sigma
        # Nothing to trim is infinite headroom, which JSON must not carry: null says it.
        headroom = None if trim_p99 == 0.0 else effective / trim_p99
        yield_pre = folded_fraction(window / sigma)
        yield_post = folded_fraction(effective / (mw_per_nm * sigma))
        z_pre = window / sigma
        z_post = effective / (mw_per_nm * sigma)
        penalty_p50 = float(drop_penalty_db(Z_P50_FOLDED * sigma, line_fwhm))
        penalty_p99 = float(drop_penalty_db(Z_P99 * sigma, line_fwhm))

    return {
        "assumptions": {
            "sigma": asdict(variation),
            "sensitivity": {
                "dn_eff_per_um_width": D_WG_WIDTH,
                "dn_eff_per_um_sin": D_T_SIN,
                "dn_eff_per_um_tfln": D_T_TFLN,
                "dn_eff_per_k": D_TEMPERATURE,
                "n_group": N_GROUP,
                "heater_mw_per_pi": HEATER_MW_PER_PI,
            },
            "method": (
                "closed form: independent Gaussian knobs summed in the index, detuning taken "
                "as |N(0, sigma)|; yield = 2*Phi(t) - 1, percentile = 2.576*sigma"
            ),
            "note": (
                "sensitivities are order-of-magnitude fits for the 800 x 300 nm stack, "
                "not EM or fab data; the yield is a proxy because the knobs move every ring "
                "together and within-die gradient is not modelled"
            ),
        },
        "fwhm_nm": [float(value) for value in fwhm],
        "detuning": {
            "per_knob_nm": per_knob,
            "rss_sigma_nm": rss,
            "rss_sigma_over_fwhm": rss / float(fwhm[centre]),
            "worst_case_sum_nm": worst,
            "worst_case_over_fwhm": worst / float(fwhm[centre]),
            "sigma_nm": sigma,
            "sigma_over_fwhm": sigma / line_fwhm,
            "worst_line_nm": float(np.asarray(cfg.wavelengths_um[worst_line]) * 1e3),
        },
        "tuning": {
            "budget_mw": budget,
            "budget_effective_mw": effective,
            "mw_per_nm": mw_per_nm,
            "p50_mw": trim_p50,
            "p99_mw": trim_p99,
            "headroom": headroom,
        },
        "penalty_db": {
            "at_window": float(drop_penalty_db(window, line_fwhm)),
            "pre_tuning_p50": penalty_p50,
            "pre_tuning_p99": penalty_p99,
        },
        "yield": {
            "window_fwhm": WINDOW_FWHM,
            "pre_tuning": yield_pre,
            "post_tuning": yield_post,
            "z_pre_tuning": z_pre,
            "z_post_tuning": z_post,
        },
    }


__all__ = [
    "D_TEMPERATURE",
    "D_T_SIN",
    "D_T_TFLN",
    "D_WG_WIDTH",
    "HEATER_MW_PER_PI",
    "N_GROUP",
    "WINDOW_FWHM",
    "Z_P50_FOLDED",
    "Z_P99",
    "Variation",
    "detuning_nm",
    "drop_penalty_db",
    "folded_fraction",
    "fwhm_nm",
    "knob_sigmas",
    "report",
    "sigma_detuning_nm",
    "tuning_power_mw",
]
