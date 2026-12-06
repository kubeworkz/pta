"""Process-variation margin: what fab, laser and heater tolerance do to the link.

The build is one nominal point. This module puts a distribution around it and reports what
survives: the process knobs are independent and enter the effective index linearly, so their
sigmas add in quadrature and the detuning of a ring against its line is a single Gaussian.
Detuning against a ring is an absolute value of that, i.e. a folded normal, which puts every
number in this report in closed form:

- inside a window of ``w``: ``P = 2*Phi(w/sigma) - 1``;
- at the 99th percentile: ``2.576*sigma``;
- at the median: ``0.674*sigma``.

There is nothing to sample, so there is no seed, no draw count and no averaging noise.

The coefficients and the tolerances are *assumptions*, and they live in a process card
(``configs/process.yaml``) rather than in this file, so an EM sweep of the cross-section or a
fab's corner data replaces a line of YAML instead of a constant. The defaults here are the
same placeholders, used when no card is on disk; the report echoes every number it used and
names the card under ``assumptions.source``.

The figure that matters is the mux, not the electronics: a ring at ``Q = 20000`` has a 77 pm
channel on a 5 nm comb grid, so a few nanometres of resonance drift is tens of linewidths and
the channel stops dropping unless a trimmer pulls it back.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .config import AcceleratorConfig

#: Repository root: this module is ``<root>/src/pta/variation.py``, so three parents up.
#: The card resolves against the repo, not the working directory, so ``pta metrics`` reports
#: the same margin from anywhere; an installed package has no ``configs/`` beside it, and the
#: report then says the card was missing instead of quietly using the placeholders.
REPO_ROOT = Path(__file__).resolve().parents[2]
#: The shipped card.
DEFAULT_PROCESS = REPO_ROOT / "configs" / "process.yaml"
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


class ProcessError(ValueError):
    """A process card cannot be read, or does not describe a process."""


@dataclass(frozen=True)
class Variation:
    """One-sigma tolerances, per knob, for a single shuttle.

    ``heater_efficiency`` is relative (a fraction of the nominal pi per 2.5 mW); it derates the
    trim budget by its own 1 sigma rather than being a seventh resonance term, which keeps the
    yield one folded normal instead of a ratio of two. The rest are absolute, in the unit
    their name carries.
    """

    wg_width_nm: float = 10.0
    t_sin_nm: float = 5.0
    t_tfln_nm: float = 5.0
    index: float = 1.0e-3
    laser_grid_nm: float = 0.010
    temperature_k: float = 1.0
    heater_efficiency: float = 0.05


#: Default sensitivities, used when a card omits a line (and by the tests).
_SENSITIVITY_DEFAULTS = {
    "dn_eff_per_um_width": 0.40,
    "dn_eff_per_um_sin": 0.15,
    "dn_eff_per_um_tfln": 0.02,
    "dn_eff_per_k": 1.5e-5,
}


@dataclass(frozen=True)
class Process:
    """A process card: the assumed sensitivities plus the tolerances they scale.

    Defaults are the shipped placeholders, so code paths without a card on disk behave the
    same as the repo root does; ``source`` records where the numbers came from.
    """

    dn_eff_per_um_width: float = _SENSITIVITY_DEFAULTS["dn_eff_per_um_width"]
    dn_eff_per_um_sin: float = _SENSITIVITY_DEFAULTS["dn_eff_per_um_sin"]
    dn_eff_per_um_tfln: float = _SENSITIVITY_DEFAULTS["dn_eff_per_um_tfln"]
    dn_eff_per_k: float = _SENSITIVITY_DEFAULTS["dn_eff_per_k"]
    tolerance: Variation = field(default_factory=Variation)
    source: str = "built-in placeholders"


def _number(card: Path, section: str, name: str, value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ProcessError(f"{card}: {section}.{name} is not a number: {value!r}") from None


def load_process(path: str | Path | None = None) -> Process:
    """Read a process card; ``None`` means the shipped :data:`DEFAULT_PROCESS`.

    The card is YAML with a ``sensitivity`` mapping and a ``tolerance`` mapping; anything
    else is ignored so the file can carry its own notes. An unknown entry inside either
    mapping is an error, not a silent default: a typo in a process card would otherwise
    read as a comfortable margin.
    """
    card = Path(path) if path is not None else DEFAULT_PROCESS
    if not card.exists():
        raise ProcessError(f"process card not found: {card}")
    loaded = yaml.safe_load(card.read_text(encoding="utf-8")) or {}
    if not isinstance(loaded, dict):
        raise ProcessError(f"{card} must contain a YAML mapping")

    sensitivity = loaded.get("sensitivity") or {}
    tolerance = loaded.get("tolerance") or {}
    tolerance_names = tuple(item.name for item in fields(Variation))
    for section, block, known in (
        ("sensitivity", sensitivity, tuple(_SENSITIVITY_DEFAULTS)),
        ("tolerance", tolerance, tolerance_names),
    ):
        if not isinstance(block, dict):
            raise ProcessError(f"{card}: {section} must be a mapping")
        unknown = set(block) - set(known)
        if unknown:
            raise ProcessError(f"{card}: unknown {section} entries: {sorted(unknown)}")

    values = dict(_SENSITIVITY_DEFAULTS)
    values.update(
        {name: _number(card, "sensitivity", name, value) for name, value in sensitivity.items()}
    )
    limits = asdict(Variation())
    limits.update(
        {name: _number(card, "tolerance", name, value) for name, value in tolerance.items()}
    )
    return Process(**values, tolerance=Variation(**limits), source=str(card))


def default_process() -> Process:
    """The repo's card when it is readable, else the placeholders plus a source that says so."""
    if DEFAULT_PROCESS.exists():
        return load_process(DEFAULT_PROCESS)
    return replace(Process(), source=f"built-in placeholders (no card at {DEFAULT_PROCESS})")


def fwhm_nm(cfg: AcceleratorConfig) -> np.ndarray:
    """Linewidth of each mux channel, ``lambda / Q``."""
    return np.asarray(cfg.wavelengths_um, dtype=float) * 1e3 / cfg.ring_q


def fsr_nm(cfg: AcceleratorConfig, wavelength_um: float | None = None) -> float:
    """Free spectral range of a mux ring, ``lambda**2 / (n_g * 2*pi*R)``, in nm.

    ``N_GROUP`` is the same group index the detuning arithmetic here already uses, so the FSR
    follows from the radius the floorplan draws rather than from a comment: at 1.55 um with
    R = 12 um it is 14.58 nm. ``configs/pta.yaml`` claimed "~17 nm" for years, which is what
    a radius of 10.3 um would give, so the figure is computed here and reported beside the
    channel width it has to clear.

    ``wavelength_um`` defaults to the centre of the comb, so the caller does not have to pick
    a line: the FSR varies by ~2 % across the 10 nm span, far below its own slack.
    """
    centre = (
        float(np.mean(np.asarray(cfg.wavelengths_um, dtype=float)))
        if wavelength_um is None
        else float(wavelength_um)
    )
    return centre**2 / (N_GROUP * 2.0 * np.pi * cfg.ring_radius_um) * 1e3


def knob_sigmas(process: Process) -> dict[str, float]:
    """One-sigma effective-index change each physical knob contributes.

    Widths and thicknesses are given in nm and the sensitivities per um, so the 1e-3 converts.
    """
    tolerance = process.tolerance
    return {
        "wg_width": process.dn_eff_per_um_width * tolerance.wg_width_nm * 1e-3,
        "t_sin": process.dn_eff_per_um_sin * tolerance.t_sin_nm * 1e-3,
        "t_tfln": process.dn_eff_per_um_tfln * tolerance.t_tfln_nm * 1e-3,
        "index": tolerance.index,
        "temperature": process.dn_eff_per_k * tolerance.temperature_k,
    }


def detuning_nm(cfg: AcceleratorConfig, delta_n_eff: np.ndarray) -> np.ndarray:
    """Resonance shift for an index change, ``dlambda = lambda * dn / n_g``.

    Shape is ``(draws, K)`` for an array of index changes: every comb line shifts by its own
    wavelength.
    """
    wavelength_nm = np.asarray(cfg.wavelengths_um, dtype=float) * 1e3
    return np.multiply.outer(np.asarray(delta_n_eff, dtype=float), wavelength_nm) / N_GROUP


def shift_per_unit_nm(cfg: AcceleratorConfig, process: Process) -> dict[str, float]:
    """Linewidths of resonance shift per unit of each knob.

    This is the coefficient-free form of the table: it survives a revision of the
    sensitivities, because a reader scales it by whatever their own EM or fab number is.
    """
    fwhm = float(np.mean(fwhm_nm(cfg)))
    wavelength_nm = float(np.mean(np.asarray(cfg.wavelengths_um, dtype=float) * 1e3))
    per_nm_of_shift = {
        "wg_width_nm": process.dn_eff_per_um_width * 1e-3,
        "t_sin_nm": process.dn_eff_per_um_sin * 1e-3,
        "t_tfln_nm": process.dn_eff_per_um_tfln * 1e-3,
        "index_1e3": 1.0e-3,
        "temperature_k": process.dn_eff_per_k,
    }
    return {
        name: wavelength_nm * delta_n / N_GROUP / fwhm
        for name, delta_n in per_nm_of_shift.items()
    }


def sigma_detuning_nm(cfg: AcceleratorConfig, process: Process) -> np.ndarray:
    """One-sigma detuning of each line: the index terms and the laser grid in quadrature."""
    sigma_index = math.sqrt(sum(value * value for value in knob_sigmas(process).values()))
    wavelength_nm = np.asarray(cfg.wavelengths_um, dtype=float) * 1e3
    return np.sqrt(
        (wavelength_nm * sigma_index / N_GROUP) ** 2
        + process.tolerance.laser_grid_nm**2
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
    heater_mw: float | None = None,
    process: Process | None = None,
    variation: Variation | None = None,
    budget_source: str = "caller-supplied budget",
) -> dict[str, Any]:
    """Nominal-point-relative margin: detuning, trim power and yield, all in closed form.

    ``heater_mw`` is the power the design budgets per trimmer, and ``None`` means the
    configuration's ``trim_budget_mw`` -- the same number the energy model charges, so the
    table and the margin cannot disagree; ``budget_source`` is echoed so the report says
    which of the two it used. The yield is the probability that the worst line can be pulled
    back inside :data:`WINDOW_FWHM` of a linewidth for no more than that budget, derated by
    the trimmer efficiency 1 sigma. ``variation`` overrides the card's tolerance block, which
    is what the tests do.
    """
    process = process or default_process()
    if heater_mw is None:
        heater_mw = cfg.trim_budget_mw
        budget_source = "configuration: trim_budget_mw"
    if variation is not None:
        process = replace(process, tolerance=variation)
    tolerance = process.tolerance

    sigmas = knob_sigmas(process)
    fwhm = fwhm_nm(cfg)

    # The worst line is the one with the most detuning; lines differ only by their wavelength.
    per_line = sigma_detuning_nm(cfg, process)
    worst_line = int(np.argmax(per_line))
    sigma = float(per_line[worst_line])
    line_fwhm = float(fwhm[worst_line])

    centre = len(cfg.wavelengths_um) // 2
    centre_nm = float(np.asarray(cfg.wavelengths_um[centre], dtype=float) * 1e3)
    per_knob = {name: centre_nm * value / N_GROUP for name, value in sigmas.items()}
    rss = math.sqrt(sum(value * value for value in per_knob.values()))
    worst = sum(per_knob.values())

    budget = float(heater_mw)
    # The trimmer's phase per mW has its own tolerance; derating the budget by its 1 sigma
    # keeps the criterion a single folded normal instead of a ratio of two distributions.
    effective = max(0.0, budget * (1.0 - tolerance.heater_efficiency))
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
            "source": process.source,
            "sigma": asdict(tolerance),
            "sensitivity": {
                name: getattr(process, name) for name in _SENSITIVITY_DEFAULTS
            },
            "method": (
                "closed form: independent Gaussian knobs summed in the index, detuning taken "
                "as |N(0, sigma)|; yield = 2*Phi(t) - 1, percentile = 2.576*sigma"
            ),
            "note": (
                "defaults in configs/process.yaml are order-of-magnitude placeholders, not EM "
                "or fab data; the yield is a proxy because the knobs move every ring together "
                "and within-die gradient is not modelled"
            ),
        },
        "fwhm_nm": [float(value) for value in fwhm],
        "linewidths_per_unit": shift_per_unit_nm(cfg, process),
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
            "budget_source": budget_source,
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
    "DEFAULT_PROCESS",
    "REPO_ROOT",
    "HEATER_MW_PER_PI",
    "N_GROUP",
    "WINDOW_FWHM",
    "Z_P50_FOLDED",
    "Z_P99",
    "Process",
    "ProcessError",
    "Variation",
    "default_process",
    "detuning_nm",
    "drop_penalty_db",
    "folded_fraction",
    "fwhm_nm",
    "knob_sigmas",
    "load_process",
    "report",
    "shift_per_unit_nm",
    "sigma_detuning_nm",
    "tuning_power_mw",
]
