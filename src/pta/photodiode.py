"""Baseline photodiode model from the drawn absorber geometry.

The hybrid cells carry two on-die photodiodes per lane. Their drawn absorber is 14 um long
and 4.8 um wide (``blocks.PD_ABSORBER_LENGTH_UM`` and ``2 * blocks.PD_HALF_HEIGHT_UM``);
the intrinsic Ge thickness is not drawn, so it is a baseline input in the config. This
module turns those dimensions and the config's material numbers into the rough device
figures a bench or circuit simulation needs:

* **Responsivity** ``R = eta_c * q*lambda/(h*c) * (1 - exp(-alpha*L))`` in A/W, using the
  centre comb wavelength and the absorption coefficient ``alpha`` in cm^-1.
* **Junction capacitance** ``C_j = eps_0*eps_Ge*(W*L)/d_eff + C_pad`` in F, with the
  intrinsic Ge thickness used as ``d_eff`` at the baseline reverse bias. The voltage
  dependence of the depletion width is not modelled yet.
* **Dark current** ``I_dark = J_bulk*(W*L) + J_perim*2*(W+L)`` in A, from bulk generation
  over the junction area plus sidewall generation on its perimeter.
* **RC bandwidth** and **CV^2 energy** from the total capacitance, the baseline load
  resistance, the bias and the total capacitance, for comparison with the link model.

``status: baseline`` travels with the result. These are rough estimates from the geometry
and the rule-of-thumb card, not measured or solved device data. The bench blockers for
responsivity, capacitance and dark current stay open until a measurement or a TCAD/compact
model replaces them.
"""

from __future__ import annotations

from typing import Any

from .config import AcceleratorConfig

#: Elementary charge, C; Planck constant, J*s; speed of light, m/s; vacuum permittivity, F/m.
_Q = 1.602176634e-19
_H = 6.62607015e-34
_C = 299792458.0
_EPS0 = 8.8541878128e-12

#: Drawn absorber dimensions, um. Keep in step with ``blocks.PD_ABSORBER_LENGTH_UM`` and
#: ``2 * blocks.PD_HALF_HEIGHT_UM``; ``tests/test_photodiode.py`` checks the match.
ABSORBER_LENGTH_UM = 14.0
ABSORBER_WIDTH_UM = 4.8

#: The result carries this tag so no reader mistakes the estimate for a solved device.
STATUS = "baseline"

SOURCE = (
    "baseline approximation from the drawn {length:g} x {width:g} um absorber and the "
    "material card in configs/pta.yaml; not a measured or solved device"
)


def absorber_geometry() -> dict[str, float]:
    """The drawn bounding box: length, width, area and perimeter of the absorber."""
    length = ABSORBER_LENGTH_UM
    width = ABSORBER_WIDTH_UM
    return {
        "length_um": length,
        "width_um": width,
        "area_um2": length * width,
        "perimeter_um": 2.0 * (length + width),
    }


def _wavelength_um(cfg: AcceleratorConfig, wavelength_um: float | None) -> float:
    if wavelength_um is not None:
        value = float(wavelength_um)
    else:
        values = list(cfg.wavelengths_um)
        value = float(values[len(values) // 2])
    if value <= 0.0:
        raise ValueError(f"photodiode wavelength must be positive, got {value!r}")
    return value


def absorbed_fraction(cfg: AcceleratorConfig, length_um: float = ABSORBER_LENGTH_UM) -> float:
    """Fraction of light absorbed over ``length_um`` at the config's absorption coefficient."""
    alpha_per_m = float(cfg.pd_alpha_per_cm) * 100.0
    return float(1.0 - pow(2.718281828459045, -alpha_per_m * float(length_um) * 1e-6))


def responsivity_a_per_w(
    cfg: AcceleratorConfig, wavelength_um: float | None = None
) -> float:
    """``eta_c * q*lambda/(h*c) * (1 - exp(-alpha*L))`` at the operating wavelength."""
    wavelength = _wavelength_um(cfg, wavelength_um)
    wavelength_m = wavelength * 1e-6
    quantum = _Q * wavelength_m / (_H * _C)
    return float(
        float(cfg.pd_coupling_efficiency)
        * quantum
        * absorbed_fraction(cfg, ABSORBER_LENGTH_UM)
    )


def junction_capacitance_f(cfg: AcceleratorConfig) -> float:
    """``eps_0*eps_Ge*(W*L)/d_eff + C_pad`` with d_eff at the baseline bias, in farads."""
    geometry = absorber_geometry()
    area_m2 = geometry["area_um2"] * 1e-12
    thickness_m = float(cfg.pd_ge_thickness_um) * 1e-6
    if thickness_m <= 0.0:
        raise ValueError("pd_ge_thickness_um must be positive")
    intrinsic = _EPS0 * float(cfg.pd_ge_eps_r) * area_m2 / thickness_m
    pad = float(cfg.pd_pad_capacitance_ff) * 1e-15
    return float(intrinsic + pad)


def dark_current_a(cfg: AcceleratorConfig) -> float:
    """``J_bulk*(W*L) + J_perim*2*(W+L)`` in amperes."""
    geometry = absorber_geometry()
    area_cm2 = geometry["area_um2"] * 1e-8
    perimeter_cm = geometry["perimeter_um"] * 1e-4
    return float(
        float(cfg.pd_bulk_dark_a_cm2) * area_cm2
        + float(cfg.pd_perimeter_dark_a_cm) * perimeter_cm
    )


def baseline(
    cfg: AcceleratorConfig, wavelength_um: float | None = None
) -> dict[str, Any]:
    """The baseline photodiode figures, ready for ``host_interface.json``."""
    geometry = absorber_geometry()
    wavelength = _wavelength_um(cfg, wavelength_um)
    fraction = absorbed_fraction(cfg)
    responsivity = responsivity_a_per_w(cfg, wavelength)
    capacitance = junction_capacitance_f(cfg)
    pad_cap = float(cfg.pd_pad_capacitance_ff) * 1e-15
    intrinsic_cap = capacitance - pad_cap
    current = dark_current_a(cfg)
    geometry_values = {
        "length_um": geometry["length_um"],
        "width_um": geometry["width_um"],
        "thickness_um": float(cfg.pd_ge_thickness_um),
        "area_um2": geometry["area_um2"],
        "perimeter_um": geometry["perimeter_um"],
    }
    bulk_current = float(cfg.pd_bulk_dark_a_cm2) * geometry["area_um2"] * 1e-8
    perimeter_current = float(cfg.pd_perimeter_dark_a_cm) * geometry["perimeter_um"] * 1e-4
    load = float(cfg.pd_load_ohm)
    bandwidth_ghz = 1.0 / (2.0 * 3.141592653589793 * load * capacitance) / 1e9
    bias = float(cfg.pd_bias_v)
    return {
        "status": STATUS,
        "source": SOURCE.format(
            length=geometry["length_um"], width=geometry["width_um"]
        ),
        "geometry": geometry_values,
        "inputs": {
            "wavelength_um": wavelength,
            "alpha_per_cm": float(cfg.pd_alpha_per_cm),
            "coupling_efficiency": float(cfg.pd_coupling_efficiency),
            "ge_eps_r": float(cfg.pd_ge_eps_r),
            "thickness_um": float(cfg.pd_ge_thickness_um),
            "pad_capacitance_ff": float(cfg.pd_pad_capacitance_ff),
            "bulk_dark_a_cm2": float(cfg.pd_bulk_dark_a_cm2),
            "perimeter_dark_a_cm": float(cfg.pd_perimeter_dark_a_cm),
            "bias_v": bias,
            "load_ohm": load,
        },
        "absorbed_fraction": fraction,
        "responsivity_a_per_w": responsivity,
        "intrinsic_capacitance_ff": intrinsic_cap * 1e15,
        "pad_capacitance_ff": pad_cap * 1e15,
        "total_capacitance_ff": capacitance * 1e15,
        "bulk_dark_current_na": bulk_current * 1e9,
        "perimeter_dark_current_na": perimeter_current * 1e9,
        "dark_current_na": current * 1e9,
        "rc_bandwidth_ghz": bandwidth_ghz,
        "cv2_energy_fj": 0.5 * capacitance * bias * bias * 1e15,
    }
