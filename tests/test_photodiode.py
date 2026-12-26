"""The photodiode baseline has to follow the drawn absorber and the baseline card.

These tests check the three formulas independently of the helpers that compute them: the
responsivity from the photon energy and the absorbed fraction, the parallel-plate junction
capacitance plus the pad, and the bulk-plus-perimeter dark current. They also hold the
model to the drawn geometry in ``blocks`` and check that the Verilog-A module carries the
same baseline numbers.
"""

from __future__ import annotations

import math

import pytest

from pta import blocks, photodiode, veriloga
from pta.config import AcceleratorConfig


def test_the_model_geometry_is_the_drawn_absorber():
    assert photodiode.ABSORBER_LENGTH_UM == pytest.approx(blocks.PD_ABSORBER_LENGTH_UM)
    assert photodiode.ABSORBER_WIDTH_UM == pytest.approx(2.0 * blocks.PD_HALF_HEIGHT_UM)
    geometry = photodiode.absorber_geometry()
    assert geometry == {
        "length_um": pytest.approx(14.0),
        "width_um": pytest.approx(4.8),
        "area_um2": pytest.approx(67.2),
        "perimeter_um": pytest.approx(37.6),
    }


def test_responsivity_follows_the_absorbed_fraction():
    cfg = AcceleratorConfig()
    length_m = photodiode.ABSORBER_LENGTH_UM * 1e-6
    alpha_m = cfg.pd_alpha_per_cm * 100.0
    absorbed = 1.0 - math.exp(-alpha_m * length_m)

    expected = (
        cfg.pd_coupling_efficiency
        * photodiode._Q
        * cfg.wavelengths_um[len(cfg.wavelengths_um) // 2]
        * 1e-6
        / (photodiode._H * photodiode._C)
        * absorbed
    )
    assert photodiode.absorbed_fraction(cfg) == pytest.approx(absorbed)
    assert photodiode.responsivity_a_per_w(cfg) == pytest.approx(expected)
    assert photodiode.responsivity_a_per_w(cfg) == pytest.approx(0.97, abs=0.02)
    # 1310 nm has a higher photon energy per watt but a smaller absorbed fraction here
    # only through alpha; with alpha fixed, R scales with wavelength.
    at_1310 = photodiode.responsivity_a_per_w(cfg, 1.31)
    assert at_1310 == pytest.approx(expected * 1.31 / 1.55)


def test_capacitance_is_the_parallel_plate_term_plus_the_pad():
    cfg = AcceleratorConfig()
    area_m2 = photodiode.ABSORBER_LENGTH_UM * photodiode.ABSORBER_WIDTH_UM * 1e-12
    thickness_m = cfg.pd_ge_thickness_um * 1e-6
    intrinsic = photodiode._EPS0 * cfg.pd_ge_eps_r * area_m2 / thickness_m
    expected = intrinsic + cfg.pd_pad_capacitance_ff * 1e-15

    assert photodiode.junction_capacitance_f(cfg) == pytest.approx(expected)
    model = photodiode.baseline(cfg)
    assert model["intrinsic_capacitance_ff"] * 1e-15 == pytest.approx(intrinsic)
    assert model["total_capacitance_ff"] == pytest.approx(expected * 1e15)
    assert model["total_capacitance_ff"] == pytest.approx(25.0, abs=0.2)


def test_dark_current_sums_bulk_and_perimeter_terms():
    cfg = AcceleratorConfig()
    area_cm2 = photodiode.ABSORBER_LENGTH_UM * photodiode.ABSORBER_WIDTH_UM * 1e-8
    perimeter_cm = 2.0 * (
        photodiode.ABSORBER_LENGTH_UM + photodiode.ABSORBER_WIDTH_UM
    ) * 1e-4
    expected = cfg.pd_bulk_dark_a_cm2 * area_cm2 + cfg.pd_perimeter_dark_a_cm * perimeter_cm

    assert photodiode.dark_current_a(cfg) == pytest.approx(expected)
    model = photodiode.baseline(cfg)
    assert model["dark_current_na"] * 1e-9 == pytest.approx(expected)
    assert model["dark_current_na"] == pytest.approx(44.32)
    assert model["bulk_dark_current_na"] == pytest.approx(6.72)
    assert model["perimeter_dark_current_na"] == pytest.approx(37.6)


def test_rc_bandwidth_and_cv2_energy_follow_the_total_capacitance():
    cfg = AcceleratorConfig()
    model = photodiode.baseline(cfg)
    total_f = model["total_capacitance_ff"] * 1e-15
    bandwidth = 1.0 / (2.0 * math.pi * cfg.pd_load_ohm * total_f) / 1e9
    energy_fj = 0.5 * total_f * cfg.pd_bias_v * cfg.pd_bias_v * 1e15

    assert model["rc_bandwidth_ghz"] == pytest.approx(bandwidth)
    assert model["rc_bandwidth_ghz"] == pytest.approx(127.1, abs=0.5)
    assert model["cv2_energy_fj"] == pytest.approx(energy_fj)
    assert model["status"] == "baseline"
    assert "not a measured or solved device" in model["source"]


def test_the_verilog_a_photodiode_carries_the_baseline_numbers():
    cfg = AcceleratorConfig()
    model = photodiode.baseline(cfg)
    text = veriloga.photodiode_module(cfg)

    assert "module pta_photodiode(OptIn_re, OptIn_im, P, N);" in text
    assert "I(P, N) <+ responsivity*p_opt + i_dark + c_j*ddt(V(P, N));" in text
    assert "p_opt = V(OptIn_re)*V(OptIn_re) + V(OptIn_im)*V(OptIn_im);" in text
    assert f"parameter real responsivity = {model['responsivity_a_per_w']:.17g};" in text
    assert f"parameter real c_j = {model['total_capacitance_ff'] * 1e-15:.17g};" in text
    assert f"parameter real i_dark = {model['dark_current_na'] * 1e-9:.17g};" in text
    assert "NOT a 50 ohm electrical interface" in text


def test_a_bad_wavelength_is_refused():
    cfg = AcceleratorConfig()
    with pytest.raises(ValueError, match="wavelength"):
        photodiode.baseline(cfg, wavelength_um=0.0)
