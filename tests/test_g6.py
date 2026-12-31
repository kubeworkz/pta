"""Gate G6: the 2 % MVM limit and the EM-versus-surrogate kernel agreement."""

from __future__ import annotations

import numpy as np
import pytest

from pta import g6
from pta.cli import main
from pta.core import CoreModel, build_core


def _em_core(cfg, transmission: np.ndarray, backend: str = "tidy3d") -> CoreModel:
    base = build_core(cfg)
    n = cfg.N
    s_matrix = np.zeros((cfg.K, 2 * n, 2 * n), dtype=complex)
    s_matrix[:, n:, :n] = transmission
    s_matrix[:, :n, n:] = np.swapaxes(transmission, 1, 2)
    return CoreModel(
        freqs_hz=base.freqs_hz,
        s_matrix=s_matrix,
        weights=base.weights,
        phi_ref=base.phi_ref,
        alpha=base.alpha,
        backend=backend,
        density=base.density,
        design_lx=base.design_lx,
        design_ly=base.design_ly,
        dl_opt=base.dl_opt,
    )


def test_g6_rejects_an_analytic_core_even_when_it_matches_itself(cfg):
    report = g6.check_g6(build_core(cfg), cfg)
    assert report["em_extracted"] is False
    assert report["mvm_passes"] is True
    assert report["kernel_passes"] is True
    assert report["passes"] is False


def test_g6_rejects_a_core_with_old_random_weights(cfg):
    assert cfg.target_mode == "shared_hadamard"
    old_core = build_core(cfg.with_overrides(target_mode="random"), backend="tidy3d")
    with pytest.raises(g6.G6Error, match="do not match the configuration target matrices"):
        g6.check_g6(old_core, cfg)


def test_g6_cli_rejects_a_core_with_old_random_weights(cfg, tmp_path, capsys):
    assert cfg.target_mode == "shared_hadamard"
    path = build_core(
        cfg.with_overrides(target_mode="random"), backend="tidy3d"
    ).save(tmp_path / "old_random_core.npz")
    exit_code = main(["g6", "--core", str(path)])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.err.startswith("pta: error:")
    assert "core weights do not match the configuration target matrices" in captured.err
    assert "target_mode='shared_hadamard'" in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""


def test_g6_accepts_an_em_core_matching_the_surrogate(cfg):
    report = g6.check_g6(_em_core(cfg, build_core(cfg).transmission()), cfg)
    assert report["em_extracted"] is True
    assert report["mvm_worst_relative_error"] < g6.MVM_LIMIT
    assert report["phase_error_rad"] < 1e-12
    assert report["amplitude_error_db"] < 1e-9
    assert report["passes"] is True


def test_g6_fits_one_common_complex_scale_per_comb_line(cfg):
    transmission = build_core(cfg).transmission()
    scales = np.array(
        [2.0 * np.exp(0.7j), 0.5 * np.exp(-1.2j), 3.0 * np.exp(2.9j)]
    )
    report = g6.check_g6(
        _em_core(cfg, transmission * scales[:, None, None]), cfg
    )
    assert report["phase_error_rad"] < 1e-12
    assert report["amplitude_error_db"] < 1e-9
    assert report["passes"] is True


def test_g6_uses_the_two_percent_limit_not_ten_percent(cfg):
    transmission = build_core(cfg).transmission().copy()
    # On the shared Hadamard target, a two-entry change is only 1.77 % MVM error.
    # Use a balanced 2 % pattern: each entry stays inside the 0.2 dB kernel limit,
    # while the MVM error lands between the 2 % G6 limit and 10 %.
    checker = np.array(
        [[1, -1, 1, -1], [-1, 1, -1, 1], [1, -1, 1, -1], [-1, 1, -1, 1]],
        dtype=float,
    )
    transmission *= (1.0 + 0.02 * checker)[None, :, :]
    report = g6.check_g6(_em_core(cfg, transmission), cfg)
    assert g6.MVM_LIMIT < report["mvm_worst_relative_error"] < 0.10
    assert report["mvm_passes"] is False
    assert report["kernel_passes"] is True
    assert report["passes"] is False


def test_g6_fails_a_phase_error_over_sixty_mrad(cfg):
    transmission = build_core(cfg).transmission().copy()
    transmission[0, 0, 0] *= np.exp(1j * 0.09)
    report = g6.check_g6(_em_core(cfg, transmission), cfg)
    assert report["phase_error_rad"] > g6.PHASE_LIMIT_RAD
    assert report["phase_passes"] is False
    assert report["amplitude_passes"] is True
    assert report["passes"] is False


def test_g6_fails_an_amplitude_error_over_point_two_db(cfg):
    transmission = build_core(cfg).transmission().copy()
    transmission[0, 0, 0] *= 1.05  # +0.42 dB
    report = g6.check_g6(_em_core(cfg, transmission), cfg)
    assert report["amplitude_error_db"] > g6.AMPLITUDE_LIMIT_DB
    assert report["amplitude_passes"] is False
    assert report["phase_passes"] is True
    assert report["passes"] is False


def test_g6_cli_returns_nonzero_for_the_analytic_core(cfg, tmp_path, capsys):
    path = build_core(cfg).save(tmp_path / "core.npz")
    exit_code = main(["g6", "--core", str(path)])
    output = capsys.readouterr().out
    assert exit_code == 1
    assert "EM-extracted no" in output
    assert "Gate G6 FAIL" in output


def test_g6_cli_returns_zero_for_an_em_core(cfg, tmp_path, capsys):
    path = _em_core(cfg, build_core(cfg).transmission()).save(tmp_path / "core.npz")
    exit_code = main(["g6", "--core", str(path)])
    output = capsys.readouterr().out
    assert exit_code == 0
    assert "Gate G6 PASS" in output
