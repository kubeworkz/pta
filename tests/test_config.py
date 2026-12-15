from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from pta.config import AcceleratorConfig, load_config

#: The curated config the pipeline ships with: comments, alignment, flow-style lists.
CURATED = Path(__file__).resolve().parents[1] / "configs" / "pta.yaml"


def _copy_curated(tmp_path: Path) -> Path:
    path = tmp_path / "pta.yaml"
    path.write_text(CURATED.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    return path


def test_golden_build_dimensions(cfg):
    assert cfg.N == 4
    assert cfg.K == 3
    assert np.allclose(cfg.wavelengths_um, [1.545, 1.550, 1.555])


def test_derived_quantities(cfg):
    assert cfg.v_pi == pytest.approx(5.0)
    assert cfg.freqs_hz.shape == (3,)
    assert cfg.freqs_hz[0] == pytest.approx(299792458.0 / 1.545e-6, rel=1e-9)
    assert cfg.phi_ref.shape == (3,)
    assert cfg.nx == 450 and cfg.ny == 3100
    assert cfg.lane_pitch == pytest.approx(3 * 127.0 + 250.0)


def test_port_layout_is_centred(cfg):
    ys = [cfg.port_y(i) for i in range(cfg.N)]
    assert ys == pytest.approx([-6.0, -2.0, 2.0, 6.0])
    assert sum(ys) == pytest.approx(0.0)


def test_layer_lookup(cfg):
    assert cfg.layer("sin_core") == (1, 0)
    assert cfg.layer("exclude") == (99, 0)
    with pytest.raises(KeyError):
        cfg.layer("gold")


def test_override_validation(cfg):
    scaled = cfg.with_overrides(N=8, wavelengths_um=[1.54, 1.55])
    assert scaled.N == 8 and scaled.K == 2
    assert scaled.wg_width == cfg.wg_width

    with pytest.raises((TypeError, ValueError)):
        load_config(None, nonsense=1)
    with pytest.raises(ValueError):
        load_config(None, drc_min_width=1.0)


def test_yaml_round_trip(cfg, tmp_path):
    path = cfg.save(tmp_path / "cfg.yaml")
    loaded = load_config(path)
    assert loaded.to_dict() == cfg.to_dict()
    assert yaml.safe_load(path.read_text())["layers"]["sin_core"] == [1, 0]


def test_save_leaves_a_matching_file_byte_for_byte(tmp_path):
    """Saving the curated config it was loaded from must not rewrite a single byte."""
    path = _copy_curated(tmp_path)
    before = path.read_bytes()

    load_config(path).save(path)

    assert path.read_bytes() == before


def test_save_refuses_to_rewrite_a_file_with_different_values(tmp_path):
    """The curated file is hand-edited text: a disagreeing save must not replace it."""
    path = _copy_curated(tmp_path)
    before = path.read_bytes()

    with pytest.raises(FileExistsError, match=r"values differ for N, t_sin"):
        load_config(path).with_overrides(N=8, t_sin=0.25).save(path)

    assert path.read_bytes() == before


def test_save_reports_a_key_the_config_no_longer_has(tmp_path):
    """A stale key makes the file unloadable, so the refusal names it rather than dropping it."""
    path = _copy_curated(tmp_path)
    text = path.read_text(encoding="utf-8").replace("seed: 7\n", "seed: 7\nold_knob: 3\n")
    path.write_text(text, encoding="utf-8", newline="\n")

    with pytest.raises(FileExistsError, match=r"unknown keys old_knob"):
        AcceleratorConfig().save(path)

    assert "old_knob" in path.read_text(encoding="utf-8")


def test_save_overwrites_a_differing_file_when_asked(tmp_path):
    """``overwrite=True`` is the opt-in that replaces the file with a plain dump."""
    path = _copy_curated(tmp_path)

    load_config(path).with_overrides(N=8, t_sin=0.25).save(path, overwrite=True)

    reloaded = load_config(path)
    assert reloaded.N == 8 and reloaded.t_sin == 0.25
    text = path.read_text(encoding="utf-8")
    assert "\r" not in text
    assert not any(line.lstrip().startswith("#") for line in text.splitlines())


def test_defaults_are_independent():
    a, b = AcceleratorConfig(), AcceleratorConfig()
    a.layers["sin_core"] = (5, 0)
    assert b.layers["sin_core"] == (1, 0)
