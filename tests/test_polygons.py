from __future__ import annotations

from pathlib import Path

import gdstk
import numpy as np
import pytest

from pta import blocks, drc, layout, pdk, polygons
from pta.core import CoreModel, build_core, surrogate_density
from pta.polygons import density_to_polygons, polygon_area, simplify_closed

STEP100_CORE = Path(__file__).resolve().parents[1] / "artifacts" / "core_smatrix_shared_h4_step100.npz"


def test_polygons_are_inside_the_design_box(cfg):
    polygons = density_to_polygons(surrogate_density(cfg), cfg)
    assert len(polygons) > 5
    tolerance = 1e-6
    for points in polygons:
        array = np.asarray(points)
        assert array[:, 0].min() >= -cfg.design_lx / 2 - tolerance
        assert array[:, 0].max() <= cfg.design_lx / 2 + tolerance
        assert array[:, 1].min() >= -cfg.design_ly / 2 - tolerance
        assert array[:, 1].max() <= cfg.design_ly / 2 + tolerance


def test_fill_fraction_is_physical(cfg):
    polygons = density_to_polygons(surrogate_density(cfg), cfg)
    fraction = polygon_area(polygons) / (cfg.design_lx * cfg.design_ly)
    assert 0.2 < fraction < 0.8


def test_deterministic(cfg):
    first = density_to_polygons(surrogate_density(cfg), cfg)
    second = density_to_polygons(surrogate_density(cfg), cfg)
    assert len(first) == len(second)
    np.testing.assert_allclose(np.asarray(first[0]), np.asarray(second[0]))


def test_simplify_keeps_closed_shape():
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], dtype=float)
    kept = simplify_closed(square, 0.01)
    assert len(kept) >= 3
    assert kept[0].tolist() == [0, 0]
    assert kept[-1].tolist() == [0, 0]


@pytest.mark.skipif(not STEP100_CORE.exists(), reason="step-100 Meep core artifact is missing")
def test_step100_mask_repair_clears_defects_with_small_change(cfg, tmp_path):
    """The promoted map-164 mask goes from 3/3/19 DRC defects to zero with a small edit."""
    pdk.install(cfg)
    core = CoreModel.from_npz(STEP100_CORE)
    before = core.s_matrix.copy()
    report = {}
    component, _ = blocks.freeform_core(
        cfg,
        core,
        polygons.density_to_polygons(core.density, cfg),
        cfg.freqs_hz,
        repair_report=report,
    )
    assert (report["initial"]["width"], report["initial"]["gap"], report["initial"]["opening"]) == (3, 3, 19)
    assert (report["final"]["width"], report["final"]["gap"], report["final"]["opening"]) == (0, 0, 0)
    assert report["final"]["passes"] is True
    assert 0.0 < report["changed_area_um2"] < 0.3
    assert 0.0 < report["changed_fraction"] < 0.002
    assert report["disks_added"] > 0 and report["residuals_trimmed"] > 0
    np.testing.assert_array_equal(core.s_matrix, before)

    path = layout.export_gds(component, tmp_path / "core.gds")
    checked = drc.check_gds(
        path,
        cfg,
        rules="freeform",
        min_width=cfg.drc_freeform_um,
        min_gap=cfg.drc_freeform_um,
        width_method="erosion",
    )
    assert checked["passes"] is True
    assert (checked["width"]["count"], checked["gap"]["count"], checked["opening"]["count"]) == (0, 0, 0)


def test_clean_mask_and_smatrix_are_unchanged(cfg):
    """A clean core keeps its polygons and its S-matrix, with zero repair edits."""
    pdk.install(cfg)
    core = build_core(cfg)
    before = core.s_matrix.copy()
    report = {}
    blocks.freeform_core(
        cfg,
        core,
        polygons.density_to_polygons(core.density, cfg),
        cfg.freqs_hz,
        repair_report=report,
    )
    assert report["initial"]["passes"] is True
    assert report["final"] == report["initial"]
    assert report["rounds"] == 0
    assert report["disks_added"] == 0
    assert report["residuals_trimmed"] == 0
    assert report["changed_area_um2"] == 0.0
    assert report["changed_fraction"] == 0.0
    np.testing.assert_array_equal(core.s_matrix, before)

    clean = [gdstk.rectangle((0.0, 0.0), (2.0, 2.0)), gdstk.rectangle((2.3, 0.0), (4.3, 2.0))]
    baseline = drc.merge(clean)
    repaired, direct_report = polygons.repair_freeform_material(cfg, baseline)
    assert direct_report["initial"]["passes"] is True
    assert direct_report["rounds"] == 0
    assert direct_report["changed_area_um2"] == 0.0
    assert len(repaired) == len(baseline)
    assert sum(p.area() for p in repaired) == pytest.approx(sum(p.area() for p in baseline))
    difference = gdstk.boolean(repaired, baseline, "xor", precision=1e-3) or []
    assert sum(p.area() for p in difference) < 1e-9
