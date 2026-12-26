"""Pin the flat kernel scaling: ENOB must not fall with N, and the doc must match.

``core.py`` builds ``S = alpha_scale * W`` from unit-spectral-norm targets, so
passivity bounds ``||S||_2 = 0.45`` at every N and the ``1/sqrt(N)`` per-element
amplitude already sits inside ``W``. The sweep's old ``0.9/sqrt(N)`` kernel shrank
on top of that, so its ENOB fell from 7.68 to 6.68 bits at 16 × 16 while
``metrics.evaluate`` read 7.68. These tests pin the flat law and the documented
sweep's agreement with the model, so neither can regress silently.
"""

from __future__ import annotations

import itertools
import json
import math

import numpy as np
import pytest

from conftest import DOCS, load_fence
from pta import layout, metrics
from pta.config import AcceleratorConfig


def _wavelengths(k: int) -> tuple[float, ...]:
    return tuple(float(w) for w in np.linspace(1.535, 1.565, k))


def _metrics(cfg, n: int, k: int, baud_ghz: float, laser_mw: float):
    overrides = dict(
        N=n,
        wavelengths_um=_wavelengths(k),
        baud_ghz=baud_ghz,
        laser_mw_per_line=laser_mw,
    )
    return metrics.evaluate(cfg.with_overrides(**overrides))


def test_enob_does_not_fall_with_n_at_a_fixed_per_line_laser_power(cfg):
    """At 4 mW per line, ENOB must be the same at 4 × 4, 16 × 16 and 32 × 32.

    The lane's N contributions add back to ``alpha^2 * P_lane`` at each detector,
    so a larger core lowers TOPS/W (more trimmers, more RF) but not the bits.
    """
    sizes = ((4, 3), (16, 8), (32, 16))
    for baud_ghz, documented_enob in ((25.0, 7.68), (40.0, 7.34)):
        points = [_metrics(cfg, n, k, baud_ghz, 4.0) for n, k in sizes]
        for (n, _), point in zip(sizes, points):
            np.testing.assert_allclose(
                point["enob_bits"],
                points[0]["enob_bits"],
                rtol=0.0,
                atol=1e-12,
                err_msg=f"ENOB at {n} × {n} must not fall below the 4 × 4 ENOB at {baud_ghz:g} GBd",
            )
        np.testing.assert_allclose(
            points[0]["enob_bits"],
            documented_enob,
            rtol=0.0,
            atol=1e-2,
            err_msg=f"docs/pta-tiny3d.md documents {documented_enob} bits at {baud_ghz:g} GBd",
        )


def test_documented_sweep_matches_metrics_at_every_size(cfg):
    """The doc's sweep must use the same flat kernel as ``metrics.evaluate``.

    It used its own ``min(0.65, 0.9/sqrt(N))`` and read 6.68 bits at 16 × 16
    where the model read 7.68, so the doc published two different ENOB curves.
    """
    sweep = load_fence(DOCS / "pta-tiny3d.md", "def compute_design_point(", "compute_design_point")
    sizes = ((4, 3), (16, 8), (32, 16))

    documented_alpha = AcceleratorConfig(N=32, wavelengths_um=_wavelengths(16)).alpha_scale
    np.testing.assert_allclose(
        documented_alpha,
        cfg.alpha_scale,
        rtol=0.0,
        atol=1e-12,
        err_msg="the doc's sweep must use the config's flat alpha_scale, not a 1/sqrt(N) kernel",
    )

    for baud_ghz in (25.0, 40.0):
        for n, k in sizes:
            documented = sweep(N=n, K=k, laser_mw_per_line=4.0, baud_rate_ghz=baud_ghz)
            model = _metrics(cfg, n, k, baud_ghz, 4.0)
            np.testing.assert_allclose(
                documented["power_w"],
                model["power_w"]["total"],
                rtol=0.0,
                atol=5e-3,
                err_msg=f"wall-plug power at {n} × {n} / {k}, {baud_ghz:g} GBd",
            )
            np.testing.assert_allclose(
                documented["tops_per_w"],
                model["tops_per_w"],
                rtol=0.0,
                atol=5e-3,
                err_msg=f"TOPS/W at {n} × {n} / {k}, {baud_ghz:g} GBd",
            )
            np.testing.assert_allclose(
                documented["enob"],
                model["enob_bits"],
                rtol=0.0,
                atol=2e-3,
                err_msg=f"ENOB at {n} × {n} / {k}, {baud_ghz:g} GBd",
            )

    # The 5.19 / 10.39 TOPS/W curve in the docs is the 40 GBd, 4 mW-per-line row.
    for (n, k), documented_tops_per_w in (((16, 8), 5.19), ((32, 16), 10.39)):
        point = sweep(N=n, K=k, laser_mw_per_line=4.0, baud_rate_ghz=40.0)
        np.testing.assert_allclose(
            point["tops_per_w"],
            documented_tops_per_w,
            rtol=0.0,
            atol=5e-3,
            err_msg=f"docs/pta-tiny3d.md documents {documented_tops_per_w} TOPS/W at {n} × {n}",
        )


def test_documented_frontier_keeps_the_below_4mw_optimum():
    """The frontier's 14.58 TOPS/W at 6.54 bits and its N ≈ 33–66 knee are claims.

    ``docs/pta-tiny3d.md`` says the frontier extends below the 4 mW row to 14.58
    TOPS/W at 6.54 bits, where 15–30 TOPS/W lands at N ≈ 33–66 at 40 GBd.
    Pinning it keeps the sweep from silently losing the sub-4 mW optimum the doc
    now quotes.
    """
    doc = DOCS / "pta-tiny3d.md"
    needle = "def compute_design_point("
    point = load_fence(doc, needle, "compute_design_point")
    frontier = load_fence(doc, needle, "extract_pareto_frontier")

    grid = [
        point(N=n, K=k, laser_mw_per_line=float(mw), baud_rate_ghz=40.0)
        for n, k, mw in itertools.product((4, 8, 16, 32), (4, 8, 16), np.geomspace(0.25, 25.0, 25))
    ]
    front = frontier(grid)
    feasible = [candidate for candidate in front if candidate["enob"] >= 6.5]
    best = max(feasible, key=lambda candidate: candidate["tops_per_w"])

    assert (best["N"], best["K"]) == (32, 16)
    assert best["laser_mw"] < 4.0, "the documented optimum sits below the 4 mW row"
    np.testing.assert_allclose(
        best["tops_per_w"],
        14.58,
        rtol=0.0,
        atol=1e-2,
        err_msg="docs/pta-tiny3d.md quotes 14.58 TOPS/W at 6.54 bits",
    )
    np.testing.assert_allclose(
        best["enob"],
        6.54,
        rtol=0.0,
        atol=1e-2,
        err_msg="docs/pta-tiny3d.md quotes 6.54 bits for the 14.58 TOPS/W point",
    )
    # TOPS/W scales as N (power grows with N, TOPS with N²), so per-N is flat
    # and the 15–30 TOPS/W knee is N ≈ 15 / per-N to 30 / per-N.
    per_n = best["tops_per_w"] / best["N"]
    np.testing.assert_allclose(15.0 / per_n, 33.0, rtol=0.0, atol=0.5)
    np.testing.assert_allclose(30.0 / per_n, 66.0, rtol=0.0, atol=1.0)


def test_documented_knee_holds_at_4_and_1p5_mw_per_line(cfg):
    """The N ≈ 46–92 and 35–69 knee is read from cores, not extrapolated.

    ``docs/pta-tiny3d.md`` sizes the 15–30 TOPS/W target as N ≈ 46–92 at 4 mW
    per line and N ≈ 35–69 at the 1.5 mW per line that still clears 6.72 bits,
    where 32 × 32 reaches 13.91 TOPS/W at 40 GBd. Dividing that one row's
    TOPS/W by N only inferred the range, so these rows evaluate
    ``metrics.evaluate`` at the documented cores themselves: 15 TOPS/W is
    crossed between 46 and 47 and 30 between 92 and 93 at 4 mW, so the nearest
    integer to the 92.38 crossing is 92 and it reads 29.88, and 15 and 30 are
    crossed between 34 and 35 and between 69 and 70 at 1.5 mW. The documented N
    bracket the crossings, reading 14.94 / 29.88 and 15.21 / 29.99 TOPS/W.
    """
    row = {
        (laser_mw, n): _metrics(cfg, n, 16, 40.0, laser_mw)
        for laser_mw, ns in ((4.0, (46, 47, 92, 93)), (1.5, (34, 35, 69, 70)))
        for n in ns
    }

    for laser_mw, below_n, at_n, target in (
        (4.0, 46, 47, 15.0),
        (4.0, 92, 93, 30.0),
        (1.5, 34, 35, 15.0),
        (1.5, 69, 70, 30.0),
    ):
        below = row[(laser_mw, below_n)]["tops_per_w"]
        at = row[(laser_mw, at_n)]["tops_per_w"]
        assert below < target < at, (
            f"{target:g} TOPS/W must be crossed between N = {below_n} and"
            f" {at_n} at {laser_mw:g} mW per line, not {below:.2f}–{at:.2f}"
        )

    np.testing.assert_allclose(row[(4.0, 46)]["tops_per_w"], 14.94, rtol=0.0, atol=1e-2)
    np.testing.assert_allclose(row[(4.0, 92)]["tops_per_w"], 29.88, rtol=0.0, atol=1e-2)
    np.testing.assert_allclose(row[(1.5, 35)]["tops_per_w"], 15.21, rtol=0.0, atol=1e-2)
    np.testing.assert_allclose(row[(1.5, 69)]["tops_per_w"], 29.99, rtol=0.0, atol=1e-2)
    for n in (35, 69):
        np.testing.assert_allclose(row[(1.5, n)]["enob_bits"], 6.72, rtol=0.0, atol=1e-2)


def test_the_pareto_sweep_varies_electrode_length(cfg):
    """The sweep's fourth axis: each point states the V_pi and RF power it was evaluated at."""
    points = metrics.pareto_sweep(
        cfg, sizes=(4,), channels=(3,), laser_mw=(4.0,), lengths_mm=(5.0, 10.0, 20.0)
    )

    assert len(points) == 3
    assert [point["mod_length_mm"] for point in points] == [5.0, 10.0, 20.0]
    for point in points:
        assert point["v_pi_v"] == pytest.approx(cfg.v_pi_l / point["mod_length_mm"] * 10.0)
        pairs = point["N"] * point["K"]
        assert point["rf_drive_w"] == pytest.approx(
            pairs * (0.35 * point["v_pi_v"]) ** 2 / 50.0
        )


@pytest.mark.parametrize(
    ("lane_count", "length"),
    [(4, 5.0), (4, 20.0), (2, 5.0), (2, 20.0)],
)
def test_the_die_envelope_matches_the_build_it_models(cfg, tmp_path, lane_count, length):
    """The sweep costs area from arithmetic, so the floorplan has to agree with it.

    Both axes the formula is built from are covered: the electrode length stretches x, and
    the lane count fed the ``lane_pitch`` term in the height. A floorplan change that is not
    mirrored in ``layout.die_envelope_um`` fails here rather than mis-costing the sweep.
    """
    from pta import layout, pipeline

    built = cfg.with_overrides(
        N=lane_count,
        mod_length_mm=length,
        artifacts_dir=tmp_path / f"N{lane_count}_L{length:g}",
    )
    pipeline.run_pipeline(built, run_drc=False)
    bounds = json.loads(built.path("layout").read_text(encoding="utf-8"))["bounds_um"]
    envelope = layout.die_envelope_um(built)

    assert envelope["width_um"] == pytest.approx(bounds["width"], abs=1e-6)
    assert envelope["height_um"] == pytest.approx(bounds["height"], abs=1e-6)


def test_the_31_lane_envelope_matches_the_layout_build(cfg, tmp_path):
    """The 31-lane bank's die envelope must match the layout it costs.

    This builds the layout directly instead of running the full pipeline: the pipeline's
    31-lane circuit solve and hand-off files add about 95 seconds without changing the
    geometry this check covers.
    """
    from pta import core, layout, polygons

    # Build on the shipped 31-lane region (configs/pta_31lane.yaml), not the golden 20 um one.
    built = cfg.with_overrides(
        N=31,
        design_ly=124.0,
        feature_sigma_um=1.2,
        artifacts_dir=tmp_path / "N31",
    )
    core_model = core.build_core(built)
    polygons_um = polygons.density_to_polygons(core_model.density, built)
    result = layout.build_chip(built, core_model, polygons_um, built.freqs_hz)
    width = result.bounds[2] - result.bounds[0]
    height = result.bounds[3] - result.bounds[1]
    envelope = layout.die_envelope_um(built)

    assert envelope["width_um"] == pytest.approx(width, abs=1e-6)
    assert envelope["height_um"] == pytest.approx(height, abs=1e-6)


def _brute_force_dies(width, height, radius, step=0.5):
    """Independent placement count: every die's corners are tested one by one.

    The shipped function counts a row from a closed-form half-width; this re-derives the same
    rows by checking each die's four corners against the circle, on a 0.5 mm phase grid, so a
    rounding slip in the closed form shows up as a disagreement.
    """
    best = 0
    for w, h in ((width, height), (height, width)):
        for phase in range(max(1, int(round(h / step)))):
            y = -radius + phase * step
            count = 0
            while y + h <= radius + 1e-9:
                half = math.sqrt(max(0.0, radius**2 - max(abs(y), abs(y + h)) ** 2))
                x = -half
                while x + w <= half + 1e-9:
                    corners = ((x, y), (x + w, y), (x, y + h), (x + w, y + h))
                    if all(cx * cx + cy * cy <= radius * radius + 1e-9 for cx, cy in corners):
                        count += 1
                    x += w
                y += h
            best = max(best, count)
    return best


def test_the_die_count_is_a_placement_and_not_a_square_grid(cfg):
    """The count must be dies the wafer can hold, and none left behind either."""
    from pta import layout

    radius = layout.WAFER_DIAMETER_MM / 2.0 - layout.WAFER_EDGE_EXCLUSION_MM
    for width, height in ((11.819, 2.195), (26.819, 2.195), (5.0, 5.0)):
        count = layout.dies_per_wafer(width, height)
        brute = _brute_force_dies(width, height, radius)

        # No die the wafer cannot hold, and no arrangement worth a tenth left on the table.
        assert count <= brute
        assert count >= 0.9 * brute
        # A square grid drawn around the wafer cannot be built: it overcounts.
        assert count < int((2 * radius) // width) * int((2 * radius) // height)
        assert count < math.pi * radius**2 / (width * height)


def test_the_sweep_costs_the_electrode_area(cfg):
    """A longer modulator is cheaper on power and dearer on silicon: the sweep states both."""
    short, long_ = metrics.pareto_sweep(
        cfg, sizes=(4,), channels=(3,), laser_mw=(4.0,), lengths_mm=(5.0, 20.0)
    )

    assert long_["die_width_mm"] - short["die_width_mm"] == pytest.approx(15.0)
    assert long_["die_area_mm2"] == pytest.approx(
        short["die_area_mm2"] + 15.0 * short["die_height_mm"]
    )
    assert long_["tops_per_w"] > short["tops_per_w"]
    assert long_["tops_per_w_per_mm2"] < short["tops_per_w_per_mm2"]
    assert long_["dies_per_200mm_wafer"] < short["dies_per_200mm_wafer"]
    # The count travels with the statement of what it counts; a bare number is unreadable.
    for point in (short, long_):
        assert point["die_count_basis"] == layout.DIE_COUNT_BASIS
        assert "corner" in point["die_count_basis"]


def test_the_electrode_trade_the_integration_artifact_quotes_is_the_models(cfg):
    """The artifact's §3 claims are pinned here, since nothing can reparse the artifact itself.

    It says 20 mm is 2.26x wider, 422 dies against 1025, 41 % and 0.0205 against 0.0342
    TOPS/W/mm^2. Those are one model run away from drifting, so they are asserted against the
    sweep; a change to the envelope, the placement or the power model fails here.
    """
    short, long_ = metrics.pareto_sweep(
        cfg, sizes=(4,), channels=(3,), laser_mw=(4.0,), lengths_mm=(5.0, 20.0)
    )

    assert long_["die_width_mm"] / short["die_width_mm"] == pytest.approx(2.26, abs=0.01)
    assert short["dies_per_200mm_wafer"] == 1025
    assert long_["dies_per_200mm_wafer"] == 422
    assert 100.0 * long_["dies_per_200mm_wafer"] / short["dies_per_200mm_wafer"] == pytest.approx(
        41.0, abs=0.5
    )
    assert short["tops_per_w_per_mm2"] == pytest.approx(0.0342, abs=5e-5)
    assert long_["tops_per_w_per_mm2"] == pytest.approx(0.0205, abs=5e-5)


def test_a_longer_electrode_buys_drive_power_with_area(cfg):
    """V_pi falls as 1/L and the RF power as 1/L^2: 20 mm is a quarter of 5 mm's voltage."""
    short, long_ = metrics.pareto_sweep(
        cfg, sizes=(4,), channels=(3,), laser_mw=(4.0,), lengths_mm=(5.0, 20.0)
    )

    assert short["rf_drive_w"] == pytest.approx(0.735, abs=0.005)
    assert long_["v_pi_v"] == pytest.approx(short["v_pi_v"] / 4.0)
    assert long_["rf_drive_w"] == pytest.approx(short["rf_drive_w"] / 16.0)
    assert long_["power_w"] < short["power_w"]
    assert long_["tops_per_w"] > short["tops_per_w"]
    # Only the electrode moved, so throughput and the receiver are the same point.
    assert long_["tops"] == pytest.approx(short["tops"])
    assert long_["enob_bits"] == pytest.approx(short["enob_bits"])
