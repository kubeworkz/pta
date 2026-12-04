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

import numpy as np

from conftest import DOCS, load_fence
from pta import metrics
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
    """The N ≈ 46–93 and 35–69 knee is the config's 32 × 32 read as per-N.

    ``docs/pta-tiny3d.md`` sizes the 15–30 TOPS/W target as N ≈ 46–93 at 4 mW
    per line and N ≈ 35–69 at the 1.5 mW per line that still clears 6.72 bits,
    where 32 × 32 reaches 13.91 TOPS/W at 40 GBd. TOPS/W grows as N, so the
    knee is 15 / per-N to 30 / per-N; pinning it keeps the sentence tied to the
    curve instead of a stale copy.
    """
    row = {laser: _metrics(cfg, 32, 16, 40.0, laser) for laser in (4.0, 1.5)}

    np.testing.assert_allclose(row[4.0]["tops_per_w"], 10.39, rtol=0.0, atol=1e-2)
    np.testing.assert_allclose(row[1.5]["tops_per_w"], 13.91, rtol=0.0, atol=1e-2)
    np.testing.assert_allclose(row[1.5]["enob_bits"], 6.72, rtol=0.0, atol=1e-2)

    for laser_mw, n_for_15, n_for_30 in ((4.0, 46.0, 93.0), (1.5, 35.0, 69.0)):
        per_n = row[laser_mw]["tops_per_w"] / 32.0
        np.testing.assert_allclose(
            15.0 / per_n,
            n_for_15,
            rtol=0.0,
            atol=0.75,
            err_msg=f"the documented knee at {laser_mw:g} mW per line for 15 TOPS/W",
        )
        np.testing.assert_allclose(
            30.0 / per_n,
            n_for_30,
            rtol=0.0,
            atol=1.0,
            err_msg=f"the documented knee at {laser_mw:g} mW per line for 30 TOPS/W",
        )
