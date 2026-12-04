"""Pin the flat kernel scaling: ENOB must not fall with N, and the doc must match.

``core.py`` builds ``S = alpha_scale * W`` from unit-spectral-norm targets, so
passivity bounds ``||S||_2 = 0.45`` at every N and the ``1/sqrt(N)`` per-element
amplitude already sits inside ``W``. The sweep's old ``0.9/sqrt(N)`` kernel shrank
on top of that, so its ENOB fell from 7.68 to 6.68 bits at 16 × 16 while
``metrics.evaluate`` read 7.68. These tests pin the flat law and the documented
sweep's agreement with the model, so neither can regress silently.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from pta import metrics
from pta.config import AcceleratorConfig

DOC = Path(__file__).resolve().parents[1] / "docs" / "pta-tiny3d.md"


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


def _documented_sweep():
    """Execute the ``compute_design_point`` fence from the design doc."""
    text = DOC.read_text(encoding="utf-8")
    blocks = re.findall(r"```python\r?\n(.*?)```", text, re.S)
    assert blocks, f"{DOC.name} has no python fences"
    source = next((block for block in blocks if "def compute_design_point(" in block), None)
    assert source is not None, f"{DOC.name} has no compute_design_point fence"
    source = source.replace("\r\n", "\n")
    source = source.replace(
        "from src.photonic_accelerator.config import AcceleratorConfig",
        "from pta.config import AcceleratorConfig",
    ).replace("import matplotlib.pyplot as plt\n", "\n")
    namespace: dict[str, object] = {}
    exec(compile(source, str(DOC), "exec"), namespace)
    return namespace["compute_design_point"]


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
    sweep = _documented_sweep()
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
