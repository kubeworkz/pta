from __future__ import annotations

import sys
from pathlib import Path

import gdstk
import numpy as np
import pytest
from shapely.geometry import Polygon as SP
from shapely.geometry import box
from shapely.ops import unary_union
from shapely.prepared import prep
from shapely.validation import make_valid

from pta import blocks, layout, pdk, pipeline, polygons
from pta.core import CoreModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "meep"))
import repaired_geometry  # noqa: E402

STEP100_CORE = ROOT / "artifacts" / "core_smatrix_shared_h4_step100.npz"


def _built_gds_weights(path: Path, cfg, resolution: float) -> np.ndarray:
    lib = gdstk.read_gds(str(path))
    top = lib.top_level()[0]
    layer = cfg.layer("sin_core")
    shapes = [
        make_valid(SP(gdstk.Polygon(p.points).points))
        for p in top.polygons
        if (p.layer, p.datatype) == layer and len(p.points) >= 3
    ]
    clipped = unary_union(shapes).intersection(
        box(-cfg.design_lx / 2.0, -cfg.design_ly / 2.0,
            cfg.design_lx / 2.0, cfg.design_ly / 2.0)
    )
    prepared = prep(clipped)
    nx = int(round(cfg.design_lx * resolution))
    ny = int(round(cfg.design_ly * resolution))
    dx, dy = cfg.design_lx / nx, cfg.design_ly / ny
    out = np.zeros((nx, ny))
    for i in range(nx):
        xc = -cfg.design_lx / 2.0 + (i + 0.5) * dx
        for j in range(ny):
            yc = -cfg.design_ly / 2.0 + (j + 0.5) * dy
            cell = box(xc - dx / 2, yc - dy / 2, xc + dx / 2, yc + dy / 2)
            if prepared.intersects(cell):
                out[i, j] = clipped.intersection(cell).area / (dx * dy)
    return out


@pytest.mark.skipif(not STEP100_CORE.exists(), reason="step-100 Meep core artifact is missing")
def test_dynamic_repaired_weights_match_built_gds(cfg, tmp_path):
    pdk.install(cfg)
    core = CoreModel.from_npz(STEP100_CORE)
    projected = core.density
    limit = blocks.stub_landing_limit(cfg, core)
    density, _port_pads = pipeline.port_pad_repair(cfg, projected, limit)
    polygons_um = polygons.density_to_polygons(density, cfg)
    component, _landings = blocks.freeform_core(
        cfg, core, polygons_um, cfg.freqs_hz
    )
    path = layout.export_gds(component, tmp_path / "core.gds")
    exact = _built_gds_weights(path, cfg, 4.0)
    dynamic = repaired_geometry.repaired_weights(projected, 4.0)[:, :, 0]
    assert dynamic.shape == exact.shape == (72, 80)
    np.testing.assert_allclose(dynamic, exact, rtol=0.0, atol=1e-9)
