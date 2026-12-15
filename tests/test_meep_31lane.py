"""No-solve checks for the 31-lane Meep setup scripts."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import gdstk
import numpy as np
import pytest

from pta import polygons, t3d
from pta.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str, relative_path: str):
    path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_31lane_gds(path: Path, density: np.ndarray, cfg) -> None:
    library = gdstk.Library()
    cell = gdstk.Cell("FREEFORM_CORE")
    for points in polygons.density_to_polygons(density, cfg):
        cell.add(gdstk.Polygon(points, layer=1, datatype=0))
    # The build adds two stub rectangles per port on the SiN layer.
    for index in range(2 * cfg.N):
        x0 = -12.0 if index < cfg.N else 11.9
        y0 = float(cfg.port_y(index % cfg.N)) - 0.2
        cell.add(gdstk.rectangle((x0, y0), (x0 + 0.1, y0 + 0.4), layer=1, datatype=0))
    cell.add(gdstk.rectangle((-12.0, -65.0), (12.0, 65.0), layer=2, datatype=0))
    library.add(cell)
    library.write_gds(str(path))


def _fake_prisms(setup: dict) -> list[SimpleNamespace]:
    stack = setup["stack"]
    sin_bottom = -stack["t_sin_um"] / 2.0
    slab_bottom = stack["t_sin_um"] / 2.0 + stack["t_sio2_gap_um"]
    prisms = []
    for points in setup["geometry"]["sin_core_polygons"]:
        prisms.append(
            SimpleNamespace(
                vertices=[
                    SimpleNamespace(x=float(x), y=float(y), z=sin_bottom)
                    for x, y in points
                ],
                height=stack["t_sin_um"],
            )
        )
    for points in setup["geometry"]["tfln_slab_polygons"]:
        prisms.append(
            SimpleNamespace(
                vertices=[
                    SimpleNamespace(x=float(x), y=float(y), z=slab_bottom)
                    for x, y in points
                ],
                height=stack["t_tfln_um"],
            )
        )
    return prisms


def test_31lane_meep_setup_density_and_geometry_without_meep(tmp_path):
    cfg = load_config(ROOT / "configs" / "pta_31lane.yaml")
    density = t3d.design_initial_density(cfg)
    gds_path = tmp_path / "pta_core.gds"
    _write_31lane_gds(gds_path, density, cfg)

    prepare = _load_script("prepare_meep_31lane_test", "scripts/prepare_meep_31lane.py")
    out_dir = tmp_path / "meep_31lane"
    prepare.ROOT = tmp_path
    prepare.DEFAULT_GDS = gds_path
    prepare.DEFAULT_OUT = out_dir

    assert prepare.main() == 0

    saved = np.load(out_dir / "optimized_density.npz")
    np.testing.assert_array_equal(saved["density"], density)
    saved.close()

    setup_payload = json.loads((out_dir / "meep_31lane_setup.json").read_text(encoding="utf-8"))
    density_report = setup_payload["density"]
    assert density_report["matches_gds"] is True
    assert density_report["shape"] == [cfg.nx, cfg.ny]
    assert density_report["freeform_polygons_matched"] == len(
        polygons.density_to_polygons(density, cfg)
    )
    assert density_report["stub_polygons"] == 2 * cfg.N
    assert density_report["gds_sin_polygons"] == (
        density_report["freeform_polygons_matched"] + 2 * cfg.N
    )

    verify = _load_script("verify_meep_31lane_test", "scripts/verify_meep_31lane.py")
    setup = verify.load_setup(
        out_dir / "meep_31lane_geometry.json",
        out_dir / "meep_31lane_setup.json",
    )
    prisms = _fake_prisms(setup)

    checked = verify.check_geometry(setup, SimpleNamespace(geometry=prisms))
    assert checked["objects"] == len(prisms)
    assert checked["bounds_um"]["x_um"] == pytest.approx([-12.0, 12.0])
    assert checked["bounds_um"]["y_um"] == pytest.approx([-65.0, 65.0])
    assert checked["bounds_um"]["z_um"] == pytest.approx([-0.15, 0.5])

    shifted = copy.deepcopy(prisms)
    vertices = shifted[0].vertices
    mean_x = sum(vertex.x for vertex in vertices) / len(vertices)
    mean_y = sum(vertex.y for vertex in vertices) / len(vertices)
    for vertex in vertices:
        vertex.x -= mean_x
        vertex.y -= mean_y
    with pytest.raises(SystemExit, match="do not match GDS bounds"):
        verify.check_geometry(setup, SimpleNamespace(geometry=shifted))
