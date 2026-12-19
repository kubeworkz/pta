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


def test_31lane_verify_saves_resolution_and_periods(tmp_path, monkeypatch):
    verify = _load_script("verify_meep_31lane_meta_test", "scripts/verify_meep_31lane.py")
    geometry = tmp_path / "geometry.json"
    setup_path = tmp_path / "setup.json"
    geometry.write_text("{}", encoding="utf-8")
    setup_path.write_text(
        json.dumps({
            "simulation": {"cell_um": [24.0, 132.0, 2.8]},
            "forward_tasks": [{}],
        }),
        encoding="utf-8",
    )
    amplitudes = np.ones((3, 31), dtype=complex)
    freqs_hz = [1.94e14, 1.93e14, 1.92e14]
    monkeypatch.setattr(
        verify,
        "measure_input",
        lambda *args, **kwargs: (amplitudes, freqs_hz, 12.5),
    )
    out_dir = tmp_path / "out"
    assert verify.main([
        "--geometry", str(geometry),
        "--setup", str(setup_path),
        "--out", str(out_dir),
        "--input", "0",
        "--resolution", "20",
        "--periods", "100",
        "--run",
    ]) == 0
    with np.load(out_dir / "verify_in0.npz") as data:
        assert float(data["resolution"]) == 20.0
        assert float(data["periods"]) == 100.0
        np.testing.assert_allclose(data["amplitudes"], amplitudes)


def test_compare_meep_31lane_rejects_metadata_mismatch(tmp_path, capsys):
    compare = _load_script(
        "compare_meep_31lane_meta_test", "scripts/compare_meep_31lane_convergence.py"
    )
    amplitudes = np.zeros((3, 31), dtype=complex)
    amplitudes[:, 2] = 1.0
    amplitudes[:, 3] = 0.3

    def write_archive(folder: Path, *, resolution=None, periods=None):
        folder.mkdir(parents=True, exist_ok=True)
        payload = {"amplitudes": amplitudes, "freqs_hz": np.asarray([1.0, 2.0, 3.0])}
        if resolution is not None:
            payload["resolution"] = np.float64(resolution)
        if periods is not None:
            payload["periods"] = np.float64(periods)
        np.savez(folder / "verify_in2.npz", **payload)

    coarse = tmp_path / "c30"
    fine = tmp_path / "f40"
    mismatch = tmp_path / "f40_p500"
    missing = tmp_path / "no_meta"
    wrong_res = tmp_path / "f30"
    write_archive(coarse, resolution=30, periods=50)
    write_archive(fine, resolution=40, periods=50)
    write_archive(mismatch, resolution=40, periods=500)
    write_archive(missing)
    write_archive(wrong_res, resolution=30, periods=50)

    assert compare.main([
        "--coarse", str(coarse), "--fine", str(fine), "--inputs", "2"
    ]) == 0
    assert "Input 2: PASS" in capsys.readouterr().out

    assert compare.main([
        "--coarse", str(coarse), "--fine", str(mismatch), "--inputs", "2"
    ]) == 1
    assert "REJECTED" in capsys.readouterr().out

    assert compare.main([
        "--coarse", str(coarse), "--fine", str(missing), "--inputs", "2"
    ]) == 1
    assert "no periods" in capsys.readouterr().out

    assert compare.main([
        "--coarse", str(coarse), "--fine", str(wrong_res), "--inputs", "2"
    ]) == 1
    assert "does not match expected 40 px/um" in capsys.readouterr().out
