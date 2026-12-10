"""The layer map and the device list have to describe the drawing, and say when they do not.

Every test draws a small library and a manifest by hand, then reads the report back: a
failure must name the layer, the instance or the device, not only change a count. The clean
case is the control, and the CSV is read back so the table a fab receives is the table the
JSON holds.
"""

from __future__ import annotations

import csv
import json

import gdstk
import pytest

from pta import submission as submission_module

SIN = (1, 0)
HEATER = (10, 0)
FRAME = (0, 0)


def _write_gds(path, cells: dict[str, gdstk.Cell], top: str) -> None:
    library = gdstk.Library()
    for cell in cells.values():
        library.add(cell)
    library.write_gds(str(path))


def _device_cell(name: str, layer: tuple[int, int] = SIN) -> gdstk.Cell:
    cell = gdstk.Cell(name)
    cell.add(gdstk.rectangle((0.0, 0.0), (10.0, 4.0), layer=layer[0], datatype=layer[1]))
    return cell


def _block(name: str, bounds: list[float], ports: dict | None = None) -> dict:
    return {
        "name": name,
        "kind": "freeform_core",
        "model": "tidy3d",
        "status": "analytic",
        "ports": ports if ports is not None else {"IN_0": {}, "OUT_0": {}},
        "bounds_um": bounds,
    }


def _manifest(blocks: list[dict]) -> dict:
    return {"blocks": blocks, "terminals": [], "nets": []}


def _library(tmp_path, references: list[tuple[str, tuple[float, float], tuple[int, int]]],
             extra_top=None) -> tuple:
    """A top cell holding one reference per ``(name, origin, layer)``, plus its manifest.

    Each reference points at a 10 x 4 block, so a device row's box is known without reading
    the file. A name starting ``ROUTE_`` gets no block, since a route is not a device.
    ``extra_top`` adds polygons to the top cell itself.
    """
    cells: dict[str, gdstk.Cell] = {}
    top = gdstk.Cell("SUBMISSION_TEST")
    blocks: list[dict] = []
    for name, (x, y), layer in references:
        if name not in cells:
            cells[name] = _device_cell(name, layer)
        top.add(gdstk.Reference(cells[name], origin=(x, y)))
        if not name.startswith(submission_module.ROUTE_PREFIX):
            blocks.append(_block(name, [x, y, x + 10.0, y + 4.0]))
    if extra_top:
        extra_top(top)
    cells[top.name] = top
    path = tmp_path / "chip.gds"
    _write_gds(path, cells, top.name)
    return path, _manifest(blocks)


def test_a_clean_drawing_passes_and_the_tables_hold_its_devices(tmp_path):
    path, manifest = _library(
        tmp_path,
        [("FREEFORM_CORE", (0.0, 0.0), SIN), ("ROUTE_IN_0", (100.0, 0.0), SIN)],
    )
    layer_map = submission_module.load_map()

    report = submission_module.report(path, manifest, layer_map)

    assert report["passes"], report["failures"]
    assert report["counts"]["devices"] == 1
    assert report["counts"]["routes"] == 1
    assert {row["instance"] for row in report["devices"]} == {"FREEFORM_CORE", "ROUTE_IN_0"}
    device = next(row for row in report["devices"] if row["in_manifest"])
    assert device["width_um"] == pytest.approx(10.0)
    assert device["height_um"] == pytest.approx(4.0)
    assert device["ports"] == 2
    assert device["layers"] == "1/0"


def test_write_run_puts_both_tables_beside_the_report(tmp_path):
    from pta.config import AcceleratorConfig

    path, manifest = _library(tmp_path, [("FREEFORM_CORE", (0.0, 0.0), SIN)])
    manifest_file = tmp_path / "layout_manifest.json"
    manifest_file.write_text(json.dumps(manifest), encoding="utf-8")
    cfg = AcceleratorConfig().with_overrides(artifacts_dir=tmp_path / "artifacts")

    result = submission_module.run(cfg, gds_path=path, manifest_path=manifest_file)

    for key in ("device_list", "device_list_csv", "layer_map", "layer_map_csv", "report"):
        assert result.paths[key].is_file(), key
    devices = json.loads(result.paths["device_list"].read_text(encoding="utf-8"))
    with result.paths["device_list_csv"].open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["instance"] for row in rows] == [entry["instance"] for entry in devices]
    assert rows[0]["width_um"] == "10.0"


def test_a_layer_no_one_mapped_fails_the_report(tmp_path):
    def spare(top: gdstk.Cell) -> None:
        top.add(gdstk.rectangle((0.0, 0.0), (1.0, 1.0), layer=42, datatype=7))

    path, manifest = _library(tmp_path, [("FREEFORM_CORE", (0.0, 0.0), SIN)], extra_top=spare)
    report = submission_module.report(path, manifest, submission_module.load_map())

    assert not report["passes"]
    assert report["failures"][0]["check"] == "layers"
    assert "42/7" in report["failures"][0]["detail"]


def test_a_shape_on_the_shuttles_frame_layer_fails(tmp_path):
    def frame(top: gdstk.Cell) -> None:
        top.add(gdstk.rectangle((0.0, 0.0), (1.0, 1.0), layer=FRAME[0], datatype=FRAME[1]))

    path, manifest = _library(tmp_path, [("FREEFORM_CORE", (0.0, 0.0), SIN)], extra_top=frame)
    report = submission_module.report(path, manifest, submission_module.load_map())

    assert [check["check"] for check in report["failures"]] == ["reserved_layers"]
    assert "0/0" in report["failures"][0]["detail"]


def test_a_reference_that_is_neither_device_nor_route_fails(tmp_path):
    path, manifest = _library(
        tmp_path,
        [("FREEFORM_CORE", (0.0, 0.0), SIN), ("BLOCK_7", (100.0, 0.0), SIN)],
    )
    # The drawing holds a cell the manifest knows nothing about, and it is no route.
    manifest["blocks"] = [
        block for block in manifest["blocks"] if block["name"] != "BLOCK_7"
    ]
    report = submission_module.report(path, manifest, submission_module.load_map())

    assert [check["check"] for check in report["failures"]] == ["instances"]
    assert "BLOCK_7" in report["failures"][0]["detail"]


def test_two_instances_under_one_name_fail(tmp_path):
    path, manifest = _library(
        tmp_path,
        [
            ("FREEFORM_CORE", (0.0, 0.0), SIN),
            ("FREEFORM_CORE", (100.0, 0.0), SIN),
        ],
    )
    report = submission_module.report(path, manifest, submission_module.load_map())

    assert [check["check"] for check in report["failures"]] == ["names"]
    assert "FREEFORM_CORE" in report["failures"][0]["detail"]


def test_a_device_missing_from_the_drawing_fails(tmp_path):
    path, manifest = _library(tmp_path, [("FREEFORM_CORE", (0.0, 0.0), SIN)])
    manifest["blocks"].append(_block("ABSENT_BLOCK", [0.0, 0.0, 1.0, 1.0]))

    report = submission_module.report(path, manifest, submission_module.load_map())

    assert [check["check"] for check in report["failures"]] == ["manifest_devices"]
    assert "ABSENT_BLOCK" in report["failures"][0]["detail"]


def test_bounds_that_disagree_with_the_drawing_fail(tmp_path):
    path, manifest = _library(tmp_path, [("FREEFORM_CORE", (0.0, 0.0), SIN)])
    manifest["blocks"][0]["bounds_um"] = [0.0, 0.0, 11.0, 4.0]

    report = submission_module.report(path, manifest, submission_module.load_map())
    failure = next(check for check in report["failures"] if check["check"] == "dimensions")

    assert "FREEFORM_CORE" in failure["detail"]


def test_a_device_with_no_port_fails(tmp_path):
    path, manifest = _library(tmp_path, [("FREEFORM_CORE", (0.0, 0.0), SIN)])
    manifest["blocks"][0]["ports"] = {}

    report = submission_module.report(path, manifest, submission_module.load_map())

    assert [check["check"] for check in report["failures"]] == ["ports"]


def test_a_missing_map_is_an_error_naming_the_file(tmp_path):
    with pytest.raises(submission_module.SubmissionError, match="layer map not found"):
        submission_module.load_map(tmp_path / "absent.yaml")


def test_a_map_that_names_one_layer_twice_is_an_error(tmp_path):
    card = tmp_path / "map.yaml"
    card.write_text(
        submission_module.MAP_PATH.read_text(encoding="utf-8").replace(
            "    gds: [2, 0]", "    gds: [1, 0]"
        ),
        encoding="utf-8",
    )
    with pytest.raises(submission_module.SubmissionError, match="both claim"):
        submission_module.load_map(card)


def test_the_map_names_the_layers_the_config_draws():
    """The map covers the chip's layers, and may also name a layer the chip does not draw.

    A submission is more than one GDS: the optical test-structure block draws its alignment
    marks on 20/0, so the map names that layer while the chip leaves it empty. What the map
    may not do is leave a layer the chip draws unnamed, or give one a different number. The
    extra names are listed here, so a layer that joins them has to be argued for in a test
    rather than slipping in with a card.
    """
    from pta.config import AcceleratorConfig

    cfg = AcceleratorConfig()
    layer_map = submission_module.load_map()

    for name, gds in cfg.layers.items():
        assert tuple(gds) in layer_map.layers, (
            f"the chip draws {name} on {list(gds)}; the map does not name that layer"
        )
        assert layer_map.layers[tuple(gds)].name == name

    drawn = set(cfg.layers.values())
    extra = {
        layer_map.layers[key].name for key in layer_map.layers if key not in drawn
    }
    assert extra <= {"align_mark"}, (
        f"the map names layers the chip does not draw: {sorted(extra)}; the test-structure "
        "block's alignment marks are the one such layer this build has"
    )
