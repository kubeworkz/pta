"""The stage-3 package drawing has to follow the chip manifest and the stage-3 plan.

The golden drawing is built from a synthetic manifest with the contract's 24 optical
ports, and the small run uses the manifest the pipeline writes. The mutation tests remove
or break one drawn shape, layer, port or card value at a time and look for the named
check and detail. The doc test holds the stage-3 page to the new package artifacts and
checks.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import gdstk
import pytest
import yaml

from pta import laser_package, laser_tile
from pta.config import ARTIFACTS

ROOT = Path(__file__).resolve().parents[1]


def _manifest() -> dict:
    """A golden manifest with the 24 contract optical ports and lane geometry."""
    lane_ys = [-946.5, -315.5, 315.5, 946.5]
    ports = {}
    for i, lane_y in enumerate(lane_ys):
        for k in range(3):
            ports[f"COMB_SIG_IN_{i}_{k}"] = {
                "center": [0.0, lane_y + (1 - k) * 127.0],
                "direction": 0.0,
            }
        ports[f"COMB_LO_IN_{i}"] = {
            "center": [11889.0, lane_y - 86.0],
            "direction": 180.0,
        }
        for sign in ("POS", "NEG"):
            ports[f"PD_{sign}_{i}"] = {
                "center": [11819.0, lane_y],
                "direction": 180.0,
            }
    return {
        "bounds_um": {
            "x_min": 0.0,
            "y_min": -1097.5,
            "x_max": 11889.0,
            "y_max": 1153.5,
            "width": 11889.0,
            "height": 2251.0,
        },
        "ports": ports,
    }


def _card(tmp_path, **changes):
    payload = yaml.safe_load(laser_package.CARD_PATH.read_text(encoding="utf-8"))
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(payload.get(key), dict):
            payload[key].update(value)
        else:
            payload[key] = value
    path = tmp_path / "laser_package.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _tile_card(tmp_path, **changes):
    payload = yaml.safe_load(laser_tile.CARD_PATH.read_text(encoding="utf-8"))
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(payload.get(key), dict):
            payload[key].update(value)
        else:
            payload[key] = value
    path = tmp_path / "laser_tile.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return laser_tile.load_card(path)


def _check(report: dict, name: str) -> dict:
    return next(check for check in report["checks"] if check["check"] == name)


def _drawn(tmp_path, cfg, card=None, tile_card=None, manifest=None):
    card = card or laser_package.load_card()
    manifest = manifest if manifest is not None else _manifest()
    planned = laser_package.plan(cfg, card, manifest, tile_card=tile_card)
    gds = tmp_path / "package.gds"
    svg = tmp_path / "package.svg"
    laser_package.build(card, planned, gds)
    laser_package.preview(card, planned, svg)
    report = laser_package.report(card, planned, gds, preview_svg=svg)
    return card, planned, gds, svg, report


def test_shipped_card_draws_and_checks_the_golden_package(cfg, tmp_path):
    card, planned, gds, svg, report = _drawn(tmp_path, cfg)

    assert report["passes"], report["failures"]
    assert report["status"] == "local"
    assert report["schema"] == "pta-laser-package/1"
    assert gds.is_file() and gds.stat().st_size > 0
    assert svg.is_file() and "<svg" in svg.read_text(encoding="utf-8")

    assert planned["status"] == "local"
    assert planned["chip"]["box"] == [0.0, -1097.5, 11889.0, 1153.5]
    assert planned["tile"]["box"][2] < planned["chip"]["box"][0]
    assert planned["tile"]["lasers"] == 3
    assert planned["tile"]["lo_combiners"] == 4
    assert planned["tile"]["monitor_taps"] == 16
    assert planned["tile"]["components_inside"] is True
    assert len(planned["components"]) == 3 + 4 + 16

    assert planned["ports"]["optical_ports"] == 24
    assert planned["ports"]["light_inputs"] == 16
    assert planned["ports"]["signal_inputs"] == 12
    assert planned["ports"]["lo_inputs"] == 4
    assert planned["ports"]["detector_planes"] == 8

    feedthrough = planned["feedthrough"]
    assert feedthrough["fibres"] == 16
    assert feedthrough["signal_fibres"] == 12
    assert feedthrough["lo_fibres"] == 4
    assert feedthrough["detector_fibres"] == 0
    assert feedthrough["detector_planes_on_die"] == 8
    assert [block["edge"] for block in feedthrough["blocks"]] == ["left", "right"]
    assert feedthrough["pitch_um"] == 127.0
    assert feedthrough["edge_min_pitch_um"] == {"left": 127.0, "right": 631.0}
    assert feedthrough["carry_detector_fibres"] is False

    assert len(planned["fibres"]) == 16
    signal_fibres = [fibre for fibre in planned["fibres"] if fibre["kind"] == "signal"]
    lo_fibres = [fibre for fibre in planned["fibres"] if fibre["kind"] == "lo"]
    assert len(signal_fibres) == 12 and len(lo_fibres) == 4
    assert all(fibre["bends"] == 0 and len(fibre["path"]) == 2 for fibre in signal_fibres)
    assert all(fibre["bends"] == 2 and len(fibre["path"]) == 4 for fibre in lo_fibres)
    assert planned["routing"]["crossings"] == []
    assert planned["routing"]["chip_interior_entries"] == []
    assert planned["routing"]["total_length_um"] > planned["routing"]["max_length_um"] > 0.0

    svg_text = svg.read_text(encoding="utf-8")
    assert "LASER_TILE" in svg_text
    assert "LEFT FEEDTHROUGH" in svg_text
    assert "RIGHT FEEDTHROUGH" in svg_text
    for name in ("COMB_SIG_IN_0_0", "COMB_SIG_IN_3_2", "COMB_LO_IN_0", "COMB_LO_IN_3"):
        assert f">{name}</text>" in svg_text

    assert [check["check"] for check in report["checks"]] == [
        "ports",
        "tile",
        "feedthrough",
        "fibres",
        "outline",
        "layers",
    ]
    assert report["failures"] == []
    assert _check(report, "layers")["detail"].startswith("6 package layer(s)")
    assert "laser package:" in laser_package.summarize(report)
    assert "6/6 checks pass" in laser_package.summarize(report)


def test_small_build_run_writes_the_gds_svg_and_report(pipeline_result, small_cfg):
    result = laser_package.run(small_cfg, manifest_path=pipeline_result.artifacts["layout"])

    assert result.report_path == small_cfg.path("laser_package")
    assert result.gds_path == small_cfg.path("laser_package_gds")
    assert result.svg_path == small_cfg.path("laser_package_svg")
    payload = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert payload == result.report
    assert payload["passes"], payload["failures"]
    assert payload["ports"]["optical_ports"] == 10
    assert payload["ports"]["light_inputs"] == 6
    assert payload["ports"]["signal_inputs"] == 4
    assert payload["ports"]["lo_inputs"] == 2
    assert payload["ports"]["detector_planes"] == 4
    assert payload["feedthrough"]["fibres"] == 6
    assert payload["tile"]["lasers"] == 2
    assert payload["tile"]["lo_combiners"] == 2
    assert payload["tile"]["monitor_taps"] == 6
    assert len(payload["components"]) == 2 + 2 + 6
    assert payload["provenance"]["manifest"] == str(pipeline_result.artifacts["layout"])

    for key in ("laser_package_gds", "laser_package_svg", "laser_package"):
        assert pipeline_result.artifacts[key].is_file()


def test_a_manifest_missing_a_contract_port_is_refused(cfg):
    manifest = copy.deepcopy(_manifest())
    del manifest["ports"]["COMB_SIG_IN_1_2"]
    with pytest.raises(laser_package.LaserPackageError, match="COMB_SIG_IN_1_2"):
        laser_package.plan(cfg, laser_package.load_card(), manifest)


def test_a_wrong_port_direction_fails_ports(cfg, tmp_path):
    manifest = copy.deepcopy(_manifest())
    manifest["ports"]["COMB_LO_IN_0"]["direction"] = 0.0
    _card_used, _planned, _gds, _svg, report = _drawn(tmp_path, cfg, manifest=manifest)

    ports = _check(report, "ports")
    assert not report["passes"]
    assert not ports["passes"]
    assert "COMB_LO_IN_0" in ports["detail"]
    assert "expected 180" in ports["detail"]


def test_detector_fibres_fail_the_feedthrough_check(cfg, tmp_path):
    tile_card = _tile_card(tmp_path, feedthrough={"carry_detector_fibres": True})
    _card_used, _planned, _gds, _svg, report = _drawn(
        tmp_path, cfg, tile_card=tile_card
    )

    feedthrough = _check(report, "feedthrough")
    assert not report["passes"]
    assert not feedthrough["passes"]
    assert "carry_detector_fibres" in feedthrough["detail"]
    assert "on-die" in feedthrough["detail"]
    assert report["feedthrough"]["detector_fibres"] == 8
    assert report["feedthrough"]["detector_planes_on_die"] == 0


def test_a_feedthrough_pitch_mismatch_fails_feedthrough(cfg, tmp_path):
    tile_card = _tile_card(tmp_path, feedthrough={"pitch_um": 250.0})
    _card_used, _planned, _gds, _svg, report = _drawn(
        tmp_path, cfg, tile_card=tile_card
    )

    feedthrough = _check(report, "feedthrough")
    assert not report["passes"]
    assert not feedthrough["passes"]
    assert "250 um differs from the chip's fibre pitch 127 um" in feedthrough["detail"]


def test_a_missing_fibre_polygon_fails_fibres(cfg, tmp_path):
    card, planned, gds, _svg, _report = _drawn(tmp_path, cfg)
    library = gdstk.read_gds(str(gds))
    top = library.top_level()[0]
    fibre_layer = card.layers["fibre"]
    victim = next(
        polygon
        for polygon in top.polygons
        if (polygon.layer, polygon.datatype) == fibre_layer
    )
    top.remove(victim)
    broken = tmp_path / "broken_fibre.gds"
    library.write_gds(str(broken))
    report = laser_package.report(card, planned, broken)

    fibres = _check(report, "fibres")
    assert not report["passes"]
    assert not fibres["passes"]
    assert "fibre layer draws 15 polygon(s), expected 16" in fibres["detail"]


def test_a_missing_tile_rectangle_fails_tile(cfg, tmp_path):
    card, planned, gds, _svg, _report = _drawn(tmp_path, cfg)
    library = gdstk.read_gds(str(gds))
    top = library.top_level()[0]
    tile_layer = card.layers["tile"]
    top.remove(
        next(
            polygon
            for polygon in top.polygons
            if (polygon.layer, polygon.datatype) == tile_layer
        )
    )
    broken = tmp_path / "broken_tile.gds"
    library.write_gds(str(broken))
    report = laser_package.report(card, planned, broken)

    tile = _check(report, "tile")
    assert not report["passes"]
    assert not tile["passes"]
    assert "tile layer does not draw the planned tile rectangle" in tile["detail"]


def test_a_missing_feedthrough_block_fails_feedthrough(cfg, tmp_path):
    card, planned, gds, _svg, _report = _drawn(tmp_path, cfg)
    library = gdstk.read_gds(str(gds))
    top = library.top_level()[0]
    feed_layer = card.layers["feedthrough"]
    top.remove(
        next(
            polygon
            for polygon in top.polygons
            if (polygon.layer, polygon.datatype) == feed_layer
        )
    )
    broken = tmp_path / "broken_feedthrough.gds"
    library.write_gds(str(broken))
    report = laser_package.report(card, planned, broken)

    feedthrough = _check(report, "feedthrough")
    assert not report["passes"]
    assert not feedthrough["passes"]
    assert "does not draw the" in feedthrough["detail"]
    assert "block" in feedthrough["detail"]


def test_an_open_outline_fails_outline(cfg, tmp_path):
    card, planned, gds, _svg, _report = _drawn(tmp_path, cfg)
    library = gdstk.read_gds(str(gds))
    top = library.top_level()[0]
    package_layer = card.layers["package"]
    top.remove(
        next(
            polygon
            for polygon in top.polygons
            if (polygon.layer, polygon.datatype) == package_layer
        )
    )
    broken = tmp_path / "open_outline.gds"
    library.write_gds(str(broken))
    report = laser_package.report(card, planned, broken)

    outline = _check(report, "outline")
    assert not report["passes"]
    assert not outline["passes"]
    assert "border polygon(s), expected 4" in outline["detail"]
    assert "border bar(s) are missing" in outline["detail"]


def test_a_stray_layer_fails_layers(cfg, tmp_path):
    card, planned, gds, _svg, _report = _drawn(tmp_path, cfg)
    library = gdstk.read_gds(str(gds))
    top = library.top_level()[0]
    top.add(gdstk.rectangle((1000.0, 0.0), (1100.0, 10.0), layer=200, datatype=0))
    broken = tmp_path / "stray_layer.gds"
    library.write_gds(str(broken))
    report = laser_package.report(card, planned, broken)

    layers = _check(report, "layers")
    assert not report["passes"]
    assert not layers["passes"]
    assert "stray layer(s) 200/0" in layers["detail"]


@pytest.mark.parametrize(
    ("section", "values", "match"),
    [
        ("geometry", {"tile_width_um": 0.0}, "positive number"),
        ("geometry", {"tile_gap_um": 100.0}, "must be larger than geometry.feedthrough_depth_um"),
        ("geometry", {"lo_track_pitch_um": 10.0}, "lo_track_pitch_um"),
        ("geometry", {"lo_drop_pitch_um": 10.0}, "lo_drop_pitch_um"),
        ("geometry", {"lo_track_pitch_um": 100.0}, "do not overlap"),
        ("geometry", {"outline_um": 300.0}, "outline_um"),
        ("geometry", {"tile_width_um": 300.0}, "too small"),
        ("layers", {"chip": [1, 0]}, "design layer"),
        ("layers", {"package": [0, 0]}, "reserves"),
        ("layers", {"fibre": [41, 0]}, "one layer"),
    ],
)
def test_invalid_package_card_values_are_refused(tmp_path, section, values, match):
    with pytest.raises(laser_package.LaserPackageError, match=match):
        laser_package.load_card(_card(tmp_path, **{section: values}))


def test_a_card_missing_a_section_is_refused(tmp_path):
    payload = yaml.safe_load(laser_package.CARD_PATH.read_text(encoding="utf-8"))
    payload.pop("geometry")
    path = tmp_path / "missing_geometry.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    with pytest.raises(laser_package.LaserPackageError, match="has no 'geometry' entry"):
        laser_package.load_card(path)


def test_a_missing_card_or_manifest_is_an_error(tmp_path):
    with pytest.raises(laser_package.LaserPackageError, match="not found"):
        laser_package.load_card(tmp_path / "absent.yaml")
    with pytest.raises(laser_package.LaserPackageError, match="layout manifest not found"):
        laser_package.load_manifest(tmp_path / "absent.json")


def test_the_stage_3_doc_describes_the_package_drawing(cfg, tmp_path):
    _card_used, _planned, _gds, _svg, report = _drawn(tmp_path, cfg)
    doc = (ROOT / "docs" / "laser-tile.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    for phrase in (
        "pta laser-package",
        "configs/laser_package.yaml",
        "pta_laser_package.gds",
        "pta_laser_package.svg",
        "laser_package_report.json",
        "local package assembly drawing",
        "status: local",
        "left feedthrough",
        "right feedthrough",
    ):
        assert phrase in doc, f"docs/laser-tile.md no longer states {phrase!r}"
    for check in report["checks"]:
        assert f"`{check['check']}`" in doc, (
            f"docs/laser-tile.md no longer names the {check['check']!r} package check"
        )
    assert ARTIFACTS["laser_package"] in doc
    assert ARTIFACTS["laser_package_gds"] in readme
    assert ARTIFACTS["laser_package_svg"] in readme
    assert ARTIFACTS["laser_package"] in readme
    assert "pta laser-package" in readme
