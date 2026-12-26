"""The larger-accelerator bank layout has to place the lanes and fan the LO out cleanly.

The golden test builds the 16-lane bank, 1x16 splitter, 16 fan-out routes and one LO
feedthrough into a GDS, then checks the geometry against the plan report. Mutation tests
make the fan-out too short or the feed bend too tight, remove a bank cell or a fan-out
route from the GDS, add a stray layer, and break the plan counts. The doc test holds the
plan page and README to the new artifacts, command and checks.
"""

from __future__ import annotations

import json
from pathlib import Path

import gdstk
import pytest
import yaml

from pta import larger_accelerator, larger_layout
from pta.config import ARTIFACTS

ROOT = Path(__file__).resolve().parents[1]


def _card(tmp_path, **changes):
    payload = yaml.safe_load(larger_layout.CARD_PATH.read_text(encoding="utf-8"))
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(payload.get(key), dict):
            payload[key].update(value)
        else:
            payload[key] = value
    path = tmp_path / "larger_layout.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _accelerator_card(tmp_path, **changes):
    payload = yaml.safe_load(
        larger_accelerator.CARD_PATH.read_text(encoding="utf-8")
    )
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(payload.get(key), dict):
            payload[key].update(value)
        else:
            payload[key] = value
    path = tmp_path / "larger_accelerator.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return larger_accelerator.load_card(path)


def _build(cfg, card, tmp_path, accelerator_card=None):
    planned = larger_layout.plan(cfg, card, accelerator_card=accelerator_card)
    gds = larger_layout.build(cfg, card, planned, tmp_path / "bank.gds")
    svg = larger_layout.preview(planned, tmp_path / "bank.svg")
    report = larger_layout.report(cfg, card, planned, gds, preview_svg=svg)
    return planned, gds, svg, report


def _check(report: dict, name: str) -> dict:
    return next(check for check in report["checks"] if check["check"] == name)


def _rewrite_gds(gds_path, mutate):
    library = gdstk.read_gds(str(gds_path))
    top = next(cell for cell in library.cells if cell.name == larger_layout.TOP_CELL)
    mutate(library, top)
    library.write_gds(str(gds_path))


def _reference(library, name):
    return next(cell for cell in library.cells if cell.name == name)


def _shift_feed_polygon(gds_path, dx):
    def mutate(library, top):
        cell = _reference(library, "ROUTE_LO_FEED")
        for polygon in list(cell.polygons):
            if polygon.layer == 1 and polygon.datatype == 0:
                points = [(float(x) + dx, float(y)) for x, y in polygon.points]
                layer, datatype = polygon.layer, polygon.datatype
                cell.remove(polygon)
                cell.add(gdstk.Polygon(points, layer=layer, datatype=datatype))

    _rewrite_gds(gds_path, mutate)


def _move_top_reference(library, top, name, dx, dy):
    reference = next(ref for ref in top.references if ref.cell_name == name)
    origin = reference.origin
    cell = _reference(library, name)
    top.remove(reference)
    top.add(gdstk.Reference(cell, origin=(origin[0] + dx, origin[1] + dy)))


def _swap_top_references(library, top, first, second):
    references = {
        name: next(ref for ref in top.references if ref.cell_name == name)
        for name in (first, second)
    }
    origins = {name: references[name].origin for name in references}
    cells = {name: _reference(library, name) for name in references}
    for reference in references.values():
        top.remove(reference)
    top.add(gdstk.Reference(cells[first], origin=origins[second]))
    top.add(gdstk.Reference(cells[second], origin=origins[first]))


def test_shipped_card_places_the_bank_and_crossing_free_lo_fanout(cfg, tmp_path):
    card = larger_layout.load_card()
    planned, gds, svg, report = _build(cfg, card, tmp_path)

    assert report["passes"], report["failures"]
    assert report["schema"] == "pta-larger-layout/1"
    assert report["status"] == "local"

    plan = report["plan"]
    assert plan["schema"] == "pta-larger-accelerator/1"
    assert plan["passes"] is True
    assert plan["lanes"] == 16
    assert plan["lines"] == 8
    assert plan["baud_ghz"] == 40.0
    assert plan["die_width_mm"] == pytest.approx(12.609, abs=0.001)
    assert plan["die_height_mm"] == pytest.approx(19.983, abs=0.001)
    assert plan["die_area_mm2"] == pytest.approx(251.97, abs=0.05)
    assert plan["topology"] == "on_chip_mmi_star"
    assert plan["placement"] == "hybrid_column_faces_splitter"
    assert plan["splitter_outputs"] == 16
    assert plan["lo_input_fibres"] == 1
    assert plan["signal_inputs"] == 128
    assert plan["detector_planes"] == 32
    assert plan["feedthrough_fibres"] == 129
    assert plan["optical_ports"] == 161

    bank = report["bank"]
    assert bank["lanes"] == 16
    assert bank["lines"] == 8
    assert bank["lane_pitch_um"] == 1266.0
    assert bank["line_pitch_um"] == 127.0
    assert len(bank["lane_y_um"]) == 16
    assert bank["lane_y_um"][0] == pytest.approx(-9495.0)
    assert bank["lane_y_um"][-1] == pytest.approx(9495.0)
    assert bank["mzm_cells"] == 128
    assert bank["mux_cells"] == 16
    assert bank["hybrid_cells"] == 16
    assert bank["cell_count"] == 307
    assert bank["references_checked"] == 307
    assert bank["gds_lane_y_um"] == pytest.approx(planned["lane_y_um"], abs=0.01)
    assert bank["placement_problems"] == []
    assert bank["missing_cells"] == []
    assert bank["empty_cells"] == []

    env = report["envelope"]
    assert env["width_um"] == pytest.approx(12609.0)
    assert env["height_um"] == pytest.approx(19983.0)
    assert env["area_mm2"] == pytest.approx(251.97, abs=0.05)
    bounds = bank["gds_bounds_um"]
    assert bounds is not None
    assert bounds[0] == pytest.approx(0.0, abs=0.01)
    assert bounds[1] >= env["y_min"] - 0.01
    assert bounds[2] <= env["x_max"] + 0.01
    assert bounds[3] <= env["y_max"] + 0.01
    assert bounds[2] > 12500.0
    assert bounds[3] > 9990.0
    assert "freeform core scatterer is not solved" in bank["core_site"]["note"]

    splitter = report["splitter"]
    assert splitter["name"] == "LO_SPLITTER_1x16"
    assert splitter["count"] == 16
    assert splitter["x_um"] == pytest.approx(10569.0)
    assert splitter["hybrid_face_x_um"] == pytest.approx(12399.0)
    assert splitter["box_um"] == pytest.approx([10569.0, -91.6, 10729.0, 91.6])
    assert splitter["gds_origin_um"] == pytest.approx([10569.0, 0.0])
    assert splitter["gds_feed_origin_um"] == pytest.approx([10369.0, 9991.5])
    assert splitter["placement_problems"] == []
    assert splitter["input_fibres"] == 1
    assert splitter["placement"] == "hybrid_column_faces_splitter"
    outputs = splitter["outputs_um"]
    assert len(outputs) == 16
    assert outputs[0] == pytest.approx([10729.0, -90.0])
    assert outputs[-1] == pytest.approx([10729.0, 90.0])
    feed = splitter["feed_route"]
    assert feed["start_um"] == pytest.approx([10369.0, 9991.5])
    assert feed["end_um"] == pytest.approx([10569.0, 0.0])
    assert feed["bend_radius_um"] == 40.0
    assert feed["vertical_tangent_y_um"] == pytest.approx(40.0, abs=0.001)
    assert feed["horizontal_tangent_x_um"] == pytest.approx(10409.0, abs=0.001)
    assert feed["drawn_width_um"] == pytest.approx(0.8, abs=0.01)
    assert feed["sin_core_polygons"] == 1
    assert feed["length_um"] > 10000.0
    assert splitter["feed_route_measured_from_gds"] is True
    assert splitter["measured_feed_bend_radius_um"] == pytest.approx(40.0, abs=0.001)
    assert splitter["feed_extraction_problems"] == []
    assert splitter["feed_intrusions"] == []
    assert splitter["feed_outside"] == []
    assert splitter["feed_core_clearance_um"] == pytest.approx(101.1, abs=0.1)
    assert splitter["feed_splitter_input_clearance_um"] == pytest.approx(0.0, abs=0.01)
    assert splitter["feed_core_overlap"] is False
    assert splitter["feed_splitter_overlap"] is False
    assert splitter["feed_polygon_clearance_problems"] == []
    assert splitter["feed_core_min_gap_um"] > 0.0
    assert splitter["feed_core_clearance_um"] > splitter["feed_core_min_gap_um"]
    assert feed["core_clearance_um"] == pytest.approx(101.1, abs=0.1)
    assert feed["splitter_input_clearance_um"] == pytest.approx(0.0, abs=0.01)
    assert feed["core_overlap"] is False
    assert feed["splitter_overlap"] is False

    fanout = report["fanout"]
    assert fanout["route_count"] == 16
    assert fanout["dx_um"] == pytest.approx(1670.0)
    assert fanout["crossing_count"] == 0
    assert fanout["crossings"] == []
    assert fanout["output_order_matches_lane_order"] is True
    assert fanout["intrusions"] == []
    assert fanout["outside_envelope"] == []
    assert fanout["missing_routes"] == []
    assert fanout["min_centerline_spacing_um"] == pytest.approx(11.995, abs=0.05)
    assert fanout["min_edge_gap_um"] == pytest.approx(11.197, abs=0.05)
    assert fanout["min_edge_gap_um"] > 10.0
    assert fanout["min_edge_gap_um"] == pytest.approx(
        fanout["min_centerline_spacing_um"] - 0.8, abs=0.02
    )
    assert fanout["min_edge_gap_um"] > fanout["drc_min_gap_um"]
    assert fanout["min_bend_radius_um"] == pytest.approx(105.0, abs=1.0)
    assert fanout["min_bend_radius_um"] >= fanout["drc_min_radius_um"] == 40.0
    assert fanout["drawn_width_range_um"] == pytest.approx([0.8, 0.8], abs=0.01)
    assert fanout["polygon_overlaps"] == []
    assert fanout["overlap_count"] == 0
    assert fanout["endpoint_problems"] == []
    assert fanout["extraction_problems"] == []
    assert fanout["placement_problems"] == []
    assert fanout["empty_routes"] == []
    assert fanout["total_length_um"] > fanout["max_length_um"] > 9000.0
    routes = fanout["routes"]
    assert [route["lane"] for route in routes] == list(range(16))
    assert routes[0]["start_um"] == pytest.approx([10729.0, -90.0])
    assert routes[0]["end_um"] == pytest.approx([12399.0, -9501.0])
    assert routes[0]["length_um"] == pytest.approx(9757.69, abs=0.5)
    assert routes[-1]["start_um"] == pytest.approx([10729.0, 90.0])
    assert routes[-1]["end_um"] == pytest.approx([12399.0, 9489.0])
    assert all(route["points_um"] for route in planned["fanout"]["routes"])

    ports = report["ports"]
    assert ports["optical_ports"] == 161
    assert ports["signal_inputs"] == 128
    assert ports["lo_inputs"] == 1
    assert ports["detector_planes"] == 32
    assert ports["feedthrough_fibres"] == 129
    assert ports["off_chip_lo_fibres"] == 0
    assert ports["expected"] == 161
    assert ports["problems"] == []

    layers = report["layers"]
    assert layers["used"] == [[1, 0], [2, 0], [10, 0], [12, 0], [22, 0]]
    assert layers["reserved_0_0_used"] is False
    assert set(map(tuple, layers["used"])) <= set(map(tuple, layers["design_map"]))
    assert layers["polygon_count"] > 1000

    assert [check["check"] for check in report["checks"]] == [
        "bank",
        "splitter",
        "fanout",
        "plan",
        "layers",
    ]
    assert report["failures"] == []
    assert "larger layout:" in larger_layout.summarize(report)
    assert "5/5 checks pass" in larger_layout.summarize(report)

    svg_text = svg.read_text(encoding="utf-8")
    assert "PTA larger bank: 16 lanes x 8 lines, on-chip 1x16 LO fan-out" in svg_text
    assert "LO_SPLITTER_1x16" in svg_text
    assert "LO FEEDTHROUGH" in svg_text
    assert "CORE SITE" in svg_text
    assert svg_text.count("<polyline") == 17
    assert gds.stat().st_size > 100000


def test_small_build_run_writes_the_bank_gds_svg_and_report(pipeline_result, small_cfg):
    result = larger_layout.run(small_cfg)

    assert result.report_path == small_cfg.path("larger_layout")
    assert result.gds_path == small_cfg.path("larger_layout_gds")
    assert result.svg_path == small_cfg.path("larger_layout_svg")
    payload = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert payload == result.report
    assert payload["passes"], payload["failures"]
    assert payload["bank"]["lanes"] == 16
    assert payload["bank"]["lines"] == 8
    for key in ("larger_layout_gds", "larger_layout_svg", "larger_layout"):
        assert pipeline_result.artifacts[key].is_file()


def test_a_layout_run_uses_the_plan_card_scale(small_cfg, tmp_path):
    cfg = small_cfg.with_overrides(artifacts_dir=tmp_path)
    card = larger_layout.load_card()
    payload = yaml.safe_load(larger_accelerator.CARD_PATH.read_text(encoding="utf-8"))
    payload["scale"]["lanes"] = 8
    path = tmp_path / "larger_accelerator_8lane.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    small_accel = larger_accelerator.load_card(path)
    result = larger_layout.run(cfg, accelerator_card_path=path)

    assert result.report["passes"], result.report["failures"]
    assert result.report["bank"]["lanes"] == 8
    assert result.report["splitter"]["count"] == 8
    assert result.report["splitter"]["name"] == "LO_SPLITTER_1x8"
    assert result.report["fanout"]["route_count"] == 8
    assert result.report["fanout"]["crossing_count"] == 0
    assert result.report["ports"]["optical_ports"] == 8 * 8 + 1 + 16
    assert result.report["ports"]["feedthrough_fibres"] == 8 * 8 + 1
    assert result.report["plan"]["lanes"] == 8
    assert small_accel.scale.lanes == 8
    assert card.name


def test_a_short_fanout_run_fails_the_bend_radius(cfg, tmp_path):
    card = larger_layout.load_card(
        _card(tmp_path, geometry={"splitter_gap_um": 1100.0})
    )
    _, _, _, report = _build(cfg, card, tmp_path)

    fanout = _check(report, "fanout")
    assert not report["passes"]
    assert not fanout["passes"]
    assert fanout["detail"].find("minimum fan-out bend radius") >= 0
    assert "below the 40 um minimum" in fanout["detail"]
    assert report["fanout"]["min_bend_radius_um"] < 40.0


def test_a_tight_feed_bend_fails_the_splitter(cfg, tmp_path):
    card = larger_layout.load_card(
        _card(tmp_path, geometry={"feed_bend_radius_um": 30.0})
    )
    _, _, _, report = _build(cfg, card, tmp_path)

    splitter = _check(report, "splitter")
    assert not report["passes"]
    assert not splitter["passes"]
    assert report["splitter"]["feed_route"]["bend_radius_um"] == pytest.approx(
        30.0, abs=0.01
    )
    assert report["splitter"]["measured_feed_bend_radius_um"] == pytest.approx(
        30.0, abs=0.01
    )
    assert "LO feedthrough bend radius 30 um is below the 40 um minimum" in splitter["detail"]


def test_a_missing_bank_cell_fails_the_bank(cfg, tmp_path):
    card = larger_layout.load_card()
    planned = larger_layout.plan(cfg, card)
    gds = larger_layout.build(cfg, card, planned, tmp_path / "bank.gds")

    def drop(cell):
        reference = next(
            ref for ref in cell.references if ref.cell_name == "MZM_L0_C0"
        )
        cell.remove(reference)

    _rewrite_gds(gds, lambda library, top: drop(top))
    report = larger_layout.report(cfg, card, planned, gds)

    bank = _check(report, "bank")
    assert not report["passes"]
    assert not bank["passes"]
    assert "missing 1 bank cell(s), starting with MZM_L0_C0" in bank["detail"]
    assert report["bank"]["missing_cells"] == ["MZM_L0_C0"]


def test_a_missing_fanout_route_fails_the_fanout(cfg, tmp_path):
    card = larger_layout.load_card()
    planned = larger_layout.plan(cfg, card)
    gds = larger_layout.build(cfg, card, planned, tmp_path / "bank.gds")

    def drop(cell):
        reference = next(
            ref for ref in cell.references if ref.cell_name == "ROUTE_LO_FANOUT_L0"
        )
        cell.remove(reference)

    _rewrite_gds(gds, lambda library, top: drop(top))
    report = larger_layout.report(cfg, card, planned, gds)

    fanout = _check(report, "fanout")
    assert not report["passes"]
    assert not fanout["passes"]
    assert "missing 1 fan-out route cell(s), starting with ROUTE_LO_FANOUT_L0" in fanout["detail"]
    assert report["fanout"]["missing_routes"] == ["ROUTE_LO_FANOUT_L0"]


def test_a_stray_layer_fails_the_layers(cfg, tmp_path):
    card = larger_layout.load_card()
    planned = larger_layout.plan(cfg, card)
    gds = larger_layout.build(cfg, card, planned, tmp_path / "bank.gds")

    def add_stray(library, cell):
        cell.add(gdstk.rectangle((10.0, 10.0), (20.0, 20.0), layer=0, datatype=0))

    _rewrite_gds(gds, add_stray)
    report = larger_layout.report(cfg, card, planned, gds)

    layers = _check(report, "layers")
    assert not report["passes"]
    assert not layers["passes"]
    assert "reserved 0/0" in layers["detail"]
    assert report["layers"]["reserved_0_0_used"] is True


def test_a_plan_count_mismatch_fails_the_plan_check(cfg, tmp_path):
    card = larger_layout.load_card()
    planned = larger_layout.plan(cfg, card)
    gds = larger_layout.build(cfg, card, planned, tmp_path / "bank.gds")
    planned["plan"]["optical_ports"] = 160

    report = larger_layout.report(cfg, card, planned, gds)

    plan = _check(report, "plan")
    assert not report["passes"]
    assert not plan["passes"]
    assert "optical_ports is 161, plan expects 160" in plan["detail"]


def test_moving_a_hybrid_reference_fails_bank_and_fanout_endpoints(cfg, tmp_path):
    card = larger_layout.load_card()
    planned = larger_layout.plan(cfg, card)
    gds = larger_layout.build(cfg, card, planned, tmp_path / "bank.gds")

    def mutate(library, top):
        _move_top_reference(library, top, "HOMODYNE_HYBRID_L0", 40.0, 25.0)

    _rewrite_gds(gds, mutate)
    report = larger_layout.report(cfg, card, planned, gds)

    bank = _check(report, "bank")
    fanout = _check(report, "fanout")
    assert not report["passes"]
    assert not bank["passes"]
    assert not fanout["passes"]
    assert report["bank"]["gds_lane_y_um"][0] == pytest.approx(-9495.0 + 25.0, abs=0.01)
    assert report["bank"]["placement_problems"]
    assert any(
        "HOMODYNE_HYBRID_L0" in problem
        for problem in report["bank"]["placement_problems"]
    )
    assert report["fanout"]["endpoint_problems"]
    assert any(
        "ROUTE_LO_FANOUT_L0" in problem
        for problem in report["fanout"]["endpoint_problems"]
    )
    assert "HOMODYNE_HYBRID_L0" in bank["detail"]


def test_swapping_two_fanout_references_fails_order_and_crossings(cfg, tmp_path):
    card = larger_layout.load_card()
    planned = larger_layout.plan(cfg, card)
    gds = larger_layout.build(cfg, card, planned, tmp_path / "bank.gds")

    def mutate(library, top):
        _swap_top_references(library, top, "ROUTE_LO_FANOUT_L0", "ROUTE_LO_FANOUT_L1")

    _rewrite_gds(gds, mutate)
    report = larger_layout.report(cfg, card, planned, gds)

    fanout = _check(report, "fanout")
    assert not report["passes"]
    assert not fanout["passes"]
    assert report["fanout"]["output_order_matches_lane_order"] is False
    assert report["fanout"]["placement_problems"]
    assert report["fanout"]["endpoint_problems"]
    assert report["fanout"]["crossing_count"] > 0
    assert report["fanout"]["crossings"]


def test_a_compressed_route_polygon_fails_actual_endpoints_and_bend_radius(cfg, tmp_path):
    card = larger_layout.load_card()
    planned = larger_layout.plan(cfg, card)
    gds = larger_layout.build(cfg, card, planned, tmp_path / "bank.gds")

    def mutate(library, top):
        cell = _reference(library, "ROUTE_LO_FANOUT_L0")
        for polygon in list(cell.polygons):
            if polygon.layer == 1 and polygon.datatype == 0:
                points = [(float(x) * 0.5, float(y)) for x, y in polygon.points]
                layer, datatype = polygon.layer, polygon.datatype
                cell.remove(polygon)
                cell.add(gdstk.Polygon(points, layer=layer, datatype=datatype))

    _rewrite_gds(gds, mutate)
    report = larger_layout.report(cfg, card, planned, gds)

    fanout = report["fanout"]
    assert not report["passes"]
    assert not _check(report, "fanout")["passes"]
    assert fanout["min_bend_radius_um"] is not None
    assert fanout["min_bend_radius_um"] < 40.0
    assert any(
        "ROUTE_LO_FANOUT_L0" in problem for problem in fanout["endpoint_problems"]
    )
    assert fanout["routes"][0]["end_um"][0] == pytest.approx(10729.0 + 835.0, abs=0.1)
    assert "below the 40 um minimum" in _check(report, "fanout")["detail"]


def test_a_missing_sin_core_polygon_fails_fanout_measurement(cfg, tmp_path):
    card = larger_layout.load_card()
    planned = larger_layout.plan(cfg, card)
    gds = larger_layout.build(cfg, card, planned, tmp_path / "bank.gds")

    def mutate(library, top):
        cell = _reference(library, "ROUTE_LO_FANOUT_L0")
        for polygon in list(cell.polygons):
            if polygon.layer == 1 and polygon.datatype == 0:
                cell.remove(polygon)

    _rewrite_gds(gds, mutate)
    report = larger_layout.report(cfg, card, planned, gds)

    fanout = report["fanout"]
    assert not report["passes"]
    assert not _check(report, "fanout")["passes"]
    assert fanout["route_count"] == 15
    assert fanout["missing_routes"] == []
    assert any(
        "ROUTE_LO_FANOUT_L0" in problem
        for problem in fanout["extraction_problems"]
    )
    assert "sin_core" in _check(report, "fanout")["detail"]


def test_moving_the_splitter_fails_placement_and_fanout_starts(cfg, tmp_path):
    card = larger_layout.load_card()
    planned = larger_layout.plan(cfg, card)
    gds = larger_layout.build(cfg, card, planned, tmp_path / "bank.gds")

    def mutate(library, top):
        _move_top_reference(library, top, "LO_SPLITTER_1x16", 50.0, 0.0)

    _rewrite_gds(gds, mutate)
    report = larger_layout.report(cfg, card, planned, gds)

    splitter = _check(report, "splitter")
    fanout = _check(report, "fanout")
    assert not report["passes"]
    assert not splitter["passes"]
    assert not fanout["passes"]
    assert report["splitter"]["gds_origin_um"] == pytest.approx([10619.0, 0.0])
    assert report["splitter"]["placement_problems"]
    assert report["fanout"]["endpoint_problems"]
    assert any(
        "ROUTE_LO_FANOUT_L0" in problem
        for problem in report["fanout"]["endpoint_problems"]
    )


def test_moving_a_route_into_its_neighbour_fails_actual_clearance(cfg, tmp_path):
    card = larger_layout.load_card()
    planned = larger_layout.plan(cfg, card)
    gds = larger_layout.build(cfg, card, planned, tmp_path / "bank.gds")

    def mutate(library, top):
        _move_top_reference(library, top, "ROUTE_LO_FANOUT_L4", 0.0, 12.0)

    _rewrite_gds(gds, mutate)
    report = larger_layout.report(cfg, card, planned, gds)

    fanout = report["fanout"]
    assert not report["passes"]
    assert not _check(report, "fanout")["passes"]
    assert fanout["min_edge_gap_um"] is not None
    assert fanout["min_edge_gap_um"] <= fanout["drc_min_gap_um"]
    assert fanout["overlap_count"] > 0
    assert fanout["endpoint_problems"]


def test_rotating_a_bank_reference_fails_actual_placement(cfg, tmp_path):
    card = larger_layout.load_card()
    planned = larger_layout.plan(cfg, card)
    gds = larger_layout.build(cfg, card, planned, tmp_path / "bank.gds")

    def mutate(library, top):
        reference = next(ref for ref in top.references if ref.cell_name == "MZM_L0_C0")
        origin = reference.origin
        cell = _reference(library, "MZM_L0_C0")
        top.remove(reference)
        top.add(gdstk.Reference(cell, origin=origin, rotation=90.0))

    _rewrite_gds(gds, mutate)
    report = larger_layout.report(cfg, card, planned, gds)

    bank = _check(report, "bank")
    assert not report["passes"]
    assert not bank["passes"]
    assert report["bank"]["placement_problems"]
    assert any(
        "MZM_L0_C0" in problem for problem in report["bank"]["placement_problems"]
    )
    assert "rotation" in bank["detail"]


def test_a_shortened_feed_polygon_fails_actual_endpoint_and_bend_radius(cfg, tmp_path):
    card = larger_layout.load_card()
    planned = larger_layout.plan(cfg, card)
    gds = larger_layout.build(cfg, card, planned, tmp_path / "bank.gds")

    def mutate(library, top):
        cell = _reference(library, "ROUTE_LO_FEED")
        for polygon in list(cell.polygons):
            if polygon.layer == 1 and polygon.datatype == 0:
                points = [(float(x) * 0.5, float(y)) for x, y in polygon.points]
                layer, datatype = polygon.layer, polygon.datatype
                cell.remove(polygon)
                cell.add(gdstk.Polygon(points, layer=layer, datatype=datatype))

    _rewrite_gds(gds, mutate)
    report = larger_layout.report(cfg, card, planned, gds)

    splitter = _check(report, "splitter")
    assert not report["passes"]
    assert not splitter["passes"]
    assert report["splitter"]["feed_route"]["end_um"][0] == pytest.approx(10469.0, abs=0.01)
    assert report["splitter"]["feed_route"]["bend_radius_um"] == pytest.approx(
        20.0, abs=0.01
    )
    assert "LO feedthrough does not end at the splitter LO_IN port" in splitter["detail"]
    assert "below the 40 um minimum" in splitter["detail"]
    assert report["splitter"]["feed_core_overlap"] is False
    assert report["splitter"]["feed_splitter_overlap"] is False
    assert report["splitter"]["feed_splitter_input_clearance_um"] == pytest.approx(
        100.0, abs=0.5
    )
    assert any(
        "does not touch the splitter input" in problem
        for problem in report["splitter"]["feed_polygon_clearance_problems"]
    )


def test_a_feed_polygon_too_close_to_or_over_the_core_site_fails_polygon_clearance(
    cfg, tmp_path
):
    card = larger_layout.load_card()
    planned = larger_layout.plan(cfg, card)
    gds = larger_layout.build(cfg, card, planned, tmp_path / "bank.gds")

    _shift_feed_polygon(gds, -100.95)
    report = larger_layout.report(cfg, card, planned, gds)
    splitter_check = _check(report, "splitter")
    splitter = report["splitter"]
    assert not report["passes"]
    assert not splitter_check["passes"]
    assert splitter["feed_route_measured_from_gds"] is True
    assert splitter["feed_intrusions"] == []
    assert splitter["feed_core_overlap"] is False
    assert splitter["feed_core_clearance_um"] == pytest.approx(0.15, abs=0.03)
    assert any(
        "clearance to the core site" in problem and "below the" in problem
        for problem in splitter["feed_polygon_clearance_problems"]
    )
    assert "below the 0.25 um minimum" in splitter_check["detail"]

    _shift_feed_polygon(gds, -0.25)
    report = larger_layout.report(cfg, card, planned, gds)
    splitter_check = _check(report, "splitter")
    splitter = report["splitter"]
    assert not report["passes"]
    assert not splitter_check["passes"]
    assert splitter["feed_route_measured_from_gds"] is True
    assert splitter["feed_intrusions"] == []
    assert splitter["feed_core_overlap"] is True
    assert splitter["feed_core_clearance_um"] == pytest.approx(0.0, abs=0.001)
    assert any(
        "overlaps the core site" in problem
        for problem in splitter["feed_polygon_clearance_problems"]
    )
    assert "overlaps the core site" in splitter_check["detail"]


def test_a_feed_polygon_into_the_splitter_input_fails_polygon_clearance(cfg, tmp_path):
    card = larger_layout.load_card()
    planned = larger_layout.plan(cfg, card)
    gds = larger_layout.build(cfg, card, planned, tmp_path / "bank.gds")

    _shift_feed_polygon(gds, 5.0)
    report = larger_layout.report(cfg, card, planned, gds)
    splitter_check = _check(report, "splitter")
    splitter = report["splitter"]
    assert not report["passes"]
    assert not splitter_check["passes"]
    assert splitter["feed_route_measured_from_gds"] is True
    assert splitter["feed_route"]["end_um"] == pytest.approx([10574.0, 0.0], abs=0.05)
    assert splitter["feed_core_overlap"] is False
    assert splitter["feed_splitter_overlap"] is True
    assert splitter["feed_splitter_input_clearance_um"] == pytest.approx(
        0.0, abs=0.001
    )
    assert any(
        "overlaps the splitter input" in problem
        for problem in splitter["feed_polygon_clearance_problems"]
    )
    assert "overlaps the splitter input" in splitter_check["detail"]


def test_moving_down_the_feed_polygon_fails_actual_top_and_splitter_endpoints(cfg, tmp_path):
    card = larger_layout.load_card()
    planned = larger_layout.plan(cfg, card)
    gds = larger_layout.build(cfg, card, planned, tmp_path / "bank.gds")

    def mutate(library, top):
        cell = _reference(library, "ROUTE_LO_FEED")
        for polygon in list(cell.polygons):
            if polygon.layer == 1 and polygon.datatype == 0:
                points = [(float(x), float(y) - 50.0) for x, y in polygon.points]
                layer, datatype = polygon.layer, polygon.datatype
                cell.remove(polygon)
                cell.add(gdstk.Polygon(points, layer=layer, datatype=datatype))

    _rewrite_gds(gds, mutate)
    report = larger_layout.report(cfg, card, planned, gds)

    splitter = _check(report, "splitter")
    assert not report["passes"]
    assert not splitter["passes"]
    assert report["splitter"]["feed_route"]["start_um"] == pytest.approx(
        [10369.0, 9941.5], abs=0.01
    )
    assert report["splitter"]["feed_route"]["end_um"] == pytest.approx(
        [10569.0, -50.0], abs=0.01
    )
    assert "LO feedthrough does not start at the top die edge" in splitter["detail"]
    assert "LO feedthrough does not end at the splitter LO_IN port" in splitter["detail"]


def test_a_missing_feed_sin_core_polygon_fails_splitter_measurement(cfg, tmp_path):
    card = larger_layout.load_card()
    planned = larger_layout.plan(cfg, card)
    gds = larger_layout.build(cfg, card, planned, tmp_path / "bank.gds")

    def mutate(library, top):
        cell = _reference(library, "ROUTE_LO_FEED")
        for polygon in list(cell.polygons):
            if polygon.layer == 1 and polygon.datatype == 0:
                cell.remove(polygon)

    _rewrite_gds(gds, mutate)
    report = larger_layout.report(cfg, card, planned, gds)

    splitter = _check(report, "splitter")
    assert not report["passes"]
    assert not splitter["passes"]
    assert report["splitter"]["feed_route"] is None
    assert report["splitter"]["feed_route_measured_from_gds"] is False
    assert any(
        "ROUTE_LO_FEED" in problem and "sin_core" in problem
        for problem in report["splitter"]["feed_extraction_problems"]
    )
    assert "sin_core" in splitter["detail"]


@pytest.mark.parametrize(
    ("values", "match"),
    [
        ({"splitter_gap_um": 0.0}, "positive number"),
        ({"feed_offset_um": 0.0}, "positive number"),
        ({"feed_bend_radius_um": -1.0}, "positive number"),
        (
            {"feed_offset_um": 300.0, "splitter_gap_um": 300.0},
            "must be smaller than",
        ),
        (
            {"feed_bend_radius_um": 200.0, "feed_offset_um": 200.0},
            "must be larger than",
        ),
    ],
)
def test_invalid_layout_card_values_are_refused(tmp_path, values, match):
    with pytest.raises(larger_layout.LargerLayoutError, match=match):
        larger_layout.load_card(_card(tmp_path, geometry=values))


def test_a_card_missing_a_section_is_refused(tmp_path):
    payload = yaml.safe_load(larger_layout.CARD_PATH.read_text(encoding="utf-8"))
    payload.pop("geometry")
    path = tmp_path / "larger_layout.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    with pytest.raises(larger_layout.LargerLayoutError, match="has no 'geometry' entry"):
        larger_layout.load_card(path)


def test_a_missing_card_or_gds_is_an_error(tmp_path, cfg):
    with pytest.raises(larger_layout.LargerLayoutError, match="not found"):
        larger_layout.load_card(tmp_path / "absent.yaml")
    card = larger_layout.load_card()
    planned = larger_layout.plan(cfg, card)
    with pytest.raises(larger_layout.LargerLayoutError, match="larger bank GDS not found"):
        larger_layout.report(cfg, card, planned, tmp_path / "absent.gds")


def test_the_larger_accelerator_doc_describes_the_bank_layout(cfg, tmp_path):
    card = larger_layout.load_card()
    planned = larger_layout.plan(cfg, card)
    gds = larger_layout.build(cfg, card, planned, tmp_path / "bank.gds")
    report = larger_layout.report(cfg, card, planned, gds)
    doc = (ROOT / "docs" / "larger-accelerator.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert report["passes"], report["failures"]
    assert "pta larger-layout" in doc
    assert "configs/larger_layout.yaml" in doc
    assert ARTIFACTS["larger_layout"] in doc
    for phrase in (
        "pta_larger_bank.gds",
        "pta_larger_bank.svg",
        "larger_layout_report.json",
        "1266",
        "127",
        "1×16",
        "0 crossings",
        "105.0",
        "161 optical ports",
        "129 feedthrough fibres",
        "freeform core",
    ):
        assert phrase in doc, f"docs/larger-accelerator.md no longer states {phrase!r}"
    for check in report["checks"]:
        assert f"`{check['check']}`" in doc, (
            f"docs/larger-accelerator.md no longer names the {check['check']!r} check"
        )
    for artifact in (
        ARTIFACTS["larger_layout_gds"],
        ARTIFACTS["larger_layout_svg"],
        ARTIFACTS["larger_layout"],
    ):
        assert artifact in readme
    assert "pta larger-layout" in readme
