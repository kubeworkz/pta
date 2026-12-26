"""The bench carrier fan-out has to be drawn, and every check has to fail on its mistake.

Each test builds a small manifest, draws its fan-out with the shipped card, and then reads
the report back with one thing changed: a manifest pad that is not 40 um, a missing
leader, a card on a design layer or the shuttle's reserved layer, or a pitch the pads
cannot meet. The finding must name the pad or the entry, not just raise the count.

The bench plan is checked against the shipped manifest's terminal names and the full test
point set, so the pad map in ``docs/bench-system.md`` cannot drift from the drawing.
"""

from __future__ import annotations

import json
from pathlib import Path

import gdstk
import pytest
import yaml

from pta import bench as bench_module

ROOT = Path(__file__).resolve().parents[1]


def _manifest(tmp_path, pad_size=(40.0, 40.0), remove=()):
    """A small four-pad manifest: top row two pads, bottom row two pads, die 1000 x 200 um."""
    terminals = [
        {
            "name": "RF_P_MZM_L0_C0",
            "net": "NET_RF_P_MZM_L0_C0",
            "kind": "rf",
            "role": "mzm_rf_p",
            "layer": "rf_metal",
            "lane": 0,
            "line": 0,
            "center_um": [100.0, 150.0],
            "pad_size_um": list(pad_size),
        },
        {
            "name": "RF_G_MZM_L0_C0",
            "net": "NET_RF_G_MZM_L0_C0",
            "kind": "rf",
            "role": "mzm_rf_g",
            "layer": "rf_metal",
            "lane": 0,
            "line": 0,
            "center_um": [200.0, 150.0],
            "pad_size_um": list(pad_size),
        },
        {
            "name": "HEAT_LO_0",
            "net": "NET_HEAT_LO_0",
            "kind": "thermal",
            "role": "hybrid_lo_arm",
            "layer": "heater",
            "lane": 0,
            "center_um": [300.0, 50.0],
            "pad_size_um": list(pad_size),
        },
        {
            "name": "PD_POS_0",
            "net": "NET_PD_POS_0",
            "kind": "detector",
            "role": "pd_pos",
            "layer": "rf_metal",
            "lane": 0,
            "center_um": [400.0, 50.0],
            "pad_size_um": list(pad_size),
        },
    ]
    terminals = [terminal for terminal in terminals if terminal["name"] not in remove]
    payload = {
        "bounds_um": {"x_min": 0.0, "y_min": 0.0, "x_max": 1000.0, "y_max": 200.0},
        "terminals": terminals,
    }
    path = tmp_path / "layout_manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _card(tmp_path, **changes):
    payload = yaml.safe_load(bench_module.CARD_PATH.read_text(encoding="utf-8"))
    for key, value in changes.items():
        if isinstance(value, dict):
            payload[key].update(value)
        else:
            payload[key] = value
    path = tmp_path / "bench_carrier.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _drawn(tmp_path, card_path=None, manifest_path=None):
    card = bench_module.load_card(card_path or bench_module.CARD_PATH)
    die, terminals = bench_module.load_manifest(manifest_path or _manifest(tmp_path))
    planned = bench_module.plan(card, die, terminals)
    gds = bench_module.build(card, planned, tmp_path / "bench.gds")
    return card, planned, gds, bench_module.report(card, planned, gds)


def _check(report: dict, name: str) -> dict:
    return next(check for check in report["checks"] if check["check"] == name)


def test_fanout_for_a_small_manifest_passes_every_check(tmp_path):
    _card_ref, planned, gds, report = _drawn(tmp_path)

    assert report["passes"], [check for check in report["checks"] if not check["passes"]]
    # Top row: the two pads above the die centreline, left to right. Bottom row: the rest.
    assert report["counts"]["row_counts"] == [2, 2]
    assert [(pad["pad"], pad["test_point"], pad["row_name"]) for pad in planned["pads"]] == [
        ("RF_P_MZM_L0_C0", "TP01", "top"),
        ("RF_G_MZM_L0_C0", "TP02", "top"),
        ("HEAT_LO_0", "TP03", "bottom"),
        ("PD_POS_0", "TP04", "bottom"),
    ]
    assert report["counts"]["terminals"] == 4
    assert report["counts"]["rf"] == 2
    assert report["counts"]["thermal"] == 1
    assert report["counts"]["detector"] == 1
    drawn = {
        (polygon.layer, polygon.datatype)
        for polygon in bench_module._top_cell(gds).get_polygons(depth=None)
    }
    assert drawn == {(30, 0), (31, 0), (32, 0)}


def test_the_svg_preview_shows_every_test_point(tmp_path):
    card, planned, _gds, _report = _drawn(tmp_path)
    svg = bench_module.preview(card, planned, tmp_path / "preview.svg")
    text = svg.read_text(encoding="utf-8")

    assert text.startswith("<svg")
    assert "PTA bench carrier fan-out" in text
    import xml.etree.ElementTree as ET

    ET.fromstring(text)
    for pad in planned["pads"]:
        assert f'>{pad["test_point"]}</text>' in text, f"{pad['test_point']} is missing"
        assert f"<title>{pad['test_point']}: {pad['pad']}" in text
    assert text.count("<line") == len(planned["pads"])


def test_a_missing_card_is_an_error(tmp_path):
    with pytest.raises(bench_module.BenchCarrierError, match="not found"):
        bench_module.load_card(tmp_path / "absent.yaml")


def test_a_card_on_a_design_layer_is_refused(tmp_path):
    path = _card(tmp_path, layers={"metal": [1, 0]})
    with pytest.raises(bench_module.BenchCarrierError, match="design layer"):
        bench_module.load_card(path)


def test_a_card_on_the_shuttle_layer_is_refused(tmp_path):
    path = _card(tmp_path, layers={"outline": [0, 0]})
    with pytest.raises(bench_module.BenchCarrierError, match="reserves"):
        bench_module.load_card(path)


def test_a_pitch_tighter_than_the_pad_is_refused(tmp_path):
    path = _card(tmp_path, fanout={"pitch_um": 200.0})
    with pytest.raises(bench_module.BenchCarrierError, match="pitch"):
        bench_module.load_card(path)


def test_a_manifest_pad_that_is_not_40_um_is_reported(tmp_path):
    manifest = _manifest(tmp_path, pad_size=(50.0, 50.0))
    _card_ref, _planned, _gds, report = _drawn(tmp_path, manifest_path=manifest)

    pads = _check(report, "pads")
    assert not pads["passes"]
    assert "50 x 50 um" in pads["detail"]
    assert "RF_P_MZM_L0_C0" in pads["detail"]


def test_a_missing_leader_is_reported(tmp_path):
    card, planned, gds, _report = _drawn(tmp_path)
    library = gdstk.read_gds(str(gds))
    top = library.top_level()[0]
    metal = card.layers["metal"]
    leader = next(
        polygon
        for polygon in top.polygons
        if (polygon.layer, polygon.datatype) == metal
        and not bench_module._is_rectangle(
            polygon, card.fanout.test_pad_um, card.fanout.test_pad_um, 2e-3
        )
    )
    top.remove(leader)
    broken = tmp_path / "broken.gds"
    library.write_gds(str(broken))
    report = bench_module.report(card, planned, broken)

    leaders = _check(report, "leaders")
    assert not leaders["passes"]
    assert "leader" in leaders["detail"]


def test_a_manifest_with_no_terminals_is_an_error(tmp_path):
    path = tmp_path / "empty.json"
    path.write_text(json.dumps({"bounds_um": {"x_min": 0, "y_min": 0, "x_max": 1, "y_max": 1}}))
    with pytest.raises(bench_module.BenchCarrierError, match="terminals"):
        bench_module.load_manifest(path)


def test_the_bench_plan_lists_every_pad_and_test_point():
    payload = json.loads((ROOT / "artifacts" / "layout_manifest.json").read_text(encoding="utf-8"))
    bench_plan = (ROOT / "docs" / "bench-system.md").read_text(encoding="utf-8")
    report = json.loads(
        (ROOT / "artifacts" / "bench_carrier_report.json").read_text(encoding="utf-8")
    )

    assert report["passes"]
    assert report["counts"]["terminals"] == len(payload["terminals"]) == 80
    for terminal in payload["terminals"]:
        assert terminal["name"] in bench_plan, f"{terminal['name']} is missing from the bench plan"
    for row in report["pad_map"]:
        assert row["test_point"] in bench_plan, f"{row['test_point']} is missing from the bench plan"
        assert f"| {row['test_point']} |" in bench_plan or f" {row['test_point']} |" in bench_plan
    assert "pta_bench_carrier.gds" in bench_plan
    assert "pta_bench_carrier.svg" in bench_plan
    assert "TP01" in bench_plan and "TP80" in bench_plan
    svg = (ROOT / "artifacts" / "pta_bench_carrier.svg").read_text(encoding="utf-8")
    assert report["preview_svg"] and Path(report["preview_svg"]).is_file()
    for pad in report["pad_map"]:
        assert f'>{pad["test_point"]}</text>' in svg
