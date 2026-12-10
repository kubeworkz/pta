"""The test structures have to be drawn, and every check has to fail on the mistake it names.

A block that only passes proves nothing, so each test draws the shipped block and then reads
the report back with one thing changed: a ring at another radius, a guide at another length,
a kerf pair at another gap, a mark missing from the GDS, a slot too small, a layer the map
does not name, or a die that leaves no room in the field. The finding must name the figure,
not just raise the count.

The block is drawn in the test rather than taken from ``artifacts/``: a test that needs the
45 MB build cannot say which number broke, and the figures it checks against are the card's
own.
"""

from __future__ import annotations

import json

import gdstk
import pytest
import yaml

from pta import teststruct as teststruct_module

#: A die small enough for the test to reason about, and the field the frame card names.
DIE = (0.0, 0.0, 2000.0, 300.0)
FIELD = (26000.0, 33000.0)


def _card(tmp_path, **changes):
    """The shipped card with some entries changed, written beside the test's files."""
    payload = yaml.safe_load(teststruct_module.CARD_PATH.read_text(encoding="utf-8"))
    for key, value in changes.items():
        payload[key] = value
    path = tmp_path / "test_structures.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _built(tmp_path, card_path=None):
    """The shipped block (or one drawn from ``card_path``), as the GDS and its card."""
    card = teststruct_module.load_card(card_path)
    gds = teststruct_module.build(card, teststruct_module.plan(card), tmp_path / "structures.gds")
    return card, gds


def _report(card, gds, die=DIE, field=FIELD):
    return teststruct_module.report(card, gds, die, field)


def _check(report: dict, name: str) -> dict:
    return next(check for check in report["checks"] if check["check"] == name)


def _rings(**change):
    """The shipped ring list with one entry's numbers changed."""
    rings = [
        {"name": "RING_MONITOR_10UM", "radius_um": 10.0, "width_um": 1.2, "gap_um": 0.3},
        {"name": "RING_MONITOR_15UM", "radius_um": 15.0, "width_um": 1.2, "gap_um": 0.3},
        {"name": "RING_MONITOR_20UM", "radius_um": 20.0, "width_um": 1.2, "gap_um": 0.3},
    ]
    rings[0].update(change)
    return rings


def test_the_block_drawn_from_the_shipped_card_passes_every_check(tmp_path):
    card, gds = _built(tmp_path)

    report = _report(card, gds)

    assert report["passes"], [check for check in report["checks"] if not check["passes"]]
    assert report["counts"] == {
        "rings": 3,
        "cutbacks": 3,
        "kerfs": 2,
        "marks": 4,
        "structures": 8,
    }
    drawn = {
        (polygon.layer, polygon.datatype)
        for polygon in teststruct_module._top_cell(gds).get_polygons(depth=None)
    }
    assert drawn == set(card.layers.values())


def test_a_missing_card_is_an_error(tmp_path):
    with pytest.raises(teststruct_module.TestStructureError, match="not found"):
        teststruct_module.load_card(tmp_path / "absent.yaml")


def test_a_card_that_puts_a_structure_on_the_shuttle_layer_is_refused(tmp_path):
    path = _card(tmp_path, layers={"core": [1, 0], "mark": [0, 0]})
    with pytest.raises(teststruct_module.TestStructureError, match="reserves"):
        teststruct_module.load_card(path)


def test_a_ring_drawn_at_another_radius_is_reported(tmp_path):
    _card_ref, gds = _built(tmp_path)
    other = teststruct_module.load_card(_card(tmp_path, rings=_rings(radius_um=12.0)))

    report = _report(other, gds)

    rings = _check(report, "rings")
    assert not rings["passes"]
    assert "RING_MONITOR_10UM" in rings["detail"]
    assert "radius 10.000 um" in rings["detail"]


def test_a_cutback_guide_at_another_length_is_reported(tmp_path):
    _card_ref, gds = _built(tmp_path)
    other = teststruct_module.load_card(
        _card(
            tmp_path,
            cutbacks=[
                {"name": "CUTBACK_1MM", "length_um": 1200.0},
                {"name": "CUTBACK_2MM", "length_um": 2400.0},
                {"name": "CUTBACK_3MM", "length_um": 3600.0},
            ],
        )
    )

    report = _report(other, gds)

    cutbacks = _check(report, "cutbacks")
    assert not cutbacks["passes"]
    assert "1000.000 um long" in cutbacks["detail"]
    assert "1200.000 um" in cutbacks["detail"]


def test_cutbacks_of_equal_length_have_no_slope_to_report(tmp_path):
    path = _card(
        tmp_path,
        cutbacks=[
            {"name": "CUTBACK_1MM", "length_um": 1000.0},
            {"name": "CUTBACK_2MM", "length_um": 1000.0},
        ],
    )
    card, gds = _built(tmp_path, path)

    report = _report(card, gds)

    cutbacks = _check(report, "cutbacks")
    assert not cutbacks["passes"]
    assert "no slope" in cutbacks["detail"]


def test_a_kerf_pair_at_another_gap_is_reported(tmp_path):
    _card_ref, gds = _built(tmp_path)
    other = teststruct_module.load_card(
        _card(
            tmp_path,
            kerfs=[
                {"name": "KERF_500NM", "length_um": 500.0, "gap_um": 1.0},
                {"name": "KERF_2UM", "length_um": 500.0, "gap_um": 2.0},
            ],
        )
    )

    report = _report(other, gds)

    kerfs = _check(report, "kerfs")
    assert not kerfs["passes"]
    assert "KERF_500NM" in kerfs["detail"]
    assert "0.500 um apart" in kerfs["detail"]


def test_a_mark_missing_from_the_block_is_reported(tmp_path):
    card, gds = _built(tmp_path)
    library = gdstk.read_gds(str(gds))
    top = library.top_level()[0]
    missing = next(ref for ref in top.references if ref.cell.name == "ALIGN_MARK_3")
    top.remove(missing)
    library.write_gds(str(gds))

    report = _report(card, gds)

    marks = _check(report, "marks")
    assert not marks["passes"]
    assert "ALIGN_MARK_3: not drawn" in marks["detail"]


def test_a_structure_wider_than_its_slot_is_reported(tmp_path):
    path = _card(
        tmp_path,
        slot={"width_um": 1000.0, "height_um": 700.0, "gap_um": 200.0, "columns": 2,
              "margin_um": 250.0},
    )
    card, gds = _built(tmp_path, path)

    report = _report(card, gds)

    slots = _check(report, "slots")
    assert not slots["passes"]
    assert "CUTBACK_3MM" in slots["detail"]
    assert "does not fit its" in slots["detail"]


def test_a_layer_the_map_does_not_name_is_reported(tmp_path):
    path = _card(tmp_path, layers={"core": [1, 0], "mark": [21, 0]})
    card, gds = _built(tmp_path, path)

    report = _report(card, gds)

    layers = _check(report, "layers")
    assert not layers["passes"]
    assert "21/0" in layers["detail"]
    assert "not in the layer map" in layers["detail"]


def test_a_block_that_leaves_no_room_beside_the_die_is_reported(tmp_path):
    card, gds = _built(tmp_path)

    report = _report(card, gds, die=(0.0, 0.0, 25000.0, 300.0))

    fit = _check(report, "fit")
    assert not fit["passes"]
    assert "does not fit" in fit["detail"]
    assert "26000 x 33000" in fit["detail"]


def test_the_summary_names_the_structures_and_the_failed_checks(tmp_path):
    card, gds = _built(tmp_path)

    line = teststruct_module.summarize(_report(card, gds, die=(0.0, 0.0, 25000.0, 300.0)))

    assert line.startswith("FAIL test structures (local):")
    assert "3 ring(s)" in line
    assert "1 failed check(s)" in line


def test_run_writes_the_block_gds_and_its_report(tmp_path, cfg):
    frame_report = tmp_path / "frame_report.json"
    frame_report.write_text(json.dumps({"die_um": list(DIE)}), encoding="utf-8")
    tested = teststruct_module.run(
        cfg.with_overrides(artifacts_dir=str(tmp_path)), frame_report=frame_report
    )

    assert tested.gds_path.is_file()
    assert tested.report_path.is_file()
    assert tested.report["passes"], [c for c in tested.report["checks"] if not c["passes"]]
    assert tested.report["die_um"] == list(DIE)
