"""The die frame has to be drawn, and every check has to fail on the mistake it names.

A frame that only passes proves nothing, so each test builds a small design, draws its frame
with the shipped card, and then reads the report back with one thing changed: the card's
field, its scribe lane, its fill margin, the frame GDS itself, or the design. The finding
must name the number or the layer, not just raise the count.

The GDS is built in the test rather than taken from ``artifacts/``: a test that needs the
45 MB build cannot say which number broke, and the figures it checks against are the card's
own.
"""

from __future__ import annotations

import gdstk
import pytest
import yaml

from pta import frame as frame_module


def _design(tmp_path, boxes=((0.0, 0.0, 2000.0, 300.0),), name: str = "design.gds"):
    """A one-cell design: rectangles on the SiN layer, no frame."""
    cell = gdstk.Cell("DESIGN")
    for x0, y0, x1, y1 in boxes:
        cell.add(gdstk.rectangle((x0, y0), (x1, y1), layer=1, datatype=0))
    library = gdstk.Library()
    library.add(cell)
    path = tmp_path / name
    library.write_gds(str(path))
    return path


def _card(tmp_path, **changes):
    """The shipped card with some entries changed, written beside the design."""
    payload = yaml.safe_load(frame_module.CARD_PATH.read_text(encoding="utf-8"))
    for key, value in changes.items():
        if isinstance(value, dict):
            payload[key].update(value)
        else:
            payload[key] = value
    path = tmp_path / "die_frame.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _framed(tmp_path, card_path=None, design_gds=None, **changes):
    """Build the frame for one design and return the card, the frame path and the report."""
    design_gds = design_gds or _design(tmp_path)
    card = frame_module.load_card(card_path or _card(tmp_path, **changes))
    layout = frame_module.plan(frame_module.design_box(design_gds), card)
    frame_gds = frame_module.build(card, layout, tmp_path / "frame.gds")
    return card, frame_gds, frame_module.report(card, design_gds, frame_gds)


def _check(report: dict, name: str) -> dict:
    return next(check for check in report["checks"] if check["check"] == name)


def test_a_frame_drawn_around_a_design_passes_every_check(tmp_path):
    card, frame_gds, report = _framed(tmp_path)

    assert report["passes"], [check for check in report["checks"] if not check["passes"]]
    # The die is the design box, the gap, the ring and half a scribe lane on each side.
    margin = card.seal.gap_um + card.seal.width_um + 0.5 * card.scribe_um
    width, height = report["die_size_um"]
    assert width == pytest.approx(2000.0 + 2 * margin)
    assert height == pytest.approx(300.0 + 2 * margin)
    assert report["fill"]["squares"] > 0, "the frame drew no fill"
    drawn = {
        (polygon.layer, polygon.datatype)
        for polygon in frame_module._top_cell(frame_gds).get_polygons(depth=None)
    }
    assert drawn == set(card.layers.values())


def test_a_missing_card_is_an_error(tmp_path):
    with pytest.raises(frame_module.FrameError, match="not found"):
        frame_module.load_card(tmp_path / "absent.yaml")


def test_a_card_that_puts_the_frame_on_a_design_layer_is_refused(tmp_path):
    path = _card(tmp_path, layers={"seal": [1, 0]})
    with pytest.raises(frame_module.FrameError, match="design layer"):
        frame_module.load_card(path)


def test_a_card_that_puts_the_frame_on_the_shuttle_layer_is_refused(tmp_path):
    path = _card(tmp_path, layers={"outline": [0, 0]})
    with pytest.raises(frame_module.FrameError, match="reserves"):
        frame_module.load_card(path)


def test_a_die_that_does_not_fit_the_field_is_reported(tmp_path):
    _card_ref, _frame_gds, report = _framed(tmp_path, block_um=[1000.0, 1000.0])

    block = _check(report, "block")
    assert not block["passes"]
    assert "does not fit" in block["detail"]
    assert "1000 x 1000" in block["detail"]


def test_a_design_bigger_than_its_frame_is_reported(tmp_path):
    """The frame was drawn for one design; the design then grew past the ring."""
    card, frame_gds, _report = _framed(tmp_path)
    grew = _design(tmp_path, ((0.0, 0.0, 2100.0, 300.0),), name="grown.gds")
    report = frame_module.report(card, grew, frame_gds)

    clearance = _check(report, "clearance")
    assert not clearance["passes"]
    assert "reaches" in clearance["detail"]


def test_a_ring_with_a_gap_is_not_one_band(tmp_path):
    card = frame_module.load_card(_card(tmp_path))
    design = _design(tmp_path)
    layout = frame_module.plan(frame_module.design_box(design), card)
    inner, outer = layout["seal_inner_um"], layout["seal_outer_um"]
    width = inner[1] - outer[1]
    layer = card.layers["seal"]
    cell = gdstk.Cell("DIE_FRAME")
    # Three sides of the ring: the left bar is missing.
    cell.add(gdstk.rectangle((inner[0], inner[1]), (outer[2], inner[1] + width), layer=layer[0], datatype=layer[1]))
    cell.add(gdstk.rectangle((inner[0], outer[3] - width), (outer[2], outer[3]), layer=layer[0], datatype=layer[1]))
    cell.add(gdstk.rectangle((outer[2] - width, inner[1]), (outer[2], outer[3]), layer=layer[0], datatype=layer[1]))
    library = gdstk.Library()
    library.add(cell)
    frame_gds = tmp_path / "gapped.gds"
    library.write_gds(str(frame_gds))

    report = frame_module.report(card, design, frame_gds)
    seal = _check(report, "seal")
    assert not seal["passes"]
    assert "ring" in seal["detail"]


def test_a_scribe_lane_shorter_than_the_card_is_reported(tmp_path):
    card, frame_gds, _report = _framed(tmp_path)
    larger = frame_module.load_card(_card(tmp_path, scribe_um=2.0 * card.scribe_um))
    report = frame_module.report(larger, _design(tmp_path), frame_gds)

    scribe = _check(report, "scribe")
    assert not scribe["passes"]
    assert f"{2.0 * (0.5 * card.scribe_um):.3f} um of scribe lane" in scribe["detail"]


def test_fill_closer_than_the_margin_is_reported(tmp_path):
    card, frame_gds, _report = _framed(tmp_path)
    closer = frame_module.load_card(_card(tmp_path, fill={"margin_um": 2.0 * card.fill.margin_um}))
    report = frame_module.report(closer, _design(tmp_path), frame_gds)

    fill = _check(report, "fill")
    assert not fill["passes"]
    assert "closer than" in fill["detail"]


def test_a_frame_on_a_foreign_layer_is_reported(tmp_path):
    card, frame_gds, _report = _framed(tmp_path)
    library = gdstk.read_gds(str(frame_gds))
    library.top_level()[0].add(gdstk.rectangle((0.0, 0.0), (1.0, 1.0), layer=2, datatype=0))
    library.write_gds(str(frame_gds))

    report = frame_module.report(card, _design(tmp_path), frame_gds)
    layers = _check(report, "layers")
    assert not layers["passes"]
    assert "2/0" in layers["detail"]


def test_the_summary_names_the_die_and_the_failed_checks(tmp_path):
    _card_ref, _frame_gds, report = _framed(tmp_path, block_um=[1000.0, 1000.0])

    line = frame_module.summarize(report)
    assert line.startswith("FAIL frame (local):")
    assert "1 failed check(s)" in line


def test_run_writes_the_frame_gds_and_its_report(tmp_path, cfg):
    design = _design(tmp_path, name="chip.gds")
    card = _card(tmp_path)
    framed = frame_module.run(
        cfg.with_overrides(artifacts_dir=str(tmp_path)), card_path=card, gds_path=design
    )

    assert framed.gds_path.is_file()
    assert framed.report_path.is_file()
    assert framed.report["passes"], [c for c in framed.report["checks"] if not c["passes"]]
