"""The cell library has to be checked, and every check has to fail on the mistake it names.

A library that only passes proves nothing, so each test draws a small chip that matches the
shipped card and then reads the report back with one thing changed: a device whose kind is
not in the card, a cell at another size, a cell with a layer its entry does not declare, a
port count the card does not say, a port off the metal, a card layer the layer map does not
name, or a scaled placement. The finding must name the cell or the number, not just raise a
count.

The chip is drawn in the test from the card's own numbers, so a figure that breaks is one
the card holds and not one the test invented.
"""

from __future__ import annotations

import json

import gdstk
import pytest
import yaml

from pta import cells as cells_module
from pta.submission import load_map


def _rect(x0, y0, x1, y1, layer, datatype):
    return gdstk.rectangle((x0, y0), (x1, y1), layer=layer, datatype=datatype)


def _chip(tmp_path, card, **changes):
    """A chip where every card cell is drawn once at the card's size, plus its manifest.

    One port per declared port sits on the left edge, so the port check has real metal to
    find. ``changes`` edits the drawn cell of one kind by name, before the GDS is written.
    """
    names = {entry.name: key for key, entry in load_map().layers.items()}
    top = gdstk.Cell("TEST_CHIP")
    library = gdstk.Library()
    library.add(top)
    blocks = []
    for rule in card.cells:
        width, height = rule.size_um
        cell = gdstk.Cell(rule.name)
        for index, name in enumerate(rule.layers):
            key = names[name]
            inset = 0.0 if index == 0 else 1.0
            cell.add(
                _rect(
                    -0.5 * width + inset,
                    -0.5 * height + inset,
                    0.5 * width - inset,
                    0.5 * height - inset,
                    key[0],
                    key[1],
                )
            )
        edit = changes.get(rule.kind)
        if edit is not None:
            edit(cell, rule)
        library.add(cell)
        top.add(gdstk.Reference(cell, origin=(100.0, 100.0)))
        ports = {
            f"P{index}": {
                "center": [-0.5 * width, -0.5 * height + (index + 1) * height / (rule.ports + 1)],
                "direction": 0.0,
            }
            for index in range(rule.ports)
        }
        blocks.append(
            {
                "name": rule.name,
                "kind": rule.kind,
                "status": "analytic",
                "bounds_um": [-0.5 * width, -0.5 * height, 0.5 * width, 0.5 * height],
                "ports": ports,
            }
        )
    gds = tmp_path / "chip.gds"
    library.write_gds(str(gds))
    manifest = {"blocks": blocks}
    return gds, manifest


def _card(tmp_path, **changes):
    """The shipped card with some entries changed, written beside the test's files."""
    payload = yaml.safe_load(cells_module.CARD_PATH.read_text(encoding="utf-8"))
    for key, value in changes.items():
        payload[key] = value
    path = tmp_path / "pdk_cells.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _check(report: dict, name: str) -> dict:
    return next(check for check in report["checks"] if check["check"] == name)


def _cells(payload) -> list:
    return payload["cells"]


def test_a_chip_drawn_to_the_card_passes_every_check(tmp_path):
    card = cells_module.load_card()
    gds, manifest = _chip(tmp_path, card)

    report = cells_module.report(card, gds, manifest)

    assert report["passes"], [check for check in report["checks"] if not check["passes"]]
    assert report["counts"]["kinds"] == len({rule.kind for rule in card.cells})
    assert report["counts"]["variants"] == len(card.cells)
    assert report["counts"]["devices"] == len(card.cells)


def test_a_missing_card_is_an_error(tmp_path):
    with pytest.raises(cells_module.CellLibraryError, match="not found"):
        cells_module.load_card(tmp_path / "absent.yaml")


def test_a_card_that_does_not_declare_the_port_layer_is_refused(tmp_path):
    payload = yaml.safe_load(cells_module.CARD_PATH.read_text(encoding="utf-8"))
    payload["port_layer"] = "rf_metal"
    path = tmp_path / "pdk_cells.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(cells_module.CellLibraryError, match="ports on 'rf_metal'"):
        cells_module.load_card(path)


def test_a_card_that_drops_a_kind_reports_the_devices_it_leaves_out(tmp_path):
    shipped = cells_module.load_card()
    gds, manifest = _chip(tmp_path, shipped)
    dropped = _cells(yaml.safe_load(cells_module.CARD_PATH.read_text(encoding="utf-8")))
    dropped = [entry for entry in dropped if entry["kind"] != "wdm_mux"]
    card = cells_module.load_card(_card(tmp_path, cells=dropped))

    report = cells_module.report(card, gds, manifest)

    cells = _check(report, "cells")
    assert not cells["passes"]
    assert "WDM_MUX_2LINE (wdm_mux)" in cells["detail"]


def test_a_cell_drawn_at_another_size_is_reported(tmp_path):
    card = cells_module.load_card()
    gds, manifest = _chip(
        tmp_path,
        card,
        tfln_mzm=lambda cell, rule: cell.add(
            _rect(-2500.0, -24.0, 2500.0, 30.0, 1, 0)
        ),
    )

    report = cells_module.report(card, gds, manifest)

    geometry = _check(report, "geometry")
    assert not geometry["passes"]
    assert "TFLN_MZM" in geometry["detail"]
    assert "5000.000 x 54.000 um" in geometry["detail"]


def test_a_cell_with_an_undeclared_layer_is_reported(tmp_path):
    card = cells_module.load_card()
    gds, manifest = _chip(
        tmp_path,
        card,
        homodyne_hybrid=lambda cell, rule: cell.add(_rect(-1.0, -1.0, 1.0, 1.0, 70, 0)),
    )

    report = cells_module.report(card, gds, manifest)

    layers = _check(report, "layers")
    assert not layers["passes"]
    assert "oxide_open" in layers["detail"]
    assert "does not declare" in layers["detail"]


def test_a_port_count_no_variant_covers_is_reported(tmp_path):
    """A device whose port count matches no variant is a cell the library does not have."""
    card = cells_module.load_card()
    gds, manifest = _chip(tmp_path, card)
    block = next(item for item in manifest["blocks"] if item["kind"] == "homodyne_hybrid")
    block["ports"].pop("P3")

    report = cells_module.report(card, gds, manifest)

    cells = _check(report, "cells")
    assert not cells["passes"]
    assert "HOMODYNE_HYBRID (homodyne_hybrid) has 3 port(s)" in cells["detail"]
    assert "the card has 4" in cells["detail"]


def test_a_card_with_two_variants_at_one_port_count_is_refused(tmp_path):
    payload = yaml.safe_load(cells_module.CARD_PATH.read_text(encoding="utf-8"))
    duplicate = dict(payload["cells"][2])
    duplicate["name"] = "HOMODYNE_HYBRID_COPY"
    payload["cells"] = payload["cells"] + [duplicate]
    path = tmp_path / "pdk_cells.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(cells_module.CellLibraryError, match="one port count"):
        cells_module.load_card(path)


def test_a_port_off_the_metal_is_reported(tmp_path):
    card = cells_module.load_card()
    gds, manifest = _chip(tmp_path, card)
    block = next(item for item in manifest["blocks"] if item["kind"] == "homodyne_hybrid")
    block["ports"]["P0"]["center"] = [0.0, -100.0]

    report = cells_module.report(card, gds, manifest)

    ports = _check(report, "ports")
    assert not ports["passes"]
    assert "HOMODYNE_HYBRID.P0" in ports["detail"]
    assert "not on sin_core" in ports["detail"]


def test_a_card_layer_the_map_does_not_name_is_reported(tmp_path):
    payload = yaml.safe_load(cells_module.CARD_PATH.read_text(encoding="utf-8"))
    payload["cells"][0]["layers"] = payload["cells"][0]["layers"] + ["titanium"]
    path = tmp_path / "pdk_cells.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    card = cells_module.load_card(path)
    gds, manifest = _chip(tmp_path, cells_module.load_card())

    report = cells_module.report(card, gds, manifest)

    mapping = _check(report, "map")
    assert not mapping["passes"]
    assert "'titanium'" in mapping["detail"]


def test_a_scaled_placement_is_reported(tmp_path):
    card = cells_module.load_card()
    gds, manifest = _chip(tmp_path, card)
    library = gdstk.read_gds(str(gds))
    top = library.top_level()[0]
    top.references[0].magnification = 2.0
    library.write_gds(str(gds))

    report = cells_module.report(card, gds, manifest)

    instances = _check(report, "instances")
    assert not instances["passes"]
    assert "magnification 2.000000" in instances["detail"]


def test_the_summary_names_the_library_and_the_failed_checks(tmp_path):
    shipped = cells_module.load_card()
    gds, manifest = _chip(tmp_path, shipped)
    dropped = _cells(yaml.safe_load(cells_module.CARD_PATH.read_text(encoding="utf-8")))
    dropped = [entry for entry in dropped if entry["kind"] != "wdm_mux"]
    card = cells_module.load_card(_card(tmp_path, cells=dropped))

    line = cells_module.summarize(cells_module.report(card, gds, manifest))

    assert line.startswith("FAIL PDK cells (local):")
    assert "3 cell kind(s)" in line
    assert "5 variant(s)" in line
    assert "7 device(s)" in line
    assert "1 failed check(s)" in line


def test_the_shipped_card_covers_the_build_the_pipeline_writes(small_cfg, pipeline_result):
    """The card is a claim about this repo's cells, so a layout change has to break the suite.

    The tests above draw a chip to the card, which proves the checks work; this one reads the
    chip the pipeline built, which proves the card still describes it. A cell that grew, moved
    to another layer, gained a port or stopped being drawn fails here, and the report's detail
    names the device and the figure — rather than the mismatch waiting in `pdk_report.json`
    until someone opens it.
    """
    checked = cells_module.run(small_cfg)

    assert checked.report["passes"], [
        check for check in checked.report["checks"] if not check["passes"]
    ]
    card = cells_module.load_card()
    assert checked.report["counts"]["kinds"] == len({rule.kind for rule in card.cells})
    assert checked.report["counts"]["variants"] == len(card.cells)
    assert checked.report["counts"]["devices"] > 0
    assert checked.report_path.is_file()


def test_run_writes_the_report(tmp_path, cfg):
    card = cells_module.load_card()
    gds, manifest = _chip(tmp_path, card)
    manifest_path = tmp_path / "layout_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    built = cells_module.run(
        cfg.with_overrides(artifacts_dir=str(tmp_path)),
        card_path=None,
        gds_path=gds,
        manifest_path=manifest_path,
    )

    assert built.report_path.is_file()
    assert built.report["passes"], [c for c in built.report["checks"] if not c["passes"]]


def test_the_card_carries_a_62_port_variant_for_the_31_lane_core():
    """The Lightmatter target's 31 lanes ask for a 31-in, 31-out core cell."""
    card = cells_module.load_card()
    freeform = [rule for rule in card.cells if rule.kind == "freeform_core"]
    by_ports = {rule.ports: rule for rule in freeform}

    assert sorted(by_ports) == [4, 8, 62]
    variant = by_ports[62]
    assert variant.name == "FREEFORM_CORE_31LINE"
    assert variant.layers == by_ports[8].layers
    assert tuple(by_ports[8].size_um) == (24.0, 26.0)
    assert tuple(variant.size_um) == (24.0, 130.0)


def test_a_31_lane_core_without_the_62_port_variant_is_reported(tmp_path):
    """A 62-port core device fails the cells check when the card drops that variant."""
    shipped = cells_module.load_card()
    gds, manifest = _chip(tmp_path, shipped)
    kept = [
        entry
        for entry in _cells(yaml.safe_load(cells_module.CARD_PATH.read_text(encoding="utf-8")))
        if entry["name"] != "FREEFORM_CORE_31LINE"
    ]
    card = cells_module.load_card(_card(tmp_path, cells=kept))

    report = cells_module.report(card, gds, manifest)

    cells = _check(report, "cells")
    assert not cells["passes"]
    assert "FREEFORM_CORE_31LINE (freeform_core) has 62 port(s)" in cells["detail"]
    assert "the card has 4, 8" in cells["detail"]
