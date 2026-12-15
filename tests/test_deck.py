"""The electrical deck has to find defects, and has to find them by name.

A checker that only passes proves nothing, so every test here draws a small chip with one
known mistake and reads the report back: the finding must name the layer, the pad or the
net, not just raise the count. The clean case is the control.

The GDS is built in the test rather than taken from ``artifacts/``: a test that needs a
46 MB build cannot say which number broke, and the rule numbers it checks against are the
deck file's own.
"""

from __future__ import annotations

import gdstk
import pytest

from pta import deck as deck_module

HEATER = (10, 0)
RF = (12, 0)
OPEN = (70, 0)
PAD = 40.0


def _write_gds(path, cell: gdstk.Cell) -> None:
    """One cell, written as the top level of its own library."""
    library = gdstk.Library()
    library.add(cell)
    library.write_gds(str(path))


def _pad(cell: gdstk.Cell, layer: tuple[int, int], center: tuple[float, float]) -> None:
    x, y = center
    half = 0.5 * PAD
    cell.add(
        gdstk.rectangle(
            (x - half, y - half), (x + half, y + half), layer=layer[0], datatype=layer[1]
        )
    )


def _lead(
    cell: gdstk.Cell,
    layer: tuple[int, int],
    start: tuple[float, float],
    end: tuple[float, float],
    width: float = 6.0,
) -> None:
    """A vertical lead of ``width`` from ``start`` to ``end`` (both on the same x)."""
    x, y0 = start
    _, y1 = end
    half = 0.5 * width
    cell.add(
        gdstk.rectangle(
            (x - half, min(y0, y1)), (x + half, max(y0, y1)), layer=layer[0], datatype=layer[1]
        )
    )


def _terminal(
    name: str,
    center: tuple[float, float],
    attach: tuple[float, float],
    layer: str = "heater",
) -> dict:
    return {
        "name": name,
        "net": f"NET_{name}",
        "kind": "thermal" if layer == "heater" else "rf",
        "role": "mux_ring",
        "anchor": "DEVICE",
        "layer": layer,
        "center_um": [center[0], center[1]],
        "pad_size_um": [PAD, PAD],
        "attach_um": [attach[0], attach[1]],
        "lead_width_um": 6.0,
    }


def _manifest(terminals: list[dict]) -> dict:
    return {
        "terminals": terminals,
        "nets": [
            {
                "name": terminal["net"],
                "kind": terminal["kind"],
                "pads": [terminal["name"]],
                "device": terminal["anchor"],
                "role": terminal["role"],
            }
            for terminal in terminals
        ],
    }


def _chip(
    tmp_path,
    pads: list[tuple[str, tuple[float, float], tuple[float, float] | None]],
    openings: list[tuple[tuple[float, float], float]] | None = None,
    isolated: list[tuple[float, float, float, float]] | None = None,
) -> tuple:
    """A one-cell GDS plus the manifest that declares its pads.

    ``pads`` is ``(name, pad centre, attach point)``; a ``None`` attach draws no lead, which
    is the "pad not wired to its device" case. ``openings`` defaults to a pad-sized opening
    at every pad, and ``isolated`` adds metal boxes that no pad claims.
    """
    cell = gdstk.Cell("DECK_TEST")
    terminals = []
    for name, center, attach in pads:
        _pad(cell, HEATER, center)
        # A ``None`` attach draws no lead but still claims one: the manifest says the pad
        # reaches the device, and the metal does not, which is the finding under test.
        claim = attach or (center[0], center[1] + 100.0)
        if attach is not None:
            _lead(cell, HEATER, (center[0], center[1] + 0.5 * PAD), attach)
        terminals.append(_terminal(name, center, claim))
    if openings is None:
        openings = [(center, PAD) for _, center, _ in pads]
    for center, size in openings:
        half = 0.5 * size
        x, y = center
        cell.add(
            gdstk.rectangle(
                (x - half, y - half),
                (x + half, y + half),
                layer=OPEN[0],
                datatype=OPEN[1],
            )
        )
    for x0, y0, x1, y1 in isolated or ():
        cell.add(gdstk.rectangle((x0, y0), (x1, y1), layer=HEATER[0], datatype=HEATER[1]))
    path = tmp_path / "chip.gds"
    _write_gds(path, cell)
    return path, _manifest(terminals)


def _two_clean_pads(tmp_path) -> tuple:
    return _chip(
        tmp_path,
        [
            ("HEAT_A", (0.0, 0.0), (0.0, 60.0)),
            ("HEAT_B", (200.0, 0.0), (200.0, 60.0)),
        ],
    )


def test_a_clean_chip_passes_both_checks(tmp_path):
    path, manifest = _two_clean_pads(tmp_path)
    deck = deck_module.load_deck()

    drc = deck_module.drc_report(path, deck)
    lvs = deck_module.lvs_report(path, deck, manifest)

    assert drc["passes"], drc["defects"]
    assert lvs["passes"], lvs["defects"]
    assert lvs["pads_labelled"] == 2
    assert lvs["nets_expected"] == 2
    assert lvs["layers"]["heater"]["components"] == 2


def test_a_narrow_lead_fails_the_width_rule(tmp_path):
    cell = gdstk.Cell("NARROW")
    _pad(cell, HEATER, (0.0, 0.0))
    _lead(cell, HEATER, (0.0, 20.0), (0.0, 60.0), width=0.5)
    narrow = tmp_path / "narrow.gds"
    _write_gds(narrow, cell)

    report = deck_module.drc_report(narrow, deck_module.load_deck())
    width = [defect for defect in report["defects"] if defect["kind"] == "width"]

    assert not report["passes"]
    assert width, report["defects"]
    assert width[0]["layer"] == "heater"
    assert width[0]["area_um2"] > 0.0
    assert "narrower than 1.000 um" in deck_module.describe(width[0])


def test_two_pads_closer_than_the_space_rule_are_reported(tmp_path):
    path, _ = _chip(
        tmp_path,
        [
            ("HEAT_A", (0.0, 0.0), (0.0, 60.0)),
            ("HEAT_B", (40.5, 0.0), (40.5, 60.0)),
        ],
    )
    report = deck_module.drc_report(path, deck_module.load_deck())
    space = [defect for defect in report["defects"] if defect["kind"] == "space"]

    assert not report["passes"]
    assert space, report["defects"]
    assert space[0]["measured_um"] == pytest.approx(0.5, abs=1e-3)


def test_two_pads_on_one_piece_of_metal_are_a_short(tmp_path):
    # The pads overlap by 39 um: one component, two nets. The space rule cannot see it,
    # because a merged layer has no gap left to measure.
    path, manifest = _chip(
        tmp_path,
        [
            ("HEAT_A", (0.0, 0.0), (0.0, 60.0)),
            ("HEAT_B", (1.0, 0.0), (1.0, 60.0)),
        ],
    )
    lvs = deck_module.lvs_report(path, deck_module.load_deck(), manifest)
    shorts = [defect for defect in lvs["defects"] if defect["kind"] == "short"]

    assert not lvs["passes"]
    assert len(shorts) == 1, lvs["defects"]
    assert sorted(shorts[0]["nets"]) == ["NET_HEAT_A", "NET_HEAT_B"]
    assert "NET_HEAT_A" in deck_module.describe(shorts[0])


def test_metal_with_no_pad_is_flagged(tmp_path):
    path, manifest = _chip(
        tmp_path,
        [("HEAT_A", (0.0, 0.0), (0.0, 60.0))],
        isolated=[(500.0, 500.0, 560.0, 506.0)],
    )
    lvs = deck_module.lvs_report(path, deck_module.load_deck(), manifest)
    floating = [defect for defect in lvs["defects"] if defect["kind"] == "floating_metal"]

    assert not lvs["passes"]
    assert len(floating) == 1, lvs["defects"]
    assert floating[0]["area_um2"] == pytest.approx(60.0 * 6.0, abs=1e-6)


def test_a_pad_with_no_lead_to_its_device_is_reported(tmp_path):
    path, manifest = _chip(tmp_path, [("HEAT_A", (0.0, 0.0), None)])
    lvs = deck_module.lvs_report(path, deck_module.load_deck(), manifest)

    kinds = [defect["kind"] for defect in lvs["defects"]]
    assert "pad_not_connected" in kinds, lvs["defects"]
    assert "DEVICE" in deck_module.describe(
        next(defect for defect in lvs["defects"] if defect["kind"] == "pad_not_connected")
    )


def test_a_pad_with_no_opening_cannot_be_bonded(tmp_path):
    path, manifest = _chip(
        tmp_path, [("HEAT_A", (0.0, 0.0), (0.0, 60.0))], openings=[]
    )
    lvs = deck_module.lvs_report(path, deck_module.load_deck(), manifest)

    assert [defect["kind"] for defect in lvs["defects"]] == ["opening_missing"]


def test_an_opening_of_the_wrong_size_is_reported(tmp_path):
    path, manifest = _chip(
        tmp_path,
        [("HEAT_A", (0.0, 0.0), (0.0, 60.0))],
        openings=[((0.0, 0.0), 36.0)],
    )
    lvs = deck_module.lvs_report(path, deck_module.load_deck(), manifest)
    mismatch = [defect for defect in lvs["defects"] if defect["kind"] == "opening_mismatch"]

    assert mismatch, lvs["defects"]
    assert mismatch[0]["measured_um"] == pytest.approx(36.0)
    assert mismatch[0]["expected_um"] == PAD


def test_a_lead_longer_than_its_pad_does_not_hide_the_pad_size(tmp_path):
    """The pad is the square around the centre, even when a long lead passes through it."""
    cell = gdstk.Cell("DECK_TEST")
    _pad(cell, HEATER, (0.0, 0.0))
    # 2 x 900 um: a larger area than the 40 x 40 um pad, and it crosses the centre.
    cell.add(
        gdstk.rectangle((-1.0, 0.0), (1.0, 900.0), layer=HEATER[0], datatype=HEATER[1])
    )
    _pad(cell, OPEN, (0.0, 0.0))
    path = tmp_path / "chip.gds"
    _write_gds(path, cell)
    manifest = _manifest([_terminal("HEAT_A", (0.0, 0.0), (0.0, 899.0))])

    lvs = deck_module.lvs_report(path, deck_module.load_deck(), manifest)

    assert lvs["passes"], lvs["defects"]


def test_a_missing_deck_is_an_error_naming_the_file(tmp_path):
    with pytest.raises(deck_module.DeckError, match="deck not found"):
        deck_module.load_deck(tmp_path / "absent.yaml")


def test_a_deck_with_a_bad_rule_is_an_error_naming_the_entry(tmp_path):
    card = tmp_path / "deck.yaml"
    card.write_text(
        deck_module.DECK_PATH.read_text(encoding="utf-8").replace(
            "min_width_um: 1.0", "min_width_um: -1.0"
        ),
        encoding="utf-8",
    )
    with pytest.raises(deck_module.DeckError, match=r"drc\.layers\.heater\.min_width_um"):
        deck_module.load_deck(card)


def test_the_deck_names_the_layers_the_config_draws():
    from pta.config import AcceleratorConfig

    cfg = AcceleratorConfig()
    deck = deck_module.load_deck()

    for name in (*deck.lvs_layers, deck.pad.opening_layer):
        assert deck.layers[name].gds == cfg.layer(name)
