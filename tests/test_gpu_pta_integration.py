"""Hold the GPU–PTA integration writeup to the model that produced it.

``docs/gpu-pta-integration.md`` is the canonical copy of the writeup, and the Freebuff
artifact of the same title is regenerated from it block for block: nothing can reparse an
artifact, so the file is both the copy a test can read and the copy to edit. That export
is one-way in structure as well as in figures: the editor's own anchor lines are dropped
on the way out and must not come back in, which is its own guard below. Its §2 and §3
tables are one ``metrics.pareto_sweep`` run away from the numbers, §3's CPO paragraph is
``cpo.build()``'s budget, receiver and recovery blocks, its §4 table is
``cpo.build()["thermal"]``, and the prose around them quotes the
same figures again, so each table row and each quoted prose figure is rebuilt here from the
model and compared with the document's own cell.

§6's power-range paragraphs are the written basis for the throughput card's margin, so they
are rebuilt the same way from ``throughput.report``: the swept range, the corner count, the
lane count each end needs and the figures the field entry prints.

The 10 mm row of §3's electrode table is the point of that table that nothing asserted
before: the 5 mm row is the golden build and the 20 mm row is pinned by the artifact tests in
``test_metrics.py``, so the middle length could drift without any test noticing.

Only formatting is trusted: each assertion compares the document's cell text with a string
formatted from the model, so a doc that rounds a figure differently is a failure rather than
a near-enough match. Nothing here changes a number; a figure the model no longer gives fails,
and the fix is in one of the two, decided by which is wrong.
"""

from __future__ import annotations

import inspect
import math
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pytest

from conftest import (
    COMPACT_MODEL, DOCS, ROOT, backticked, doc_section, layout_manifest,
    module_source,
)
from pta import bundle, cli, cpo, drc, em_import, layout, metrics, throughput, variation, verify, weights
from pta.config import ARTIFACTS

DOC = DOCS / "gpu-pta-integration.md"
#: The Freebuff artifact this file is the canonical copy of; regenerating it needs the id.
_ARTIFACT_ID = "01a24d34-58dc-786e-acbd-1fe27943bbc5"

#: A line the artifact editor writes for itself: an HTML-comment anchor, or a bare
#: ``pending:``/``tab:`` marker. None of it is visible to a reader and none of it is prose.
_BOOKKEEPING = re.compile(r"^\s*(?:\[//\]:\s*#|(?:pending|tab):)", re.IGNORECASE)

#: A numbered heading, in this writeup (``## 3.``) or in the compact model (``## 2.1``,
#: ``### 2.1.1``), so a cited number and a heading are compared as the same string.
_HEADING_NUMBER = re.compile(r"^#{2,6} (\d+(?:\.\d+)*)\.? ", re.M)

_SECTION_1 = "## 1. Which chip is the chiplet"
_SECTION_2 = "## 2. What the two interfaces currently cost"
_SECTION_3 = "## 3. Three ways to hook them up"
_SECTION_4 = "## 4. Can the PTA sit on top of a hot GPU"
_SECTION_5 = "## 5. What to change in the repo next"
_SECTION_6 = "## 6. How the PTA compares with published accelerators"

#: §3's length axis, in the order the table lists it: the golden build, the untested middle,
#: and the CMOS-swingable end.
_LENGTHS_MM = (5.0, 10.0, 20.0)

#: §4's tail case: a hot GPU, a scenario rather than a model field, so the rise is measured
#: from the same nominal the table uses instead of a second reference temperature.
_GPU_TAIL_C = 90.0

_ROW = re.compile(r"^\|(?P<cells>.*)\|\s*$")


def _cells(line: str) -> list[str] | None:
    """The cells of one markdown table line, or ``None`` for a line that is not one."""
    match = _ROW.match(line.strip())
    if match is None:
        return None
    return [cell.strip() for cell in match.group("cells").split("|")]


def _table(section: str, first_header: str) -> list[list[str]]:
    """The data rows of the section's table whose first header cell is ``first_header``.

    Rows run from after the header and its dash line to the first line that is not a table
    row, so a table followed by prose stops where the prose starts.
    """
    lines = section.splitlines()
    header = next(
        (index for index, line in enumerate(lines) if (_cells(line) or [None])[0] == first_header),
        None,
    )
    assert header is not None, f"§ has no table headed {first_header!r}"

    rows: list[list[str]] = []
    for line in lines[header + 2 :]:
        cells = _cells(line)
        if cells is None:
            break
        rows.append(cells)
    assert rows, f"the table headed {first_header!r} has no rows"
    return rows


def _sweep(cfg):
    """The sweep §3's table was read from: the golden core, at the three electrode lengths."""
    points = metrics.pareto_sweep(
        cfg, sizes=(4,), channels=(3,), laser_mw=(4.0,), lengths_mm=_LENGTHS_MM
    )
    assert [point["mod_length_mm"] for point in points] == list(_LENGTHS_MM)
    return points


def test_the_export_declares_itself_the_canonical_copy():
    """The file is the source of truth, and it says so above §1, naming the artifact.

    The artifact is regenerated from this file, and no test can read an artifact, so the
    one machine-checkable part of that arrangement is the declaration itself: without it a
    reader, or the next edit, has no way to tell which copy wins.
    """
    text = DOC.read_text(encoding="utf-8")
    head = text[: text.index("## 1.")]

    assert "canonical" in head.lower()
    assert _ARTIFACT_ID in head
    assert "regenerated from it" in head


def test_the_export_carries_no_editor_bookkeeping():
    """The canonical file holds prose and tables, never the artifact editor's anchor lines.

    Regenerating the artifact drops its suggestion and tab anchors, so they can only come
    back one way: someone pastes the artifact's body into this file to resync the two. That
    import would add an invisible ``[//]: # "fb-suggestion: …"`` or ``tab:`` line per block,
    changing no figure and breaking no other test while the two copies stop having the same
    structure, which is the one thing this arrangement exists to prevent.
    """
    lines = DOC.read_text(encoding="utf-8").splitlines()
    stray = [
        f"  line {number}: {line!r}"
        for number, line in enumerate(lines, start=1)
        if _BOOKKEEPING.match(line)
    ]

    assert not stray, "editor bookkeeping in the canonical export:\n" + "\n".join(stray)


def test_the_chiplet_paragraph_is_the_floorplan_and_the_port_table(cfg):
    """§1's tile and its five counts: what makes the PTA a chiplet rather than a block.

    This is the paragraph that names the thing the rest of the writeup prices, and every
    figure in it comes from a payload a test already builds: the drawn envelope from
    `layout.die_envelope_um`, the optical port count from `cpo.build()`'s lane map, and the
    pads and terminals from the config and that same map. Nothing here checks a new model,
    so a renamed port group or a moved mux ring fails here rather than in the prose.
    """
    section = doc_section(_SECTION_1, DOC, one_line=True)
    counts = cpo.build(cfg)["counts"]
    m = metrics.evaluate(cfg, variation=False)
    envelope = layout.die_envelope_um(cfg)

    assert (
        f"{envelope['width_um'] / 1000:.1f} × {envelope['height_um'] / 1000:.1f} mm"
        " photonic tile" in section
    )
    assert f"{counts['optical_ports']} optical ports" in section
    # One heater terminal per trimmer, one pad pair per driven lane and line, two PDs per
    # balanced pair: the counts follow the floorplan and the port map, not a written list.
    assert (
        f"{m['heater_count']} heater + {cfg.N * cfg.K} differential drive pairs "
        f"({2 * cfg.N * cfg.K} pads) + {2 * counts['rx_pairs']} detector terminals" in section
    )
    # The same twelve pairs again, where §1 says the operand actually arrives.
    assert f"on the {cfg.N * cfg.K} differential pairs of §2.1.1" in section


def test_the_interface_table_is_the_model_it_was_read_from(cfg):
    """§2's three paths: the electrical cost, the optical dB and where detection sits."""
    rows = _table(doc_section(_SECTION_2, DOC), "Path")
    payload = cpo.build(cfg)
    m = metrics.evaluate(cfg, variation=False)
    rf, dac, total = (
        m["power_w"]["rf_drive"],
        m["power_w"]["dac_adc"],
        m["power_w"]["total"],
    )

    assert [row[0] for row in rows] == [
        "Electrical drive (§2.1.1)",
        "Optical, per path (§2.2)",
        "Detection (§2.1.2)",
    ]
    electrical, optical, detection = rows

    # The operand's path: one differential pair per (lane, line) at the golden baud rate.
    assert electrical[1] == f"{cfg.N * cfg.K} differential pairs, {cfg.baud_ghz:g} GBd each"
    assert electrical[2] == (
        f"{rf:.3f} W RF + {dac:.3f} W DAC/ADC = **{rf + dac:.3f} W** of the {total:.2f} W total"
    )

    # Only light crosses the optical path, and each signal and LO port is one path.
    assert optical[1] == (
        "CW signal comb + CW LO comb, "
        f"{payload['counts']['tx_lanes'] + payload['counts']['lo_lanes']} paths in"
    )
    assert optical[2] == (
        f"**{payload['budget']['one_way_loss_db']:.1f} dB** one-way (assumed package)"
    )

    # Detection is on-die, so the 8 PD ports are electrical afterwards.
    assert detection[1] == (
        f"{2 * payload['counts']['rx_pairs']} optical ports → "
        f"{payload['counts']['rx_pairs']} balanced pairs"
    )
    assert detection[2] == "on-die, no package path"


def test_the_interface_prose_figures_are_the_same_two_payloads(cfg):
    """The share of wall-plug, the energy per driven bit and the swing §2 argues from."""
    prose = doc_section(_SECTION_2, DOC, one_line=True)
    m = metrics.evaluate(cfg, variation=False)
    interface = m["power_w"]["rf_drive"] + m["power_w"]["dac_adc"]
    driven_bits_gb_s = cfg.N * cfg.K * cfg.baud_ghz

    assert f"{100.0 * interface / m['power_w']['total']:.0f} % of the wall-plug" in prose
    assert (
        f"{interface / (driven_bits_gb_s * 1e9) * 1e12:.2f} pJ per driven bit" in prose
    )
    # V_pi is the config's, and the host swings twice it in a differential pair.
    assert (
        f"V_π = {cfg.v_pi:.0f} V, so the host must swing {2.0 * cfg.v_pi:.0f} V peak-to-peak"
        in prose
    )


def test_the_electrode_table_is_the_sweep_row_for_row(cfg):
    """§3's table, including the 10 mm row that no other test asserts.

    Each row is rebuilt from its sweep point, so the middle length cannot keep a stale V_pi,
    RF power or total while the two ends stay right.
    """
    rows = _table(doc_section(_SECTION_3, DOC), "`mod_length_mm`")

    assert [row[0] for row in rows] == ["5 (today)", "10", "20"]

    for row, point in zip(rows, _sweep(cfg)):
        length = point["mod_length_mm"]
        # The table marks the two hypothetical lengths with a tilde and leaves the build bare.
        tilde = "" if length == _LENGTHS_MM[0] else "~"

        assert row[0] == ("5 (today)" if tilde == "" else f"{length:g}")
        assert row[1] == f"{point['v_pi_v']:.2f} V"
        # A push-pull pair swings twice V_pi differentially, which is the driver's problem.
        assert row[2] == f"{2.0 * point['v_pi_v']:.1f} V"
        assert row[3] == f"{point['rf_drive_w']:.3f} W"
        assert row[4] == (
            f"{tilde}{point['power_w']:.2f} W → {tilde}{point['tops_per_w']:.2f}"
        )


def test_the_area_trade_prose_is_the_sweep_and_the_wafer_placement(cfg):
    """§3's price of the longer electrode: area, dies, efficiency and the grid it replaced."""
    prose = doc_section(_SECTION_3, DOC, one_line=True)
    short, _, long_ = _sweep(cfg)

    assert f"{long_['die_width_mm'] / short['die_width_mm']:.2f}× wider" in prose
    assert (
        f"({long_['die_area_mm2']:.1f} mm² against {short['die_area_mm2']:.1f} mm²)" in prose
    )
    assert f"{short['die_width_mm']:.1f} mm die" in prose
    assert (
        f"**{long_['dies_per_200mm_wafer']} dies on a 200 mm wafer against "
        f"{short['dies_per_200mm_wafer']}**" in prose
    )
    assert (
        f"{100.0 * long_['dies_per_200mm_wafer'] / short['dies_per_200mm_wafer']:.0f} %"
        in prose
    )
    assert (
        f"from {short['tops_per_w_per_mm2']:.4f} to {long_['tops_per_w_per_mm2']:.4f} "
        "TOPS/W/mm²" in prose
    )

    # The saving the longer electrode buys, as a share of the build's wall-plug.
    assert f"~{100.0 * (1.0 - long_['power_w'] / short['power_w']):.0f} %" in prose

    # Option A repeats §2's interface total as the price of keeping the data path electrical.
    m = metrics.evaluate(cfg, variation=False)
    interface = m["power_w"]["rf_drive"] + m["power_w"]["dac_adc"]
    assert f"the {interface:.3f} W above" in prose

    # §5 restates the same saving as the reason to sweep the length, so it is one pin.
    closing = doc_section(_SECTION_5, DOC, one_line=True)
    assert (
        f"buys back {100.0 * (1.0 - long_['power_w'] / short['power_w']):.0f} % of wall-plug"
        in closing
    )

    # The grid the placement replaced, recomputed: it does not fit on the wafer at all.
    radius = layout.WAFER_DIAMETER_MM / 2.0 - layout.WAFER_EDGE_EXCLUSION_MM
    grid = int(2.0 * radius // short["die_width_mm"]) * int(
        2.0 * radius // short["die_height_mm"]
    )
    assert f"that grid claimed {grid} dies" in prose
    assert grid == 1376
    assert grid > short["dies_per_200mm_wafer"]
    assert grid > math.pi * radius**2 / short["die_area_mm2"]


def test_the_cpo_option_prose_is_the_link_plan(cfg):
    """§3 C: the one-way loss, the SNR it costs, and the laser that buys the SNR back.

    These are the only quantified figures behind option C, and they live in `cpo.build()`'s
    budget, receiver and recovery blocks, which no other guard reads: a change to the loss or
    the launch power would move the model and leave this sentence quoting the old link, with
    every table guard still green because none of them looks at the package.
    """
    prose = doc_section(_SECTION_3, DOC, one_line=True)
    plan = cpo.build(cfg)

    assert f"{plan['budget']['one_way_loss_db']:.1f} dB assumed" in prose
    assert f"{plan['receiver']['snr_cost_db']:.2f} dB of SNR" in prose
    assert f"at {plan['budget']['launch_mw_per_line']:g} mW/line" in prose
    assert f"{plan['recovery']['laser_mw_per_line']:.2f} mW/line" in prose

    # The power the recovery costs is the one figure no field states: it is the difference
    # between the boosted total and the on-chip one, and the sentence truncates it to one
    # decimal (1.36 W reads as +1.3 W) rather than rounding it to +1.4 W. Pinned as that
    # bracket so a delta that leaves it fails instead of quietly re-reading as "about 1.3".
    boost_w = (
        plan["recovery"]["power_w_total"] - plan["recovery"]["power_w_on_chip"]
    )
    assert "+1.3 W" in prose
    assert 1.3 <= boost_w < 1.4


def test_the_heat_table_is_the_thermal_budget_row_for_row(cfg):
    """§4's ten rows, each rebuilt from `cpo.build()['thermal']` and the FSR arithmetic."""
    rows = _table(doc_section(_SECTION_4, DOC), "Quantity")
    thermal = cpo.build(cfg)["thermal"]

    assert [row[0] for row in rows] == [
        "Mux channel FWHM",
        "Resonance shift",
        "Trim power to track temperature",
        "Trim reach at the 2.5 mW budget",
        "Trim reach if the heater needs 10× the modelled power",
        "Rise at the 65 °C operating point",
        "Trim per mux ring at that point",
        "Headroom at the operating point",
        "Comb channel spacing",
        "Ring FSR",
    ]

    fwhm, shift = thermal["fwhm_pm"], thermal["shift_pm_per_k"]
    assert rows[0][1] == f"{fwhm:.1f} pm"
    assert rows[1][1] == (
        f"{shift:.1f} pm/K = **{thermal['linewidths_per_k']:.3f} linewidth/K**"
    )
    # mW/nm times pm/K is the power to follow one kelvin, which the table quotes in µW.
    assert rows[2][1] == f"**{thermal['mw_per_nm'] * shift / 1e3 * 1e3:.2f} µW/K** per ring"
    assert rows[3][1] == f"{thermal['reach_nm']:.2f} nm ≈ **{thermal['reach_k']:.0f} K**"
    assert rows[4][1] == f"**{thermal['reach_k_derated']:.1f} K**"
    assert rows[5][1] == (
        f"**{thermal['rise_over_nominal_k']:.1f} K** over the "
        f"{thermal['nominal_temperature_c']:.2f} °C nominal"
    )
    assert rows[6][1] == f"**{thermal['trim_mw_at_operating']:.3f} mW**"
    assert rows[7][1] == (
        f"**{thermal['headroom_derated']:.2f}×** derated, "
        f"{thermal['headroom']:.1f}× at the assumed heater"
    )

    spacing_nm = (max(cfg.wavelengths_um) - min(cfg.wavelengths_um)) / (cfg.K - 1) * 1e3
    assert rows[8][1] == f"{spacing_nm:.0f} nm"
    assert rows[9][1] == f"**{thermal['ring_fsr_nm']:.1f} nm**"

    # The FSR row is the one figure the artifact could only cite from `variation`.
    assert thermal["ring_fsr_nm"] == pytest.approx(variation.fsr_nm(cfg))


def test_the_heat_table_sources_name_keys_the_payload_has(cfg):
    """Every `thermal.<field>` in the Source column is a real field with a value.

    The table's third column is how a reader gets from a figure to the JSON that produced it,
    so a renamed or dropped field must fail here rather than leave a dangling pointer.
    """
    section = doc_section(_SECTION_4, DOC)
    thermal = cpo.build(cfg)["thermal"]

    cited = set(re.findall(r"`thermal\.([a-z_]+)`", section))
    assert cited
    assert cited <= set(thermal)
    for name in cited:
        assert thermal[name] is not None, (
            f"§4 cites thermal.{name}, which the model leaves null at this operating point"
        )

    rows = _table(section, "Quantity")
    # The FWHM row names the ring Q it divides by, and the shift row names the group index.
    assert f"Q = {cfg.ring_q:,.0f}".replace(",", " ") in rows[0][2]
    assert f"n_g {variation.N_GROUP}" in rows[1][2]
    # The FSR row names the radius the floorplan draws and the wavelength it is taken at.
    assert f"R = {cfg.ring_radius_um:g} µm" in rows[9][2]
    assert f"at {cfg.wavelengths_um[len(cfg.wavelengths_um) // 2]:.2f} µm" in rows[9][2]


def test_the_heat_prose_figures_are_the_ones_the_model_gives(cfg):
    """The rise's shift, the walk across the comb, the fraction of FSR and the thermal line."""
    prose = doc_section(_SECTION_4, DOC, one_line=True)
    thermal = cpo.build(cfg)["thermal"]
    m = metrics.evaluate(cfg, variation=False)

    # The shift at the operating point, and the walk of a 65 K excursion across the comb.
    assert f"{thermal['shift_at_operating_nm']:.3f} nm" in prose
    assert f"{65.0 * thermal['shift_pm_per_k'] / 1e3:.2f} nm" in prose

    # The 90 °C tail case, measured from the model's nominal: the same datum as the table's
    # 38.1 K, so the section no longer quotes a colder reference the model does not use.
    tail_rise_k = _GPU_TAIL_C - thermal["nominal_temperature_c"]
    assert (
        f"A GPU at {_GPU_TAIL_C:.0f} °C against the model's "
        f"{thermal['nominal_temperature_c']:.2f} °C nominal is a {tail_rise_k:.0f} K rise"
        in prose
    )

    # The verdict names the same case again, so it reads the same payload: this section
    # used to quote 65 K here and 63 K three sentences above.
    assert f"treat {tail_rise_k:.0f} K as the design point to prove" in prose

    # The reach against one FSR, which is what keeps the trim single-valued.
    assert f"{thermal['ring_fsr_nm']:.1f} nm FSR" in prose
    assert f"= {thermal['reach_fraction_of_fsr']:.2f})" in prose

    # The ring's own figures, which the table carries and this paragraph repeats. The Q is
    # matched with the words around it: the table's Source column also says "Q = 20 000",
    # so the bare figure would pass on the row that this sentence is echoing.
    assert f"SiN ring at Q = {cfg.ring_q:,.0f}".replace(",", " ") in prose
    assert f"{thermal['fwhm_pm']:.1f} pm channel" in prose
    # The trim budget's price, which the section argues from before derating it.
    assert f"per **{variation.HEATER_MW_PER_PI:g} mW**" in prose
    # The only observables a hot calibration has: one per balanced pair.
    assert f"the {cpo.build(cfg)['counts']['rx_pairs']} PD pairs" in prose

    # The bank the gradient runs across: every mux cell sits on a lane centre, so its span
    # is the lane-centre span and not the die's height, which is the nearby but different
    # 2.2 mm the opening paragraph quotes.
    assert f"{(cfg.N - 1) * cfg.lane_pitch / 1000:.1f} mm mux bank" in prose

    # The heater arithmetic the section rescales: one trimmer per ring, arm and lead-in.
    assert f"{m['heater_count']} trimmers × {variation.HEATER_MW_PER_PI:g} mW" in prose
    assert f"{m['power_w']['thermal_tuning'] * 1e3:.0f} mW thermal line" in prose
    assert f"{cfg.heater_mw_per_pi_design:g} mW/π" in prose
    assert f"{thermal['heater_efficiency_divisor']:.0f}× the nominal" in prose

    # The verdict's bracket, and the ring whose circumference the heater sits on.
    assert f"{thermal['reach_k_derated']:.1f}–{thermal['reach_k']:.0f} K" in prose
    assert f"{2.0 * math.pi * cfg.ring_radius_um:.0f} µm ring" in prose


def test_every_section_reference_resolves_to_a_heading():
    """Every §x.y the writeup cites is a heading in the compact model or in the writeup.

    A section number is a cross-document link with nothing behind it: renumbering
    `docs/compact-model.md` leaves "§2.2" pointing at whatever now sits at 2.2, and no
    other guard notices, because the figures in the sentence can still be right. The
    writeup's own headings cover §1–§5, so the multi-part references (§2.1.1, §2.1.2,
    §2.2) can only resolve in the compact model, which is the link this holds.
    """
    writeup = DOC.read_text(encoding="utf-8")
    model = COMPACT_MODEL.read_text(encoding="utf-8")

    own = set(_HEADING_NUMBER.findall(writeup))
    sections = set(_HEADING_NUMBER.findall(model))
    cited = set(re.findall(r"§(\d+(?:\.\d+)*)", writeup))

    # The guard is only worth anything while the writeup still cites the model by number.
    assert {"2.1.1", "2.1.2", "2.2", "6", "7"} <= cited

    dangling = sorted(number for number in cited if number not in sections | own)
    assert not dangling, "§ references with no heading: " + ", ".join(
        f"§{number}" for number in dangling
    )


README = ROOT / "README.md"
#: The README table that says what is verified, and the §11 row that makes the same kind
#: of claim about the layout's connectivity. Both credited the circuit solve with crossing
#: freedom until the sentiment was corrected; the guard below holds the correction.
_VERIFIED = "## What is verified vs modelled"
_SUBMISSION = "## 11. Foundry submission: what a shuttle needs, what this build has"


def _crossing_claims() -> list[str]:
    """Every line of those two tables that makes a crossing claim, drc.py or not.

    Both guards start from the same sentence, so the scan lives here: the README table is
    sliced at its heading and §11 at its own, and only lines naming a crossing are kept.
    Whether the claim attributes the verdict is the caller's question, not this one's.
    """
    return [
        line
        for table in (doc_section(_VERIFIED, README), doc_section(_SUBMISSION))
        for line in table.splitlines()
        if "crossing" in line.lower()
    ]


def test_crossing_freedom_is_attributed_to_the_drc():
    """A crossing claim in the README's verified table or §11 must name `src/pta/drc.py`.

    The verdict is the DRC's: the shorts check reports two distinct cell references sharing
    material, and the cross-reference spacing check a route in one cell passing within the
    joint width of a route in another, both measured on the written GDS through gdstk.
    PhotonForge supplies the port map the manifest records, so a sentence crediting the
    circuit solve with "no crossings" names the wrong tool — and the sentence reads as
    evidence, because the solve did run. Only these two tables are read: the word also
    occurs in senses with no attribution to make ("power crossing the plane", "20 routes,
    none crossing").
    """
    claims = _crossing_claims()

    assert claims, "no crossing claim left in either table: this guard now checks nothing"

    unattributed = [line for line in claims if "drc.py" not in line]
    assert not unattributed, (
        "crossing claims that do not name the DRC, which is where the verdict comes from "
        "(src/pta/drc.py): " + "; ".join(line.strip()[:90] for line in unattributed)
    )


#: The checks the crossing sentence credits, the module that must define them, and the
#: word its docstring has to keep so the name still means the thing being credited.
_DRC_CHECKS = {
    "shorts": ("check_shorts", "overlap"),
    "cross-reference spacing": ("check_spacing", "references"),
}


def test_the_checks_the_crossing_claim_credits_exist_in_the_drc():
    """The crossing sentence names two checks, so both must still exist and still run.

    The attribution guard only requires that a crossing claim names `src/pta/drc.py`; that
    passes just as happily on a sentence crediting a check the module no longer has, which
    is how an attribution goes stale without either document being edited. Here the claim is
    reread for the two checks it names — the shorts check and the cross-reference spacing
    check — and each is resolved in `drc.py`: a `def` of that name, a docstring still saying
    what the claim says it does, and a call site, so the function is wired into the report
    rather than left behind as dead code.

    Each line is held on its own, not the two together: a table reworded to stop naming a
    check while the other still names it is a table that now credits an unnamed verdict, and
    a reader of that table alone has nothing to follow.
    """
    claims = [line for line in _crossing_claims() if "drc.py" in line]

    assert claims, (
        "no crossing claim names the DRC any more: the attribution guard should have failed "
        "first, and this one has nothing left to resolve"
    )

    source = (ROOT / "src" / "pta" / "drc.py").read_text(encoding="utf-8")

    for line in claims:
        unnamed = [check for check in _DRC_CHECKS if check not in line]
        assert not unnamed, (
            f"the crossing claim credits {sorted(unnamed)}, which it no longer names: "
            + line.strip()[:90]
        )

    for check, (function, sense) in _DRC_CHECKS.items():
        assert re.search(rf"^def {function}\(", source, re.M), (
            f"the crossing claim credits the {check} check as `{function}`, which "
            "src/pta/drc.py does not define"
        )
        docstring = re.search(rf'^def {function}\(.*?"""(.*?)"""', source, re.S | re.M)
        assert docstring and re.search(sense, docstring.group(1)), (
            f"`{function}` still exists but no longer describes {sense!r}, so the {check} "
            "the crossing claim credits is not what this function does"
        )
        assert len(re.findall(rf"\b{function}\(", source)) > 1, (
            f"`{function}` is defined and never called: the {check} check is dead code, so "
            "the crossing verdict no longer comes from it"
        )


def _preamble() -> str:
    """The unheaded paragraph at the top of the doc, where its provenance is stated."""
    text = DOC.read_text(encoding="utf-8")
    start = text.index("Three questions")
    return text[start : text.index("## 1.", start)]


def test_the_provenance_sentence_names_no_revision():
    """§1 says what computes the figures, not which commit they were read at.

    The paragraph used to pin `b6ef1a2` and a later model change made it untrue without
    touching the doc: the §4 FSR row cites `variation.fsr_nm`, which did not exist at the
    revision the paragraph named. A revision only ages, so the sentence now names the
    config, the modules that read it and this file, and this guard keeps a hash from
    creeping back in as a provenance claim.
    """
    preamble = _preamble()

    assert "configs/pta.yaml" in preamble
    assert "tests/test_gpu_pta_integration.py" in preamble
    assert re.search(r"(?<![0-9a-z])[0-9a-f]{7}(?![0-9a-z])", preamble) is None, (
        "§1 states a revision again: a commit only ages, so the figures would go stale "
        "without the doc changing"
    )


def test_the_provenance_sentence_names_modules_that_exist():
    """Every `*.py` the paragraph names is a module in `src/pta`, not a remembered path.

    The sentence is the map from a figure to the code that produces it, so a renamed or
    deleted module has to fail here rather than leave a reader following a dead name.
    """
    named = re.findall(r"`([a-z_]+\.py)`", _preamble())

    assert named
    for name in named:
        assert (ROOT / "src" / "pta" / name).is_file(), f"§1 names {name}, which is not in src/pta"


# -- §11's verifiable columns: the files, the figures and the block statuses --------

#: Every file §11's "This build has" column claims, with the code that writes it: an
#: `ARTIFACTS` key for the pipeline's own output, or a module name for a file written
#: somewhere the config does not index (`bundle` writes its manifest beside the archive).
#: `em_import` writes `mux_smatrix.npz` on demand through `ARTIFACTS["mux_npz"]`; the build
#: itself does not run it, so the file is held to the importer, not to the build's output.
#: Declared rather than scraped so that dropping a name from the table fails here too — a
#: regex over the section would happily accept a table with a row removed.
_SUBMISSION_FILES = {
    "pta_chip.gds": ("artifacts", "chip_gds"),
    "pta_core.gds": ("artifacts", "core_gds"),
    "core_smatrix.npz": ("artifacts", "core_npz"),
    "mux_smatrix.npz": ("em_import", "mux_npz"),
    "layout_manifest.json": ("artifacts", "layout"),
    "drc_core.json": ("artifacts", "drc_core"),
    "drc_chip.json": ("artifacts", "drc_chip"),
    "deck_drc.json": ("artifacts", "deck_drc"),
    "deck_lvs.json": ("artifacts", "deck_lvs"),
    "layer_map.json": ("artifacts", "layer_map"),
    "device_list.json": ("artifacts", "device_list"),
    "submission_report.json": ("artifacts", "submission"),
    "pta_frame.gds": ("artifacts", "frame_gds"),
    "frame_report.json": ("artifacts", "frame"),
    "pta_test_structures.gds": ("artifacts", "test_gds"),
    "test_structure_report.json": ("artifacts", "test_structures"),
    "pdk_report.json": ("artifacts", "pdk"),
    "em_block_report.json": ("artifacts", "em_blocks"),
    "em_solve_plan_report.json": ("artifacts", "em_plan"),
    "throughput_report.json": ("artifacts", "scaling"),
    "portal_manifest.json": ("bundle", "portal_manifest.json"),
}
_ARTIFACT_SUFFIXES = (".json", ".gds", ".npz", ".zip")


def _quoted_files(section: str) -> set[str]:
    """The file names §11 quotes in backticks, as opposed to the modules it also names."""
    return {
        name
        for name in backticked(section)
        if name.endswith(_ARTIFACT_SUFFIXES) and "/" not in name and " " not in name
    }


def test_the_artifacts_section_11_names_are_files_the_build_writes(small_cfg, pipeline_result):
    """§11's "This build has" column is a list of files, so each one has to exist.

    Checked here: every artifact-shaped name §11 quotes is declared in `_SUBMISSION_FILES`,
    the `ARTIFACTS` entries still resolve to those names, and the small build left each one
    in its artifacts directory — a renamed artifact fails here rather than only in a table a
    reviewer trusts. `portal_manifest.json` is the one file the config does not index, so it
    is held to the bundler's source instead, including the `bytes` and `sha256` entry the row
    says the manifest indexes with. The layout row's "ports, centres, directions and
    connections" is checked against the manifest's own structure, which is as far as the
    wording can be sourced.

    Not checked here: the parts of the column that describe what a foundry would find — that
    the DRC reports are the keyword for a real deck, that the layout has no crossings (a
    positive-area overlap between two references, which only `drc.check_shorts` reports;
    `drc.check_spacing` skips such a pair because the two nets are joined, so it measures
    clearance and cannot see a crossing — and this file checks neither), that
    `pta_chip.gds` opens in a viewer a fab uses, and that the bundle's device list has the
    dimensions a submission expects. The golden artifacts that would show any of this are
    gitignored, and a test that restated them would only grade its own copy.
    """
    section = doc_section(_SUBMISSION)
    quoted = _quoted_files(section)
    assert quoted == set(_SUBMISSION_FILES), (
        f"§11 names the files {sorted(quoted)}; this test knows "
        f"{sorted(_SUBMISSION_FILES)}. A new table row needs a producer here, and a row "
        "that lost its artifact needs the entry dropped in the same commit"
    )

    sources = {"bundle": module_source(bundle), "em_import": module_source(em_import)}
    for name, (written_by, key) in _SUBMISSION_FILES.items():
        if written_by == "artifacts":
            assert ARTIFACTS[key] == name, (
                f"§11 says the build has `{name}`; `ARTIFACTS[{key!r}]` is "
                f"{ARTIFACTS[key]!r}"
            )
            path = Path(small_cfg.artifacts_dir) / name
            assert path.exists(), (
                f"§11 says the build has `{name}`, and the pipeline wrote no such file"
            )
        else:
            assert f'"{key}"' in sources[written_by], (
                f"§11 says the build has `{name}`; `{written_by}` no longer writes that name"
            )
        if written_by == "em_import":
            assert ARTIFACTS[key] == name, (
                f"§11 says `em_import` writes `{name}`; `ARTIFACTS[{key!r}]` is "
                f"{ARTIFACTS[key]!r}"
            )

    # The row says the manifest indexes the files with sizes and sha256, which is the whole
    # of what it offers a foundry, so the two fields are held to the module that builds it.
    for field in ('"bytes"', '"sha256"'):
        assert field in sources["bundle"], (
            f"§11 says `portal_manifest.json` indexes files by size and sha256; `bundle` no "
            f"longer writes a {field} entry"
        )

    payload = layout_manifest(small_cfg)
    assert "connections" in payload, (
        "§11 says `layout_manifest.json` carries the connections; the manifest has none"
    )
    for block in payload["blocks"]:
        assert block["ports"], f"§11 says every block has ports; {block['name']} has none"
        for port in block["ports"].values():
            assert {"center", "direction"} <= set(port), (
                f"§11 says the manifest carries centres and directions; {block['name']} "
                f"holds {sorted(port)}"
            )


def test_the_drc_figures_section_11_quotes_are_the_rules_the_checks_run(
    cfg, small_cfg, pipeline_result
):
    """The DRC row's three figures are config fields, so they are read rather than trusted.

    Checked here: the core figure in the row is `drc_freeform_um` and the routing pair is
    `drc_min_width`/`drc_min_gap`; the freeform check, run here on the small build's core GDS
    the way `pipeline` runs it, reports those two rules and turns the opening rule on at half
    the width — which is what lets the row name width, gap and opening for the core. The
    routing pair is held to the config and to `check_gds`'s own `None` defaults, which is the
    mechanism by which the chip check picks the config up; the chip DRC itself is not run
    here (it takes about five seconds and needs the layout's declared joints).

    Not checked here, and not checkable in this repository: whether these are the foundry's
    rules. The row's point is that they are homegrown — "not the foundry deck" — and no
    foundry deck is present to compare against, so a fab run failing on shapes these rules
    pass is exactly the gap this test cannot close. Nor does it check that the shipped
    `drc_core.json` was produced at these rules: that file is gitignored, and this test
    re-runs the check instead of reading it.
    """
    section = doc_section(_SUBMISSION)
    row = next(
        (line for line in section.splitlines() if line.startswith("| Foundry DRC deck")),
        None,
    )
    assert row is not None, "§11 no longer has a Foundry DRC deck row"
    has = row.split("|")[2]
    assert "`drc_core.json`" in has and "`drc_chip.json`" in has, (
        f"§11's DRC row no longer names both reports: {has!r}"
    )

    # Each figure is matched with the noun it belongs to, so a pair and a single swapping
    # places is a failure rather than a set of numbers that still adds up.
    core = re.search(r"(\d+(?:\.\d+)?)\s*nm\s+core\b", has)
    assert core is not None, (
        f"§11's DRC row no longer gives the core its own nm figure: {has!r}"
    )
    assert float(core.group(1)) / 1000.0 == pytest.approx(cfg.drc_freeform_um), (
        f"§11 quotes {core.group(1)} nm for the core; `drc_freeform_um` is "
        f"{cfg.drc_freeform_um} um"
    )

    routing = re.search(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*nm\s+routing\b", has)
    assert routing is not None, (
        f"§11's routing figures are no longer a width/gap pair in nm: {has!r}"
    )
    width_nm, gap_nm = (float(value) / 1000.0 for value in routing.groups())
    assert width_nm == pytest.approx(cfg.drc_min_width), (
        f"§11 quotes {routing.group(1)} nm routing width; `drc_min_width` is "
        f"{cfg.drc_min_width} um"
    )
    assert gap_nm == pytest.approx(cfg.drc_min_gap), (
        f"§11 quotes {routing.group(2)} nm routing gap; `drc_min_gap` is {cfg.drc_min_gap} um"
    )
    for rule in ("min_width", "min_gap"):
        assert inspect.signature(drc.check_gds).parameters[rule].default is None, (
            f"§11 holds the routing figures to the config, and `check_gds` no longer takes "
            f"`{rule}` from it by default"
        )

    report = drc.check_gds(
        Path(small_cfg.artifacts_dir) / ARTIFACTS["core_gds"],
        small_cfg,
        rules="freeform",
        min_width=small_cfg.drc_freeform_um,
        min_gap=small_cfg.drc_freeform_um,
        width_method="erosion",
    )
    assert report["min_width_rule_um"] == pytest.approx(small_cfg.drc_freeform_um)
    assert report["min_gap_rule_um"] == pytest.approx(small_cfg.drc_freeform_um), (
        f"§11 calls the core figure a width and gap rule; the check ran gap at "
        f"{report['min_gap_rule_um']} um"
    )
    assert report["opening"] is not None, (
        "§11 names an opening rule for the core, and the freeform check did not run one"
    )
    assert report["opening"]["radius_um"] == pytest.approx(0.5 * small_cfg.drc_freeform_um), (
        f"the opening rule runs at {report['opening']['radius_um']} um, half of "
        f"`drc_freeform_um`, so it tests the {int(1000 * small_cfg.drc_freeform_um)} nm "
        "figure §11 quotes"
    )


def test_the_block_statuses_section_11_quotes_are_the_manifests(small_cfg, pipeline_result):
    """§11 tells a reader what is analytic; the manifest is where the build records that.

    Checked here: the block kinds behind the row's nouns carry `analytic` in the small
    build's `layout_manifest.json`; the build claims no `em_verified` block at all, which is
    what makes the row's "an FDTD/EM solve has to replace each" the gap rather than a status;
    the core's npz records the `analytic` backend, so it is the surrogate the row calls it;
    and its solved matrix is symmetric, which is the "reciprocal" half of that phrase.

    Not checked here: the splitter's status. It is a standalone component (`lo_splitter.gds`)
    with no entry in the manifest's block list and no S-matrix model, so there is nothing to
    read a status from — §11 applies `analytic` to it, and this test can only hold that the
    word and the block are still there. Nor is the claim that those analytic models are
    *right* checked anywhere: that is what an FDTD or EO solve would settle, and the solvers
    are not part of this suite.
    """
    section = doc_section(_SUBMISSION)
    assert "`analytic`" in section, "§11 no longer says which blocks are analytic"
    for noun in ("mux", "MZM", "hybrid", "splitter"):
        assert noun in section, f"§11 no longer applies its status row to the {noun}"

    payload = layout_manifest(small_cfg)
    status = payload["model_status"]
    kinds = {"mux": "wdm_mux", "MZM": "tfln_mzm", "hybrid": "homodyne_hybrid"}
    for noun, kind in kinds.items():
        assert kind in status, (
            f"§11 calls the {noun} analytic; the manifest has no `{kind}` block to read"
        )
        assert status[kind] == "analytic", (
            f"§11 calls the {noun} analytic; `{kind}` is {status[kind]!r} in the manifest"
        )
    assert "em_verified" not in set(status.values()), (
        f"the build claims an EM-verified block in {sorted(status)}; §11 says an EM solve "
        "has to replace every model in this build, and the core is the analytic surrogate"
    )

    stored = np.load(Path(small_cfg.artifacts_dir) / ARTIFACTS["core_npz"])
    backend = str(np.asarray(stored["backend"]).item())
    assert backend == "analytic", (
        f"§11 calls the core a surrogate; `{ARTIFACTS['core_npz']}` records backend "
        f"{backend!r}"
    )
    assert status["freeform_core"] == "analytic", (
        f"§11 applies `analytic` to the core through its surrogate; the manifest says "
        f"{status['freeform_core']!r}"
    )
    matrix = np.asarray(stored["s_matrix"], dtype=complex)
    asymmetry = float(np.max(np.abs(matrix - matrix.transpose(0, 2, 1))))
    assert asymmetry <= 1e-9, (
        f"§11 calls the core reciprocal; its S-matrix differs from its transpose by "
        f"{asymmetry:.3e}"
    )


#: The defect entries `drc.check_gds` returns, and the regex a row has to name one with.
#: The rows are prose, so the vocabulary is declared: a key renamed in `drc.py` fails here
#: rather than leaving both rows describing a report that no longer has that entry. Matched
#: on word boundaries, so a compound that merely contains an entry's word is not that entry:
#: §11's "declared-joint spacing" describes the joint rule without naming the spacing check,
#: and a row has to say `cross-reference spacing`, as the report and `drc.py` do, to list it.
_REPORT_ENTRIES = {
    "width": r"\bwidth\b",
    "gap": r"\bgap\b",
    "spacing": r"\bcross-reference\s+spacing\b",
    "opening": r"\bopening\b",
    "shorts": r"\bshorts\b",
    "connectivity": r"\bconnectivity\b",
}

#: The two rows that say what the DRC reports contain: README's artifact table (every entry)
#: and §11's foundry-deck row (the same list without connectivity, which is not a deck rule).
_ARTIFACTS = "## Artifacts (`artifacts/`, zipped into `dist/pta_portal_bundle.zip`)"
_DRC_ROWS = {
    "README.md": set(_REPORT_ENTRIES),
    "docs/compact-model.md §11": {"width", "gap", "opening", "spacing", "shorts"},
}


def _drc_row_cells() -> dict[str, str]:
    """The description cell of each row that says what the DRC reports contain."""
    artifacts = doc_section(_ARTIFACTS, README)
    row = next(
        (line for line in artifacts.splitlines() if line.startswith("| `drc_core.json`")),
        None,
    )
    assert row is not None, "README's artifact table no longer has a DRC reports row"
    deck = next(
        (
            line
            for line in doc_section(_SUBMISSION).splitlines()
            if line.startswith("| Foundry DRC deck")
        ),
        None,
    )
    assert deck is not None, "§11 no longer has a Foundry DRC deck row"
    return {"README.md": row.split("|")[3], "docs/compact-model.md §11": deck.split("|")[2]}


def test_the_drc_report_rows_name_entries_the_report_returns(small_cfg, pipeline_result):
    """Both rows describe what `drc_core.json` and `drc_chip.json` hold; the keys are the keys.

    A row is prose, so nothing tied its words to `drc.check_gds`'s return value: a check could
    stop being mentioned while the report still carried it, which is how `shorts` — the entry
    the crossing verdict rests on — went unlisted in both rows. Each cell is read and has to
    keep naming the entries it promises today, `shorts` included, each in the report's own
    words: `cross-reference spacing`, not a compound such as "declared-joint spacing" that
    mentions the joint rule without naming the spacing entry the report carries.

    The report is the freeform one, which runs every rule and so returns all six entries; the
    chip report adds none the core report lacks. A row that invents a seventh check is not
    caught here — only a row that drops an entry: an entry `check_gds` no longer returns is
    caught one assert above, on the keys, before either row is read, so the loop below reads
    the cells against a report already known to carry every entry it asks a row to name.
    """
    report = drc.check_gds(
        Path(small_cfg.artifacts_dir) / ARTIFACTS["core_gds"],
        small_cfg,
        rules="freeform",
        min_width=small_cfg.drc_freeform_um,
        min_gap=small_cfg.drc_freeform_um,
        width_method="erosion",
    )
    assert set(_REPORT_ENTRIES) <= set(report), (
        f"`drc.check_gds` no longer returns {sorted(set(_REPORT_ENTRIES) - set(report))}; "
        f"its keys are {sorted(report)}"
    )

    cells = _drc_row_cells()
    for where, required in _DRC_ROWS.items():
        cell = cells[where]
        named = {
            entry
            for entry, pattern in _REPORT_ENTRIES.items()
            if re.search(pattern, cell, flags=re.IGNORECASE)
        }
        unnamed = sorted(required - named)
        assert not unnamed, (
            f"{where} describes the DRC reports without naming {unnamed}, in the words the "
            f"report uses: it lists what `drc.check_gds` returns, and a reader trusting the "
            f"row would not know it does"
        )


#: The writeup's caveat on the baud rate, the section that makes the rate claim, and the §2.1
#: rows the caveat says are still open: subsection, row label, and the words the caveat has to
#: keep using for it. A row that gets answered has to take the caveat with it.
_BAUD_CAVEAT = "**The baud rate is an input, not a result.**"
_BAUD_SECTION = "## 2. What the two interfaces currently cost"
_BAUD_TBD_ROWS = (
    ("2.1.1", "Modulator bandwidth, chirp", "modulator bandwidth"),
    ("2.1.1", "Skew between pairs", "skew"),
    ("2.1.1", "DAC resolution", "DAC"),
    ("2.1.2", "ADC resolution", "ADC"),
)


def _writeup_caveat() -> str:
    """The writeup's baud-rate caveat as one line, its wrapped lines joined."""
    text = DOC.read_text(encoding="utf-8")
    blocks = [re.sub(r"\s+", " ", block).strip() for block in re.split(r"\n\s*\n", text)]
    found = [block for block in blocks if block.startswith(_BAUD_CAVEAT)]
    assert len(found) == 1, (
        f"the writeup has {len(found)} paragraphs opening {_BAUD_CAVEAT!r}; the 25 GBd is an "
        "assumed config field, and exactly one paragraph has to say so"
    )
    return found[0]


def _latency_mentions() -> list[str]:
    """Every shipped module line that mentions latency, as ``module.py:line``."""
    mentions = []
    for path in sorted((ROOT / "src" / "pta").glob("*.py")):
        source = path.read_text(encoding="utf-8").splitlines()
        for number, line in enumerate(source, 1):
            if "latency" in line.lower():
                mentions.append(f"{path.name}:{number}")
    return mentions


def _tbd_row(subsection: str, label: str) -> str:
    """The §2.1 table row for ``label`` in ``subsection``, as one line.

    The caveat and the acceptance table both rest on these rows being open, so the lookup is
    shared: a row that is renamed or deleted fails both, rather than only the guard that
    happens to search for it.
    """
    section = doc_section(f"### {subsection} ", COMPACT_MODEL)
    row = next((line for line in section.splitlines() if line.startswith(f"| {label} |")), None)
    assert row is not None, (
        f"§{subsection} no longer has a {label!r} row; the writeup still calls it TBD"
    )
    return row


def test_the_gpu_writeup_caves_its_baud_rate_to_the_tbd_rows(small_cfg):
    """The writeup's caveat is prose no other guard reads, so it is held to what it cites.

    The paragraph says the symbol rate is a config input rather than a property of the chip,
    and rests that on §2.1.1–§2.1.2 of `docs/compact-model.md`. Nothing tied the two together:
    the paragraph could be deleted, or the modulator-bandwidth, skew, DAC or ADC row could be
    answered, and both copies would go on telling a reader the rate is unproven.

    Checked here: the paragraph is present and still in §2, where the 25 GBd is first claimed;
    it still names `baud_ghz`, cites both §2.1 subsections and uses the words of each TBD row
    it cites; each cited row still exists in that subsection and still reads TBD; and no
    shipped module mentions latency, which is what "no latency is modelled" claims.

    Not checked here: any other sentence in the writeup, and whether those four rows are true
    of the hardware — they are the repo's own open items, and the point of the caveat is that
    nothing has closed them.
    """
    caveat = _writeup_caveat()
    assert caveat in doc_section(_BAUD_SECTION, DOC, one_line=True), (
        f"the baud-rate caveat is no longer in {_BAUD_SECTION!r}, the section whose GBd figure "
        "it qualifies"
    )

    assert "baud_ghz" in backticked(caveat), (
        "the caveat no longer names the config field the symbol rate comes from"
    )
    assert small_cfg.baud_ghz > 0.0, (
        f"the caveat calls the rate an input; `baud_ghz` is {small_cfg.baud_ghz!r}, not a rate"
    )

    for subsection in ("2.1.1", "2.1.2"):
        assert f"§{subsection}" in caveat, (
            f"the caveat no longer cites §{subsection}; the TBD rows it rests on are there"
        )

    for subsection, label, word in _BAUD_TBD_ROWS:
        value = _tbd_row(subsection, label).split("|")[2].strip()
        assert "TBD" in value, (
            f"§{subsection}'s {label!r} row now reads {value!r}; the caveat claims it is still "
            "open, so either the model answers it and the caveat says so, or the row is wrong"
        )
        assert word.lower() in caveat.lower(), (
            f"the caveat no longer names {word!r}, the §{subsection} row it rests on"
        )

    assert "no latency is modelled" in caveat, (
        "the caveat no longer says latency is unmodelled, which is half of what it claims"
    )
    mentions = _latency_mentions()
    assert not mentions, (
        f"the caveat says no latency is modelled, but {mentions} mention it; a latency model "
        "retires that sentence, it does not leave it contradicting the code"
    )


#: The writeup's acceptance table, one row per TBD the caveat names: the row's first cell, the
#: words its criterion has to keep using, and the §2.1 rows that stay open until it is closed.
#: A criterion that drifts off its instrument, or a row dropped, leaves a TBD with no plan.
_ACCEPTANCE_SECTION = "## Confirming the speed"
_ACCEPTANCE_ROWS = (
    ("Modulator bandwidth, chirp", "3 dB", (("2.1.1", "Modulator bandwidth, chirp"),)),
    ("Skew between pairs", "unit interval", (("2.1.1", "Skew between pairs"),)),
    (
        "DAC and ADC resolution",
        "ENOB",
        (("2.1.1", "DAC resolution"), ("2.1.2", "ADC resolution")),
    ),
    ("Latency", "group delay", ()),
)


def _acceptance_rows() -> dict[str, list[str]]:
    """The writeup's acceptance table as cells, keyed by its first cell, header dropped."""
    rows = {}
    for line in doc_section(_ACCEPTANCE_SECTION, DOC).splitlines():
        if not line.startswith("|") or set(line) <= set("|-: "):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells[0] != "TBD":
            rows[cells[0]] = cells
    return rows


def test_the_writeup_states_how_each_tbd_would_be_confirmed():
    """The acceptance table is the only place the four open rows are turned into a criterion.

    A criterion is a promise about a measurement nobody has made yet, so it is the easiest
    prose in the writeup to delete: dropping the section, dropping a row, or rewording an
    "accept when" off its instrument leaves an open TBD with no stated way to close it, and
    every other guard still passes, because the caveat above still names the row.

    Checked here: the section and its four-column table are present; each TBD the caveat names
    has a row whose criterion still names its instrument (3 dB point, unit interval, ENOB,
    group delay); each row's backing §2.1 rows still read TBD; and the closing sentence still
    makes confirmed throughput the measured rate in the model's own product.

    Not checked here: whether those criteria are the right ones, or whether a criterion is
    strict enough — they are targets this repo cannot test, and the guard only keeps them from
    vanishing or drifting off the row they belong to.
    """
    section = doc_section(_ACCEPTANCE_SECTION, DOC)
    assert section.count("| TBD |") == 1, (
        "the acceptance section no longer holds one table headed '| TBD |'"
    )

    rows = _acceptance_rows()
    for label, word, backing in _ACCEPTANCE_ROWS:
        assert label in rows, (
            f"the acceptance table has no {label!r} row, and the caveat still calls that TBD"
        )
        cells = rows[label]
        assert len(cells) == 4, (
            f"the {label!r} row has {len(cells)} cells, not the table's four columns"
        )
        # The instrument and the threshold can sit in either column: the latency row measures
        # a group delay and accepts on a recorded one, so both cells are read.
        assert word.lower() in " ".join(cells[1:3]).lower(), (
            f"the {label!r} row no longer measures or accepts on {word!r}: {cells[1:3]!r}"
        )
        for subsection, tbd_label in backing:
            value = _tbd_row(subsection, tbd_label).split("|")[2].strip()
            assert "TBD" in value, (
                f"§{subsection}'s {tbd_label!r} row now reads {value!r}; the {label!r} "
                "criterion is written as work still to do"
            )

    assert "measured rate in place of `baud_ghz`" in re.sub(r"\s+", " ", section), (
        "the section no longer says the confirmed throughput substitutes the measured rate "
        "into the model's own product"
    )


#: The bench section, in the order it claims is cheapest-first: each row's measurement, a word
#: its setup must keep naming, and the words its acceptance must keep resting on. Reordering the
#: rows, or letting a row accept on nothing measurable, is what this tuple is for.
_BENCH_SECTION = "## What the bench has to measure"
_BENCH_ROWS = (
    ("Heater efficiency at temperature", "resonance shift", ("65 °C", "headroom_derated")),
    ("EO `S21`", "VNA", ("3 dB", "baud rate")),
    ("The twelve-pair eye", "PRBS", ("1e-12 BER", "unit interval")),
    ("Latency", "group delay", ("uncertainty", "timing block")),
)


def _bench_rows() -> list[list[str]]:
    """The bench table's body rows as cells, in the order the document writes them."""
    rows = []
    for line in doc_section(_BENCH_SECTION, DOC).splitlines():
        if not line.startswith("|") or set(line) <= set("|-: "):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells[0].isdigit():
            rows.append(cells)
    return rows


def test_the_writeup_says_what_the_bench_has_to_measure():
    """The bench table is the only place the criteria above are turned into something to build.

    A measurement plan is the part of a writeup that disappears quietly: the acceptance table
    still promises a 3 dB point, and nothing says what bench produces one or in what order to
    buy it. The rows are also easy to shuffle into a nicer-looking sequence, which would lose
    the claim the section exists to make -- the heater sweep is the cheap one and the one every
    other number leans on, so it goes first.

    Checked here: the section and its four-column table are present with rows numbered 1-4; each
    row still names its instrument and still accepts on a number (65 °C and the derated
    headroom, a 3 dB point, 1e-12 BER, a recorded delay with uncertainty); the rows appear in
    that numbered order; and the closing sentence still sends a result back into the open row
    rather than into the figures.

    Not checked here: whether that bench is sufficient or correctly specified -- it is a plan
    this repo cannot run, so the guard only keeps it from vanishing, drifting off its instrument
    or being reordered.
    """
    section = doc_section(_BENCH_SECTION, DOC)
    assert section.count("| # |") == 1, (
        "the bench section no longer holds one table headed '| # |'"
    )

    ordered = _bench_rows()
    # Physical order, not just the numbers: moving a row and its number together keeps every
    # label paired with the right digit while destroying the order the section claims.
    assert [cells[0] for cells in ordered] == [str(n) for n in range(1, len(_BENCH_ROWS) + 1)], (
        f"the bench rows are numbered {[cells[0] for cells in ordered]!r} down the table, and "
        "the section's order is the order to spend money in"
    )
    assert [cells[1] for cells in ordered] == [m for m, _, _ in _BENCH_ROWS], (
        f"the bench rows are ordered {[cells[1] for cells in ordered]!r} down the table, not "
        f"{[m for m, _, _ in _BENCH_ROWS]!r}"
    )

    rows = {cells[1]: cells for cells in ordered}
    for index, (measurement, setup_word, accept_words) in enumerate(_BENCH_ROWS, start=1):
        assert measurement in rows, (
            f"the bench table has no {measurement!r} row, and the acceptance table still "
            "promises a measurement nothing here plans"
        )
        cells = rows[measurement]
        assert len(cells) == 4, (
            f"the {measurement!r} row has {len(cells)} cells, not the table's four columns"
        )
        assert cells[0] == str(index), (
            f"the {measurement!r} row is numbered {cells[0]!r}, not {index}; the section's "
            "order is the order to spend money in"
        )
        assert setup_word.lower() in cells[2].lower(), (
            f"the {measurement!r} row no longer names {setup_word!r} as its instrument: "
            f"{cells[2]!r}"
        )
        for word in accept_words:
            assert word.lower() in cells[3].lower(), (
                f"the {measurement!r} row no longer accepts on {word!r}: {cells[3]!r}"
            )

    flat = re.sub(r"\s+", " ", section)
    assert "lands in the row that is open now" in flat, (
        "the section no longer sends a bench result into the open TBD row rather than into the "
        "figures above"
    )

#: A backticked span that names something in the model rather than a word: a lower-case
#: identifier, or a dotted path into a payload block or a module (``thermal.headroom_derated``,
#: ``layout.dies_per_wafer``). An instrument's ``S21``, a port named in capitals or
#: ``2·N²·K·baud`` does not match, so the check reads the names the writeup makes a claim about.
_CITED_NAME = re.compile(r"^[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)?$")

#: A commit id, which §5 quotes to say when a change landed. It is a reference to the history
#: rather than a name in the tree, so nothing in the model can rename or drop it.
_COMMIT_ID = re.compile(r"^[0-9a-f]{7,40}$")

#: The pta modules the writeup cites by name: ``layout.dies_per_wafer`` reads as an attribute of
#: one of these rather than a key of a payload, and ``pareto_sweep`` or ``verify.lane_trim`` has
#: to be found in one of them.
_CITED_MODULES = {
    module.__name__.rsplit(".", 1)[-1]: module
    for module in (bundle, cli, cpo, drc, layout, metrics, variation, verify, weights)
}

#: The fields the writeup must keep citing, or a row written against them stops being checked:
#: the bench section's derated headroom and assumed rate, and §4's derated reach and ring FSR,
#: which are the row its verdict turns on. Backticks lost to a rewrite are otherwise silent.
_CITED_FIELDS = (
    "thermal.headroom_derated",
    "thermal.reach_k_derated",
    "thermal.ring_fsr_nm",
    "baud_ghz",
)

#: The bench section's two fields, pinned as a claim about that section: the headroom the
#: heater sweep has to keep at or above 1, and the rate every row is specified at.
_BENCH_FIELDS = ("thermal.headroom_derated", "baud_ghz")

#: Names the writeup uses that the model deliberately does not carry, with the reason. Anything
#: else in backticks has to resolve, and an entry nothing cites any more fails the check, so this
#: list cannot quietly become the place unresolved names go to be forgotten.
_NOT_A_NAME = {
    "gpu_chiplet_tx": "§5 names the old TBD parameter that became `host_light_source`",
}


def _bench_field_refs() -> list[tuple[str, str]]:
    """Every field the bench section names, with where it names it.

    The scope is the table's rows plus the sentence directly above the heading. That sentence
    is the hand-off -- the measured rate goes into the model's own product in place of
    ``baud_ghz`` -- and every row is specified at that rate, so the two are one claim. Taking
    it from the blank line before the heading keeps the scope a fixed slice of the file rather
    than "everything about the bench".
    """
    text = DOC.read_text(encoding="utf-8")
    handoff = text[: text.index(_BENCH_SECTION)].rstrip().split("\n\n")[-1]
    refs = [
        (span, "the sentence above the table")
        for span in backticked(handoff)
        if _CITED_NAME.match(span)
    ]
    for cells in _bench_rows():
        refs += [
            (span, f"the {cells[1]!r} row")
            for span in backticked(" ".join(cells))
            if _CITED_NAME.match(span)
        ]
    return refs


def _cited_names() -> list[tuple[str, str]]:
    """Every model name the writeup backticks, with the line it cites it on.

    The scope is the whole document: §2 and §3 cite the modules and the config behind their
    tables, §4's table cites the thermal block by name, and §5 and the benches cite the fields
    the open rows would land in. Line numbers rather than section names keep the report useful
    after a rewrite moves a row.
    """
    refs = []
    for number, line in enumerate(DOC.read_text(encoding="utf-8").splitlines(), start=1):
        for span in backticked(line):
            if _CITED_NAME.match(span) and not _COMMIT_ID.match(span):
                refs.append((span, f"line {number}"))
    return refs


def _printed_payloads(cfg) -> dict[str, dict]:
    """The objects those commands serialize, keyed by the command that prints each one.

    ``pta metrics`` prints a block of ``metrics.json``'s object, and ``pta cpo`` prints the
    thermal block of ``cpo_link.json``'s, so those two are the payloads a reader can look a
    field name up in.
    """
    return {
        "pta metrics": metrics.evaluate(cfg, variation=False),
        "pta cpo": cpo.build(cfg),
        "pta throughput": throughput.report(throughput.load_card(), cfg),
    }


def _payload_names(node: object, out: set[str]) -> None:
    """Every key in a payload, at any depth, plus the names its TBD rows carry.

    ``headroom`` is cited bare while it lives inside ``thermal``, so a bare name is looked for
    at any depth rather than only at the top level. A ``parameter`` value is a TBD row's name
    (``host_light_source``), and a ``name`` value is an option's or target's name
    (``lightmatter_target``), which the writeup cites the same way.
    """
    if isinstance(node, dict):
        for key, value in node.items():
            out.add(key)
            if key in ("parameter", "name") and isinstance(value, str):
                out.add(value)
            _payload_names(value, out)
    elif isinstance(node, list):
        for item in node:
            _payload_names(item, out)


def _model_names(cfg) -> set[str]:
    """Every bare name the tree gives the things the writeup backticks.

    A name resolves as a key anywhere in a printed payload, a field of either config record the
    model reads (``dn_eff_per_k`` is a field of the process config), a name defined in a pta
    module or an argument of one of its functions (``lengths_mm`` is ``pareto_sweep``'s axis),
    or an artifact filename (``cpo_link.json``).
    """
    names = set(ARTIFACTS.values())
    for payload in _printed_payloads(cfg).values():
        _payload_names(payload, names)
    for record in (cfg, variation.load_process()):
        names.update(name for name in dir(record) if not name.startswith("_"))
    for module in _CITED_MODULES.values():
        for name, value in vars(module).items():
            if getattr(value, "__module__", None) != module.__name__:
                continue
            names.add(name)
            if inspect.isfunction(value):
                names.update(inspect.signature(value).parameters)
    return names


#: Reports the writeup cites as supporting inputs that a script writes rather than the build:
#: the guard holds each name to the script that produces it.
_SCRIPT_REPORTS = {
    "mux_resonance_fit.json": "fit_mux_resonances.py",
}


def _script_writes(name: str) -> bool:
    """Whether a script under `scripts/` writes the file the writeup cites."""
    script = _SCRIPT_REPORTS.get(name)
    if script is None:
        return False
    path = ROOT / "scripts" / script
    return path.is_file() and name in path.read_text(encoding="utf-8")


def _is_tree_file(name: str) -> bool:
    """Whether the writeup is naming a file: an artifact the pipeline writes, or one in the tree.

    A module, a doc or a config file is cited the same way as a field, so it is checked the same
    way: the file has to be there, under the name the writeup uses.
    """
    return name in ARTIFACTS.values() or any(
        (folder / name).is_file() for folder in (ROOT / "src" / "pta", DOCS, ROOT / "configs")
    )


def _unresolved(payload: dict, path: str) -> str | None:
    """``None`` if ``path`` resolves, else where the lookup stops and what is there."""
    node: object = payload
    for depth, key in enumerate(path.split(".")):
        if not isinstance(node, dict) or key not in node:
            where = ".".join(path.split(".")[:depth]) or "the top level"
            present = ", ".join(sorted(node)) if isinstance(node, dict) else type(node).__name__
            return f"{where} has no {key!r}, only {present}"
        node = node[key]
    return None


def _unresolved_name(name: str, known: set[str], payloads: dict[str, dict]) -> str | None:
    """``None`` if the writeup's name still exists in the tree, else what was looked for."""
    if _is_tree_file(name) or _script_writes(name):
        return None
    if "." in name:
        head, attribute = name.split(".", 1)
        module = _CITED_MODULES.get(head)
        if module is not None:
            if hasattr(module, attribute):
                return None
            return f"pta.{head} has no {attribute!r}"
        problems = {command: _unresolved(payload, name) for command, payload in payloads.items()}
        if any(problem is None for problem in problems.values()):
            return None
        return "; ".join(f"{command}: {problem}" for command, problem in problems.items())
    if name in known:
        return None
    return (
        "no key of a printed payload, field of the model's config, name or argument in a pta "
        "module, or artifact filename has that name"
    )


def test_the_bench_section_still_names_the_fields_its_rows_read():
    """Row 1 accepts on ``thermal.headroom_derated``, and every row is specified at ``baud_ghz``.

    The two names are the section's own claim about the model: the headroom the heater sweep has
    to keep at or above 1, and the rate each row is measured at. They are pinned here rather than
    left to the whole-document guard, which would still pass if the section lost them while every
    remaining name resolved.

    Checked here: the bench section still backticks both names -- row 1 and the sentence above
    the table.

    Not checked here: that the model has them; the doc-wide guard does the lookup.
    """
    cited = {field for field, _ in _bench_field_refs()}
    for field in _BENCH_FIELDS:
        assert field in cited, (
            f"the bench section no longer names `{field}` in backticks; the rows accept on the "
            "model's own fields, and a citation that lost its backticks is a claim this guard "
            "would stop checking"
        )


#: The number words the power-range paragraph may use for its corner count.
_CORNER_WORDS = {4: "four", 6: "six", 9: "nine", 12: "twelve"}


def _target_parts(cfg, name: str):
    """The sweep and field entries §6's target paragraphs are written against."""
    report = throughput.report(throughput.load_card(), cfg)
    sweep = next(entry for entry in report["sweep"]["targets"] if entry["name"] == name)
    field = next(entry for entry in report["field"]["targets"] if entry["name"] == name)
    return report["sweep"], sweep, field


def test_the_section_6_power_range_is_the_one_the_sweep_runs(cfg):
    """§6 states the assumed range, its ends and the lane counts; the sweep prints all three.

    The paragraph is the written basis for the margin, so a range moved in the card has to
    move here too. Every figure is formatted from the report and looked for as that string:
    a doc that keeps the old range fails beside the range that produced it.
    """
    prose = doc_section(_SECTION_6, DOC, one_line=True)
    sweep, target, _ = _target_parts(cfg, "compatible")
    wall_plug = sweep["laser_wpe"]
    trim = sweep["trim_budget_mw"]

    # The two axes, as ends a reader can check against the block.
    wall_plug_ends = (
        f"`laser_wpe` from {min(wall_plug) * 100:.0f} % to {max(wall_plug) * 100:.0f} %"
    )
    trim_ends = f"`trim_budget_mw` from {min(trim):.1f} mW to {max(trim):.1f} mW"
    assert wall_plug_ends in prose, (
        f"§6 does not state the swept wall-plug range: {wall_plug_ends}"
    )
    assert trim_ends in prose, f"§6 does not state the swept trim range: {trim_ends}"

    # Every corner of the two, which is what the sweep evaluates.
    corners = len(wall_plug) * len(trim)
    assert target["corner_count"] == corners
    counted = f"{_CORNER_WORDS.get(corners, corners)} corners"
    assert counted in prose, f"§6 does not count the corners the sweep runs: {counted}"

    # The bank each end needs, and the one the card carries: the hardest corner's count.
    easiest, hardest = target["easiest"], target["hardest"]
    lane_run = (
        f"from {target['lanes_min']} lanes at {easiest['laser_wpe'] * 100:.0f} %"
        f" wall-plug and {easiest['trim_budget_mw']:.1f} mW of trim"
        f" to {target['lanes_max']} at {hardest['laser_wpe'] * 100:.0f} %"
        f" and {hardest['trim_budget_mw']:.1f} mW"
    )
    assert lane_run in prose, f"§6 does not state the lane counts the corners need: {lane_run}"
    carried = f"the card carries {target['card_lanes']}"
    assert carried in prose, f"§6 does not state the bank the card carries: {carried}"
    assert target["card_lanes"] == target["required_lanes"] == target["lanes_max"]


def test_the_section_6_ratios_are_the_ones_the_report_prints(cfg):
    """The margin and the three figures beside it, held to the field entry they come from."""
    prose = doc_section(_SECTION_6, DOC, one_line=True)
    _, _, field = _target_parts(cfg, "compatible")

    margin = f"a margin of {field['margin'] * 100:.0f} % over"
    tops = f"{round(field['tops'])} TOPS"
    efficiency = f"{field['tops_per_w']:.1f} TOPS/W"
    # The ratios are on the shared basis the field entry states, so they are its numbers.
    throughput_ratio = f"{field['tops_ratio']:.1f}×"
    efficiency_ratio = f"{field['tops_per_w_ratio']:.1f}×"
    for stated in (margin, tops, efficiency, throughput_ratio, efficiency_ratio):
        assert stated in prose, f"§6 states {stated!r}, which the field entry does not give"


def test_the_section_6_lightmatter_figures_are_the_ones_the_report_prints(cfg):
    """The bank over the faster measured part and the two ratios beside it, held to the report.

    §6 states what the card's lightmatter target found, and those figures are the report's,
    so they are rebuilt from it the way the power-range paragraphs are: a moved lane count,
    a moved margin or a moved reference fails here beside the values that produced the
    sentence. The bank is the sweep's number on both checks, which is what makes the
    paragraph a claim about the card rather than about one evaluation.
    """
    prose = doc_section(_SECTION_6, DOC, one_line=True)
    _, target, field = _target_parts(cfg, "lightmatter_target")

    assert field["reference"] == "lightmatter"
    bank = target["lane_bank"]["lanes"]
    assert field["lane_bank"]["lanes"] == bank
    assert target["required_lanes"] == bank
    assert target["card_lanes"] == bank

    stated = (
        f"{bank} lanes",
        f"{round(field['tops'])} TOPS",
        f"{field['tops_per_w']:.2f} TOPS/W",
        f"{field['tops_ratio']:.2f}×",
        f"{field['tops_per_w_ratio']:.2f}×",
    )
    for figure in stated:
        assert figure in prose, f"§6 does not state {figure!r}, which the report prints"


def test_the_section_6_table_rows_for_the_margin_targets_are_the_report_ones(cfg):
    """Each margin target has its own table row, and every cell is the report's figure.

    The table compared only the golden build, so a reader had to join the prose paragraphs
    to the measured rows they answer. Each target row is rebuilt here from the report: the
    design cell names the bank the sweep sets and the part the row answers, the two figure
    cells carry the model's number with the one-per-MAC number beside it, and the measured
    column keeps the caveat every model row in this table carries.
    """
    section = doc_section(_SECTION_6, DOC)
    rows = [row for row in _table(section, "Design") if row[0].startswith("**This PTA**")]
    assert len(rows) == 4, (
        "the table has the golden build, one row per margin target and the GPU row"
    )

    caveat = "**no — model output at the assumed 25 GBd**"
    for name, part, row in (
        ("compatible", "PACE", rows[1]),
        ("lightmatter_target", "Lightmatter", rows[2]),
    ):
        _, target, field = _target_parts(cfg, name)
        bank = target["lane_bank"]["lanes"]
        assert field["lane_bank"]["lanes"] == bank
        assert f"{bank} lanes" in row[0], f"§6's {name} row does not name its {bank} lanes"
        assert part in row[0], f"§6's {name} row does not name the part it answers"
        assert row[1] == (
            f"{field['tops']:.1f} TOPS ({field['tops_mac']:.1f} on one operation per MAC)"
        ), f"§6's throughput cell for {name} is not the report's"
        assert row[2] == (
            f"{field['tops_per_w']:.2f} TOPS/W "
            f"({field['tops_per_w_mac']:.2f} on one operation per MAC)"
        ), f"§6's efficiency cell for {name} is not the report's"
        assert row[3] == caveat, f"§6's {name} row drops the model-output caveat"
        assert row[4] == "—", f"§6's {name} row names a reference; the model has none"


def test_the_section_6_table_row_for_the_gpu_league_target_is_the_report_one(cfg):
    """The GPU row is the one comparison whose die is over the card's area limit.

    The card's third target answers the fastest part in the table, and it is the only one
    that cannot be met inside the limits the card sets: the lane bank and the 40 GBd rate
    that reach the H100's throughput cost a die past the 600 mm² limit. That is the row's
    point, so the area cell is rebuilt here from the report's own `area_mm2`,
    `area_limit_mm2` and `over_area_mm2`, and the row fails if the die comes back inside
    the limit without the sentence changing.

    The bank is the card's own override rather than a sweep's, because this target states
    no margin: it is a rate and a lane count the card carries, not a bank the sweep found.
    """
    section = doc_section(_SECTION_6, DOC)
    rows = [row for row in _table(section, "Design") if row[0].startswith("**This PTA**")]
    assert len(rows) == 4, "the table has the golden build and one row per target"
    row = rows[3]

    card = throughput.load_card()
    option = next(entry for entry in card.options if entry.name == "gpu_league")
    report = throughput.report(card, cfg)
    field = next(
        entry for entry in report["field"]["targets"] if entry["name"] == "gpu_league"
    )

    assert field["reference"] == "h100"
    assert field["margin"] is None, "the GPU row states a margin the card does not set"
    assert field["within_limits"] is False
    assert field["over_area_mm2"] > 0.0
    assert field["over_power_w"] == 0.0, "the GPU row is over the area limit, not the power one"

    lanes = int(option.overrides["N"])
    lines = int(option.overrides["K"])
    baud = float(option.overrides["baud_ghz"])
    assert f"{lanes} lanes on {lines} lines at {baud:g} GBd" in row[0], (
        f"§6's GPU row does not name the {lanes} lanes on {lines} lines at {baud:g} GBd "
        "the card carries"
    )
    assert f"{field['tops_ratio']:.2f}× the H100's throughput" in row[0], (
        f"§6's GPU row does not state the {field['tops_ratio']:.2f}× ratio the report gives"
    )

    # The die against the limit, and the excess as the difference between them.
    area = (
        f"**{field['area_mm2']:.1f} mm² — {field['over_area_mm2']:.1f} mm² over the card's "
        f"{field['area_limit_mm2']:.0f} mm² limit**"
    )
    assert area in row[0], (
        f"§6's GPU row does not state the die against the area limit: {area}"
    )

    assert row[1] == (
        f"{field['tops']:.1f} TOPS ({field['tops_mac']:.1f} on one operation per MAC)"
    ), "§6's throughput cell for gpu_league is not the report's"
    assert row[2] == (
        f"{field['tops_per_w']:.2f} TOPS/W "
        f"({field['tops_per_w_mac']:.2f} on one operation per MAC)"
    ), "§6's efficiency cell for gpu_league is not the report's"
    assert row[3] == f"**no — model output at the assumed {baud:g} GBd**", (
        "§6's GPU row drops the model-output caveat, or states a rate the card does not"
    )
    assert row[4] == "—", "§6's GPU row names a reference; the model has none"

def test_the_section_6_gpu_league_paragraph_is_the_one_the_report_prints(cfg):
    """The paragraph beside the GPU row states what its lanes buy and what its die costs.

    The row stated those figures on its own, so a reader met the overrun only in the table.
    Every number in the paragraph is rebuilt here from the report's field entry and the
    option's own row: a moved area, limit, margin or rate fails beside the sentence that
    states it. Unlike the two margin targets the field entry carries no lane bank, because
    the card sets this rate and count itself, so the bank asserted here is the override.
    """
    prose = doc_section(_SECTION_6, DOC, one_line=True)
    card = throughput.load_card()
    option = next(entry for entry in card.options if entry.name == "gpu_league")
    report = throughput.report(card, cfg)
    field = next(
        entry for entry in report["field"]["targets"] if entry["name"] == "gpu_league"
    )
    row = next(entry for entry in report["options"] if entry["name"] == "gpu_league")

    assert field["lane_bank"] is None, "the GPU target found a bank; the card sets the count"
    lanes = int(option.overrides["N"])
    lines = int(option.overrides["K"])
    baud = float(option.overrides["baud_ghz"])

    stated = (
        f"{lanes} lanes on {lines} lines at {baud:g} GBd",
        f"{field['tops']:.1f} TOPS ({field['tops_mac']:.1f} on one operation per MAC)",
        f"{field['tops_per_w']:.2f} TOPS/W ({field['tops_per_w_mac']:.2f} on one operation "
        "per MAC)",
        f"{field['tops_ratio']:.2f}× the H100's throughput",
        f"{field['tops_per_w_ratio']:.2f}×",
        f"draws {row['power_w']['total']:.1f} W, inside the card's {card.power_limit_w:.0f} W "
        "limit",
        f"{field['area_mm2']:.1f} mm² against the {field['area_limit_mm2']:.0f} mm² limit, "
        f"{field['over_area_mm2']:.1f} mm² over",
        f"{field['area_mm2'] / lanes:.1f} mm² for each of the {lanes} lanes",
    )
    for figure in stated:
        assert figure in prose, f"§6 does not state {figure!r}, which the report prints"

    # The overrun is real, and it is the area limit rather than the power one.
    assert field["within_limits"] is False
    assert field["over_area_mm2"] > 0.0
    assert field["over_power_w"] == 0.0, "the GPU row is over the area limit, not the power one"

#: §6's rival rows and the card's reference for each: the row's label, the unit its
#: throughput cell prints the published figure in, and the words its efficiency cell uses.
#: ``None`` is a cell the row leaves empty because the part states no such figure.
_RIVAL_ROWS = (
    ("h100", "**NVIDIA H100 SXM**", "{tops:,.0f} TFLOPS", "{efficiency:.1f} TFLOPS/W (derived)"),
    ("lightmatter", "Lightmatter, four", "{tops:.1f} TOPS", "{efficiency:.2f} TOPS/W (derived)"),
    ("pace", "Lightelligence PACE", "{tops:.2f} TOPS", "{efficiency:.2f} TOPS/W with lasers"),
    ("taichi", "Taichi, 64", None, "{efficiency:.0f} TOPS/W, on-chip"),
    ("xu", "Xu et al., vector", "{tops:.1f} TOPS", None),
    ("qant", "Q.ANT NPU Gen 2", "{gops:.0f} GOPS", None),
)


def test_the_section_6_rival_rows_are_the_field_references_the_card_quotes(cfg):
    """Every rival row states the card's reference for that part, in the unit the row uses.

    The rival rows were the last figures in §6 with no guard: a typo in 65.5 TOPS, or a
    reference changed in the card, left the table and the card telling a reader two
    different things with nothing failing. Each row is joined to its reference by name
    here, and both figure cells are formatted from the card the same way the doc writes
    them, so a moved published figure fails beside the row that quotes it. The efficiency
    of a part that gives watts is the division the report makes, not a second number.

    The two ratios §6 draws from those parts follow the same way: the multipliers against
    the golden build are computed from the card's throughputs and the model's own MAC rate,
    and the efficiency comparison is the card's two efficiencies side by side.
    """
    section = doc_section(_SECTION_6, DOC)
    rows = _table(section, "Design")
    rivals = [row for row in rows if not row[0].startswith("**This PTA**")]
    assert len(rivals) == len(_RIVAL_ROWS), (
        f"§6 has {len(rivals)} rival rows, and the guard names {len(_RIVAL_ROWS)}"
    )

    references = {reference.name: reference for reference in throughput.load_card().references}
    assert set(references) == {name for name, _, _, _ in _RIVAL_ROWS}, (
        "the card quotes a reference §6's rival rows do not show, or the other way round"
    )

    for name, label, throughput_format, efficiency_format in _RIVAL_ROWS:
        row = next((entry for entry in rivals if entry[0].startswith(label)), None)
        assert row is not None, f"§6 has no rival row starting with {label!r}"
        reference = references[name]
        # The part's efficiency as the report reads it: the stated ratio, or the division
        # of its throughput by its watts. None is a reference that states neither.
        efficiency = (
            reference.tops_per_w
            if reference.tops_per_w is not None
            else (
                reference.tops / reference.power_w if reference.power_w else None
            )
        )

        if throughput_format is None:
            assert row[1] == "—", (
                f"§6's {name} row states a throughput, and its reference states none: {row[1]!r}"
            )
        else:
            stated = throughput_format.format(
                tops=reference.tops,
                gops=reference.tops * 1000.0 if reference.tops is not None else None,
            )
            assert stated in row[1], (
                f"§6's {name} row does not state the card's {stated!r}: {row[1]!r}"
            )

        if efficiency_format is None:
            assert row[2] == "—", (
                f"§6's {name} row states an efficiency, and its reference states none: "
                f"{row[2]!r}"
            )
        else:
            stated = efficiency_format.format(efficiency=efficiency)
            assert stated in row[2], (
                f"§6's {name} row does not state the card's {stated!r}: {row[2]!r}"
            )

    # The ratios beside the table, from the same two references.
    report = metrics.evaluate(cfg, variation=False)
    macs = report["macs_per_symbol"] * report["baud_ghz"] / 1e3
    lightmatter, pace = references["lightmatter"], references["pace"]
    prose = doc_section(_SECTION_6, DOC, one_line=True)
    multipliers = (
        f"{lightmatter.tops / macs:.0f}× below Lightmatter's {lightmatter.tops:.1f} and "
        f"{pace.tops / macs:.1f}× below PACE's {pace.tops:.2f}"
    )
    assert multipliers in prose, (
        f"§6 does not state the multipliers its references give: {multipliers}"
    )
    band = (
        f"{report['tops_per_w']:.2f} TOPS/W against Lightmatter's "
        f"{lightmatter.tops / lightmatter.power_w:.2f} and PACE's {pace.tops_per_w:.2f}"
    )
    assert band in prose, f"§6 does not state the efficiency band its references give: {band}"


def test_every_field_the_writeup_cites_is_one_the_model_carries(cfg):
    """§4 accepts on ``thermal.headroom_derated``, and §2 states every figure at ``baud_ghz``.

    A backticked name is a promise that the tree still has it: a reader takes the name from
    §4's table and looks it up in ``cpo_link.json``, or follows ``layout.dies_per_wafer`` into
    ``layout.py``. Renaming that key or function would leave the writeup citing something
    nothing emits. Only the bench section's two fields were checked before this, so §4's row
    and the rest of the document could drift out from under their names unnoticed.

    Checked here: every lower-case backticked name in the writeup resolves -- as a payload key
    at any depth, a config field, a module name or attribute or function argument, a TBD row's
    parameter name, or a file the tree carries; the fields the bench and §4 rows are written
    against are still cited; and the one name the writeup says was replaced is the only
    exception, with no stale entries in that list.

    Not checked here: the values, or whether a name still means what it did -- a rename that
    left the old spelling resolving somewhere else in the model is invisible to a lookup.
    """
    refs = _cited_names()
    cited = {name for name, _ in refs}
    for name in _CITED_FIELDS:
        assert name in cited, (
            f"the writeup no longer cites `{name}`, and a row in it is written against that "
            "field; losing the backticks would stop this check seeing a rename"
        )

    known = _model_names(cfg)
    payloads = _printed_payloads(cfg)
    stale = set(_NOT_A_NAME)
    for name, where in refs:
        if name in _NOT_A_NAME:
            stale.discard(name)
            continue
        problem = _unresolved_name(name, known, payloads)
        assert problem is None, f"the writeup cites `{name}` at {where}, and {problem}"
    assert not stale, (
        f"{sorted(stale)!r} is excused in _NOT_A_NAME and the writeup no longer cites it; drop "
        "the entry so the exceptions stay a list of what the document actually says"
    )

IMPLEMENTATION_PLAN = DOCS / "implementation-plan.md"

#: The two docs that repeat the golden-build throughput away from the writeup's §2: the doc,
#: the heading whose results table carries the row, and the compact-model link as that doc
#: writes it. Both echo the same figure, so both carry the same sentence under it.
_THROUGHPUT_ECHOES = (
    (README, "## Golden-build results", "[`docs/compact-model.md`](docs/compact-model.md)"),
    (
        IMPLEMENTATION_PLAN,
        "## 2. Architecture as built",
        "[`compact-model.md`](compact-model.md)",
    ),
)

#: The sentence that has to sit directly under each echoed table. It covers all three figures
#: the table quotes at the assumed rate, not just TOPS.
_THROUGHPUT_CAVEAT = (
    "**The throughput, efficiency (TOPS/W) and energy per MAC are model outputs at the assumed "
    "`baud_ghz`, not measurements.**"
)


def _throughput_echo(path: Path, section_heading: str) -> tuple[str, str]:
    """The ``| Throughput |`` row and the paragraph under its table, both as one line."""
    lines = doc_section(section_heading, path).splitlines()
    start = next(
        (i for i, line in enumerate(lines) if line.startswith("| Throughput |")), None
    )
    assert start is not None, (
        f"{path.name} {section_heading!r} no longer has a '| Throughput |' row"
    )
    index = start + 1
    while index < len(lines) and lines[index].lstrip().startswith("|"):
        index += 1
    while index < len(lines) and not lines[index].strip():
        index += 1
    paragraph = []
    while index < len(lines) and lines[index].strip():
        paragraph.append(lines[index])
        index += 1
    merged = re.sub(r"\s+", " ", " ".join(paragraph)).strip()
    assert merged.startswith(_THROUGHPUT_CAVEAT), (
        f"{path.name} no longer opens the paragraph under its results table with "
        f"{_THROUGHPUT_CAVEAT!r}; the 25 GBd would read as a measured rate again"
    )
    return lines[start].strip(), merged


def test_the_repeated_speed_figures_carry_the_writeup_caveat(cfg):
    """README and the plan print "2.4 TOPS at 25 GBd" with the writeup's §2 nowhere near it.

    The caveat and the acceptance table live in `docs/gpu-pta-integration.md`, but the figure a
    reader meets first is the one-line row in the README's results table and in §2 of the
    implementation plan. Neither doc said the 25 GBd is an assumption, so both made the
    throughput look measured, and nothing tied them to the section that says otherwise.

    Checked here: each of those two rows still reads the model's own `tops` and `baud_ghz`;
    the paragraph directly under its table opens with the same caveat sentence, which covers
    the efficiency and fJ/MAC figures the same table prints; it names `baud_ghz`, cites
    §2.1.1–§2.1.2 and links the writeup's acceptance section, uses the words of each TBD row
    that section has a criterion for, and says no latency is modelled; each cited row still
    reads TBD; and the writeup's acceptance table still covers every row the link promises a
    criterion for.

    Not checked here: whether those criteria can be met — the rows they close are open, and
    this guard only keeps the two echoes from losing the sentence that says so.
    """
    measured = metrics.evaluate(cfg, variation=False)
    expected = (
        f"| Throughput | {measured['tops']:.1f} TOPS at {measured['baud_ghz']:.0f} GBd |"
    )
    covered = {
        tbd_label
        for *_head, backing in _ACCEPTANCE_ROWS
        for _subsection, tbd_label in backing
    }

    for path, section_heading, compact_link in _THROUGHPUT_ECHOES:
        row, caveat = _throughput_echo(path, section_heading)
        assert row == expected, (
            f"{path.name} states {row!r}; the model at this config gives {expected!r}, so "
            "either the row was edited by hand or `metrics.evaluate` moved"
        )
        above = doc_section(section_heading, path, one_line=True).split(_THROUGHPUT_CAVEAT)[0]
        for figure in ("TOPS/W", "fJ/MAC"):
            assert figure in above, (
                f"{path.name}'s table no longer prints {figure!r} above the caveat, which now "
                "claims to cover it"
            )
        assert compact_link in caveat, (
            f"{path.name}'s caveat no longer links {compact_link!r}, where the TBD rows are"
        )
        assert "gpu-pta-integration.md#confirming-the-speed" in caveat, (
            f"{path.name}'s caveat no longer points at the writeup's acceptance section"
        )
        for subsection in ("2.1.1", "2.1.2"):
            assert f"§{subsection}" in caveat, (
                f"{path.name}'s caveat no longer cites §{subsection}, which the link promises"
            )
        assert "no latency is modelled" in caveat.lower(), (
            f"{path.name}'s caveat no longer says latency is unmodelled"
        )
        for subsection, label, word in _BAUD_TBD_ROWS:
            assert word.lower() in caveat.lower(), (
                f"{path.name}'s caveat no longer names {word!r}, the §{subsection} row it "
                "says is open"
            )
            assert label in covered, (
                f"the writeup's acceptance table no longer covers {label!r}, which "
                f"{path.name} points a reader at"
            )
            value = _tbd_row(subsection, label).split("|")[2].strip()
            assert "TBD" in value, (
                f"§{subsection}'s {label!r} row now reads {value!r}; {path.name}'s caveat "
                "still says that rate is unproven"
            )


#: The rows of the two docs' results tables that restate a model output. `Throughput` is not
#: here -- the caveat test above compares that row -- and neither are `Signed MVM error` and
#: `DRC`: those quote the golden build's own reports (`verification.json`, `drc_*.json`),
#: which are gitignored, so no clean checkout can re-derive them. `Kernel` has no counterpart
#: in the plan's table, whose §2 states the comb in bullets with a 625 GHz spacing no field
#: computes, so only the README's row is read.
_GOLDEN_ROWS = (
    (README, "## Golden-build results", "| Kernel |"),
    (README, "## Golden-build results", "| Power / efficiency |"),
    (README, "## Golden-build results", "| Receiver |"),
    (IMPLEMENTATION_PLAN, "## 2. Architecture as built", "| Wall-plug power |"),
    (IMPLEMENTATION_PLAN, "## 2. Architecture as built", "| Energy efficiency |"),
    (IMPLEMENTATION_PLAN, "## 2. Architecture as built", "| Receiver |"),
)


def _fixed(value: float, places: int) -> str:
    """A model figure at the precision its doc rounds to, halves rounded up.

    The model's RF drive is 0.735 W and the plan prints 0.74; ``format(0.735, ".2f")`` gives
    0.73 because the stored double sits just under the decimal, so the row is rebuilt with
    the half-up rounding the prose used rather than the binary result.
    """
    quantum = Decimal(1).scaleb(-places)
    return str(Decimal(repr(round(value, 9))).quantize(quantum, rounding=ROUND_HALF_UP))


def _golden_row(path: Path, section_heading: str, prefix: str) -> str:
    """The results-table row that starts with ``prefix``, as one stripped line."""
    row = next(
        (
            line
            for line in doc_section(section_heading, path).splitlines()
            if line.startswith(prefix)
        ),
        None,
    )
    assert row is not None, f"{path.name} {section_heading!r} has no {prefix!r} row"
    return row.strip()


def _expected_golden_row(prefix: str, cfg, report: dict) -> str:
    """The row, rebuilt from the report the pipeline prints at this config.

    The shared figures are rounded once and reused, so the plan's total and its terms cannot
    disagree with each other while each agrees with the report.
    """
    power = report["power_w"]
    total = _fixed(power["total"], 2)
    efficiency = _fixed(report["tops_per_w"], 2)
    energy = _fixed(report["energy_per_mac_fj"], 0)
    receiver = (
        f"| Receiver | {_fixed(report['snr_db'], 1)} dB SNR, "
        f"{_fixed(report['enob_bits'], 2)}-bit ENOB |"
    )
    comb = "/".join(f"{wavelength:.0f}" for wavelength in report["wavelengths_nm"])
    rows = {
        "| Kernel |": (
            f"| Kernel | {cfg.N}×{cfg.N} signed complex, K = {cfg.K} lines @ {comb} nm |"
        ),
        "| Power / efficiency |": (
            f"| Power / efficiency | {total} W, {efficiency} TOPS/W, {energy} fJ/MAC |"
        ),
        "| Receiver |": receiver,
        "| Wall-plug power |": (
            f"| Wall-plug power | {total} W (laser {_fixed(power['laser'], 2)}, "
            f"RF {_fixed(power['rf_drive'], 2)}, DAC/ADC {_fixed(power['dac_adc'], 2)}, "
            f"thermal {_fixed(power['thermal_tuning'], 2)}) |"
        ),
        "| Energy efficiency |": (
            f"| Energy efficiency | {efficiency} TOPS/W, {energy} fJ/MAC |"
        ),
    }
    assert prefix in rows, f"no expected row is built for {prefix!r}"
    return rows[prefix]


def test_the_golden_build_rows_are_the_ones_the_model_prints(cfg):
    """README and the plan restate the build's kernel, power, efficiency and receiver figures.

    Both docs open with a results table, and only its Throughput row was compared with the
    report: a change to the link model moved ``metrics.evaluate``'s power, efficiency, SNR or
    ENOB while the two tables kept printing the old numbers, and nothing failed. The plan
    also splits the wall-plug total into the four terms it sums, which is where a changed
    share would hide.

    Checked here: each row's whole line is the string this config's report builds -- the
    kernel from ``N``, ``K`` and ``wavelengths_nm``; total power, TOPS/W, fJ/MAC, SNR and
    ENOB at the precision the prose rounds them to; and the plan's laser, RF, DAC/ADC and
    thermal shares.

    Not checked here: the `Signed MVM error` and `DRC` rows, which quote the golden
    `verification.json` and `drc_*.json` (gitignored, so no clean checkout has them); the
    chip's block, port and route counts, which need a layout run; or the plan's 625 GHz comb
    spacing, which no field computes.
    """
    report = metrics.evaluate(cfg, variation=False)
    for path, section_heading, prefix in _GOLDEN_ROWS:
        label = prefix.strip("| ")
        row = _golden_row(path, section_heading, prefix)
        expected = _expected_golden_row(prefix, cfg, report)
        assert row == expected, (
            f"{path.name}'s {label} row reads {row!r}; the model at this config gives "
            f"{expected!r}, so either the row was edited by hand or the report moved"
        )


def _comb_bullet(path: Path, section_heading: str) -> str:
    """The section's ``**Comb**`` bullet, wrapped lines joined into one."""
    lines = doc_section(section_heading, path).splitlines()
    start = next(
        (index for index, line in enumerate(lines) if line.startswith("* **Comb**")), None
    )
    assert start is not None, f"{path.name} {section_heading!r} has no '**Comb**' bullet"
    block = [lines[start]]
    for line in lines[start + 1 :]:
        if not line.strip() or line.startswith("* "):
            break
        block.append(line)
    return re.sub(r"\s+", " ", " ".join(block)).strip()


def test_the_plans_comb_bullet_is_the_config(cfg):
    """The plan states the kernel twice: in its results table and as the comb that feeds it.

    The bullet is where a reader learns what the kernel is -- how many lines, which
    wavelengths, how much light per line -- and none of those figures was read by a test, while
    the same three are in the README's Kernel row. A change to ``wavelengths_um`` would have
    left the plan launching the build on a comb it no longer uses.

    Checked here: the line count, the three wavelengths in the order the config lists them, and
    the per-line launch power, each read from ``metrics.evaluate``'s report of this config.

    Not checked here: the 625 GHz spacing in the same parenthetical. No field computes it, and
    the comb is not evenly spaced in frequency -- the 1545-1550 nm step is about 626 GHz and the
    1550-1555 nm step about 622 GHz -- so the figure is prose, and rewriting it has to be a
    deliberate reading of the grid rather than a comparison this guard can make.
    """
    report = metrics.evaluate(cfg, variation=False)
    bullet = _comb_bullet(IMPLEMENTATION_PLAN, "## 2. Architecture as built")
    wavelengths = " / ".join(f"{value:.0f}" for value in report["wavelengths_nm"])
    assert f"K = {cfg.K} lines at {wavelengths} nm" in bullet, (
        f"the plan's comb bullet reads {bullet!r}; the config gives {cfg.K} lines at "
        f"{wavelengths} nm"
    )
    assert f"{cfg.laser_mw_per_line:g} mW per line" in bullet, (
        f"the plan's comb bullet no longer launches {cfg.laser_mw_per_line:g} mW per line: "
        f"{bullet!r}"
    )


def test_the_efficiency_figures_are_labelled_model_outputs(cfg):
    """0.92 TOPS/W is quoted twice away from those caveats, and both quotes read as properties.

    The plan's risk register caps "TOPS/W at 0.92 in the … golden build" and only the scaling
    projection beside it says "on the same model", so the cap read as a fact about the build.
    §2.1.4 of the compact model listed the 4 × 4 efficiency with no qualifier beside a
    "model only" 16 × 16 cell, and the contrast implied the unqualified one was measured.

    Checked here: the risk row still quotes 0.92 TOPS/W and now calls it a model output at the
    assumed rate; §2.1.4's efficiency row still quotes the figure `metrics.evaluate` gives and
    labels both of its columns "model only".

    Not checked here: the rest of the risk register or §2.1.4, or whether the 16 × 16 point is
    itself reachable — it is the model's next point, not a build.
    """
    section = doc_section("## 7. Risk register", IMPLEMENTATION_PLAN)
    row = next(
        (
            line
            for line in section.splitlines()
            if line.startswith("| Laser wall-plug dominates")
        ),
        None,
    )
    assert row is not None, "the plan's risk register no longer has the laser wall-plug row"
    merged = re.sub(r"\s+", " ", row)
    assert "TOPS/W at 0.92" in merged, (
        "the plan's risk row no longer quotes the golden build's 0.92 TOPS/W"
    )
    assert "model output at the assumed" in merged, (
        "the plan's risk row quotes 0.92 TOPS/W without saying it is a model output at the "
        "assumed rate, so the cap reads as a property of the build"
    )
    assert "on the same model" in merged, (
        "the scaling projections beside it were the model's; the row no longer says so"
    )

    counts = doc_section("### 2.1.4 ", COMPACT_MODEL)
    efficiency = next(
        (line for line in counts.splitlines() if line.startswith("| Efficiency at that point |")),
        None,
    )
    assert efficiency is not None, "§2.1.4 no longer has an 'Efficiency at that point' row"
    cells = [cell.strip() for cell in efficiency.strip().strip("|").split("|")]
    assert len(cells) == 3, f"§2.1.4's efficiency row has {len(cells)} cells, not three"
    measured = metrics.evaluate(cfg, variation=False)
    assert cells[1].startswith(f"{measured['tops_per_w']:.2f} TOPS/W"), (
        f"§2.1.4's 4 × 4 cell reads {cells[1]!r}; the model gives "
        f"{measured['tops_per_w']:.2f} TOPS/W at this config"
    )
    assert all("model only" in cell for cell in cells[1:3]), (
        f"§2.1.4 labels one efficiency column and not the other: {cells[1:3]!r}"
    )


def _risk_row(section: str, prefix: str) -> list[str]:
    """The risk register's row that starts with ``prefix``, as its cells."""
    row = next((line for line in section.splitlines() if line.startswith(prefix)), None)
    assert row is not None, f"the plan's risk register has no {prefix!r} row"
    return [cell.strip() for cell in row.strip().strip("|").split("|")]

#: The rate and launch the plan's scaling projections are evaluated at: 40 GBd and 4 mW per
#: line, with the comb at half the lane count -- the pairing its 16 × 16 / 8-line and
#: 32 × 32 / 16-line points use.
_SCALING_BAUD_GHZ = 40.0
_SCALING_MW_PER_LINE = 4.0


def _scaling_point(cfg, n: int, laser_wpe: float | None = None) -> float:
    """TOPS/W for ``n`` lanes at the plan's scaling rate and launch, comb at ``n // 2``."""
    overrides = dict(
        N=n,
        wavelengths_um=tuple(float(value) for value in np.linspace(1.535, 1.565, n // 2)),
        baud_ghz=_SCALING_BAUD_GHZ,
        laser_mw_per_line=_SCALING_MW_PER_LINE,
    )
    if laser_wpe is not None:
        overrides["laser_wpe"] = laser_wpe
    return metrics.evaluate(cfg.with_overrides(**overrides), variation=False)["tops_per_w"]


def _tops_per_w_crossings(cfg) -> dict[float, float]:
    """Where the lane sweep crosses 15 and 30 TOPS/W, between neighbouring lane counts.

    The row quotes the window with an ``≈`` because the crossing lands between two lanes; the
    caller truncates to the lane below, which is the number the plan writes.
    """
    crossings: dict[float, float] = {}
    previous_n, previous = 4, _scaling_point(cfg, 4)
    for n in range(5, 257):
        value = _scaling_point(cfg, n)
        # A step that does not rise has no crossing to interpolate: dividing by it would be a
        # ZeroDivisionError on a plateau and a negative fraction on a falling curve. Skip such
        # a step, keeping the last rising point, so a clamp the model grows later fails the
        # assertion below rather than crashing the test.
        if value > previous:
            for target in (15.0, 30.0):
                if target not in crossings and value >= target:
                    crossings[target] = previous_n + (target - previous) / (value - previous)
            previous_n, previous = n, value
        if len(crossings) == 2:
            return crossings
    raise AssertionError(f"the lane sweep reached {sorted(crossings)}, not both targets")


def test_the_plan_risk_register_figures_are_the_models(cfg):
    """The register quotes the RF and trim budgets, the heater split and the laser projections.

    Those figures are the report, the config and the model's own scaling points repeated in
    prose, and nothing read them: the register's own guard holds only the 0.92 TOPS/W cap and
    the sentence that calls it a model output. A changed heater count, a moved laser share or a
    sweep that no longer reaches the quoted window would leave the row promising numbers the
    model does not give.

    Checked here: the MZM row's arm length, Vπ and rate, and the RF power it charges; the ring
    row's Q, comb spacing, trim budget, the 12/20/4 split that has to sum to the heater count,
    and the thermal line the same row names; the laser's share of wall-plug power; and
    the row's two projections -- 16 × 16 / 40 GBd on a 40 % WPE laser, and the lane
    counts where the sweep crosses 15 and 30 TOPS/W, which it quotes as an ``≈`` window.

    Not checked here: the 0.51 % MVM error and the DRC figures, which quote gitignored
    golden reports; the driver item; or whether a 92-lane core is buildable, which is the
    simulation the row's alternative asks for.
    """
    section = doc_section("## 7. Risk register", IMPLEMENTATION_PLAN)
    report = metrics.evaluate(cfg, variation=False)
    power = report["power_w"]

    drive = _risk_row(section, "| 5 mm MZM,")
    v_pi = cfg.v_pi_l / cfg.mod_length_mm * 10.0
    assert drive[0] == f"{cfg.mod_length_mm:g} mm MZM, Vπ = {v_pi:g} V at {cfg.baud_ghz:g} GBd", (
        f"the MZM risk row reads {drive[0]!r}; the config gives a {cfg.mod_length_mm:g} mm "
        f"arm at Vπ = {v_pi:g} V, driven at {cfg.baud_ghz:g} GBd"
    )
    assert f"{_fixed(power['rf_drive'], 3)} W RF budget" in drive[2], (
        f"the MZM risk row charges {drive[2]!r} for the drive; the report's RF power is "
        f"{power['rf_drive']:.3f} W"
    )

    heat = _risk_row(section, "| Ring thermal drift")
    spacing_nm = (max(cfg.wavelengths_um) - min(cfg.wavelengths_um)) / (cfg.K - 1) * 1e3
    ring, lane, lo = cfg.N * cfg.K, cfg.N * (cfg.K + 2), cfg.N
    assert f"Q = {cfg.ring_q / 1000:g} k, {_fixed(spacing_nm, 0)} nm grid" in heat[0], (
        f"the ring risk row reads {heat[0]!r}; the config gives Q = {cfg.ring_q:g} on a "
        f"{spacing_nm:g} nm grid"
    )
    assert f"{_fixed(cfg.trim_budget_mw, 1)} mW today" in heat[2], (
        f"the ring risk row no longer quotes trim_budget_mw as {cfg.trim_budget_mw:g} mW: "
        f"{heat[2]!r}"
    )
    assert f"{ring + lane + lo} trimmers ({ring} ring, {lane} lane, {lo} LO)" in heat[2], (
        f"the ring risk row no longer splits {ring + lane + lo} trimmers into the ring, lane "
        f"and LO channels the layout draws: {heat[2]!r}"
    )
    assert f"{_fixed(power['thermal_tuning'], 2)} W in the power table" in heat[2], (
        f"the ring risk row points at a thermal line that is not the report's "
        f"{power['thermal_tuning']:.2f} W: {heat[2]!r}"
    )

    laser = _risk_row(section, "| Laser wall-plug dominates")
    share = power["laser"] / power["total"] * 100.0
    assert f"({_fixed(share, 1)} % of power)" in laser[0], (
        f"the laser risk row reads {laser[0]!r}; the laser is {share:.1f} % of the "
        f"{power['total']:.2f} W total"
    )

    # The row's two projections are model points as well: the 16 × 16 / 40 GBd figure at the
    # shipped laser, the same point on a 40 % WPE laser, and the lane counts where the sweep
    # crosses 15 and 30 TOPS/W.
    base = _fixed(_scaling_point(cfg, 16), 2)
    boosted = _fixed(_scaling_point(cfg, 16, laser_wpe=0.4), 2)
    assert f"from {base} to {boosted} TOPS/W" in laser[2], (
        f"the laser risk row reads {laser[2]!r}; the model gives {base} TOPS/W at 16 × 16 / "
        f"40 GBd and {boosted} on a 40 % WPE laser"
    )
    crossings = _tops_per_w_crossings(cfg)
    window = f"N ≈ {int(crossings[15.0])}–{int(crossings[30.0])}"
    assert window in laser[1], (
        f"the laser risk row no longer states {window!r}; the sweep crosses 15 TOPS/W at "
        f"{crossings[15.0]:.1f} lanes and 30 at {crossings[30.0]:.1f}"
    )

_SECTION_6 = "## 6. How the PTA compares with published accelerators"


def test_the_comparison_table_is_the_model_and_a_link_per_rival(cfg):
    """§6's first row is the model, and every rival row carries its own source.

        The section adds figures this repository does not compute, so it cannot be rebuilt from
    a model the way §2–§4 are. What can be held is the split: every row marked *this PTA* is
    `metrics.evaluate`'s report and says out loud that it is a model output with no
    measurement; each rival row cites a numbered reference that resolves to a block with a
    URL, and says whether its figure is measured or not. A row that borrows a published
    number without a reference, or a PTA row that drifts from the payload, fails here.
    """
    section = doc_section(_SECTION_6, DOC)
    rows = _table(section, "Design")
    report = metrics.evaluate(cfg, variation=False)

    ours = [row for row in rows if row[0].startswith("**This PTA**")]
    rivals = [row for row in rows if not row[0].startswith("**This PTA**")]
    assert rows[0] is ours[0], f"§6's first row is {rows[0][0]!r}, not the PTA"
    assert ours[0][1] == f"{report['tops']:.1f} TOPS"
    assert ours[0][2] == f"{report['tops_per_w']:.2f} TOPS/W"
    for row in ours:
        assert "model output" in row[3], (
            f"§6's {row[0]!r} row reads {row[3]!r}; the column must say this is a model "
            "output, because nothing here is measured"
        )
        assert row[4] == "—", (
            f"§6's {row[0]!r} row is the model's and cites a part: {row[4]!r}"
        )

    # The reference list, one block per [n], each with a URL a reader can follow.
    blocks = [
        block
        for block in re.split(r"(?m)^(?=\[\d+\])", section)
        if re.match(r"\[\d+\]", block)
    ]
    refs = {re.match(r"\[(\d+)\]", block).group(1): block for block in blocks}
    assert len(refs) == len(blocks), "§6 repeats a reference number"
    for number, block in refs.items():
        assert "https://" in block, f"§6's reference [{number}] has no link"

    # Each rival row cites a number that resolves, and says what kind of figure it is.
    for row in rivals:
        assert row[4] != "—", f"§6's {row[0]!r} row has no reference"
        cited = re.findall(r"\[(\d+)\]", row[4])
        assert cited, f"§6's {row[0]!r} row cites no reference: {row[4]!r}"
        for number in cited:
            assert number in refs, f"§6's {row[0]!r} row cites [{number}], which is not listed"
        assert re.search(r"measured|vendor spec|projected", row[3]), (
            f"§6's {row[0]!r} row does not say whether the figure is measured: {row[3]!r}"
        )

    prose = doc_section(_SECTION_6, DOC, one_line=True)
    # The two model figures the prose repeats outside the table.
    assert f"{report['enob_bits']:.1f} ENOB" in prose
    assert f"snr_db` of {report['snr_db']:.2f} dB" in prose

    # The two multipliers are this build against two published throughputs, both counted in
    # MACs: the model's TOPS counts a multiply and an add separately, so it is halved first.
    macs = report["macs_per_symbol"] * report["baud_ghz"] / 1e3
    assert f"{65.5 / macs:.0f}× below Lightmatter" in prose
    assert f"{8.19 / macs:.1f}× below PACE" in prose

    # The scaled build the section offers instead of a bigger die: eight lanes at eight
    # lines and the same baud, so the model's own 2·N²·K·baud product and not a figure
    # multiplied out here. K follows the comb, so the eight lines go with the eight lanes.
    scaled = cfg.with_overrides(
        N=8, wavelengths_um=tuple(1.535 + 0.005 * k for k in range(8))
    )
    assert scaled.K == scaled.N == 8, (
        f"§6 offers N = K = 8; the overrides give N = {scaled.N} and K = {scaled.K}"
    )
    scaled_tops = metrics.evaluate(scaled, variation=False)["tops"]
    assert f"At N = K = 8 the same model gives {scaled_tops:.1f} TOPS" in prose

    # A density is not a throughput: no row may put an area figure in that column, and the
    # one that used to is now stated in the prose where its unit is unambiguous.
    for row in rows:
        assert "/mm²" not in row[1], (
            f"§6's {row[0]!r} row has a density in the throughput column: {row[1]!r}"
        )
    assert "879 TMAC/s/mm²" in prose, "§6 no longer states Taichi's area efficiency"

    # The converter budget and the trim power the new paragraph names are model quantities
    # too: ``evaluate`` charges ``electrical_pj_per_symbol`` per symbol and one trimmer's
    # ``trim_budget_mw`` per heater, so both are read back rather than quoted.
    assert f"{metrics.link_parameters(cfg).electrical_pj_per_symbol:g} pJ per symbol" in prose, (
        "§6 states the converter budget; the model's number is no longer the one in the text"
    )
    assert f"trim heaters' {cfg.trim_budget_mw:g} mW each" in prose


def test_the_section_6_figures_in_the_reference_notes_are_the_prose_ones():
    """Three published figures in §6's prose are read back from the card's reference notes.

    The rival rows are held to the card's numbers, but the prose beside them adds figures
    from the same papers: Lightmatter's 79.6 W split into 78 W electrical and 1.6 W
    optical, Taichi's 879 TMAC/s/mm² area efficiency and Xu et al.'s 3.8 TOPS matrix
    figure. Each is parsed out of the reference's own `note` and looked for in the
    paragraph or row that states it, so a prose figure the card does not record fails
    beside the note that would have to change with it.

    The one figure the card does not carry is only asserted to stay stated: the H100's
    1,979 TFLOPS with sparsity. The card rounds the GPU to its 989 TFLOPS dense count,
    so that figure is not twice a number it holds, and it comes from the cited data
    sheet alone. The H100's bandwidth and PACE's precision are read back from the notes
    in `test_the_section_6_rival_prose_is_the_card_notes_ones`.
    """
    section = doc_section(_SECTION_6, DOC)
    prose = doc_section(_SECTION_6, DOC, one_line=True)
    references = {reference.name: reference for reference in throughput.load_card().references}
    rows = _table(section, "Design")

    # Lightmatter's power, as the paper's two parts and as their sum.
    lightmatter = references["lightmatter"]
    split = re.search(
        r"([\d.]+) W is the paper's ([\d.]+) W electrical plus ([\d.]+) W optical",
        lightmatter.note,
    )
    assert split is not None, f"the card no longer records Lightmatter's split: {lightmatter.note!r}"
    total, electrical, optical = (float(value) for value in split.groups())
    assert total == pytest.approx(lightmatter.power_w), (
        "the card's note and its `power_w` state two different totals for Lightmatter"
    )
    assert electrical + optical == pytest.approx(lightmatter.power_w, abs=1e-9), (
        f"Lightmatter's split, {electrical} W plus {optical} W, does not sum to its {total} W"
    )
    assert f"by {total:.1f} W (" in prose, (
        f"§6 does not state the {total:.1f} W the card records for Lightmatter"
    )
    assert f"({electrical:.0f} W electrical plus {optical:.1f} W optical)" in prose, (
        f"§6 does not state Lightmatter's {electrical:.0f} W and {optical:.1f} W split"
    )

    # Taichi's area efficiency, the figure its note says is not a throughput.
    taichi = references["taichi"]
    area = re.search(r"([\d.]+) TMAC/s/mm2", taichi.note)
    assert area is not None, f"the card no longer records Taichi's area efficiency: {taichi.note!r}"
    area_efficiency = float(area.group(1))
    assert f"{area_efficiency:,.0f} TMAC/s/mm²" in prose, (
        f"§6 does not state Taichi's {area_efficiency:,.0f} TMAC/s/mm²"
    )

    # Xu et al.'s matrix figure, in the throughput cell beside the vector one.
    xu = references["xu"]
    matrix = re.search(r"and ([\d.]+) for the matrix", xu.note)
    assert matrix is not None, f"the card no longer records Xu's matrix figure: {xu.note!r}"
    matrix_tops = float(matrix.group(1))
    xu_row = next(row for row in rows if row[0].startswith("Xu et al., vector"))
    assert f"{matrix_tops:.1f} matrix" in xu_row[1], (
        f"§6's Xu row does not state the card's {matrix_tops:.1f} TOPS matrix figure: "
        f"{xu_row[1]!r}"
    )

    # The figures the prose states stay stated, so a reader is not left with a row that
    # quietly dropped them; only the H100's 1,979 has no card field, as the docstring says.
    assert "3.35 TB/s" in prose, "§6 no longer states the H100's HBM3 bandwidth"
    assert "1,979 with structured sparsity" in prose, (
        "§6 no longer states the H100's sparsity figure"
    )
    assert "PACE's 7.6-bit" in prose, "§6 no longer states PACE's converter precision"

def test_the_section_6_rival_prose_is_the_card_notes_ones(cfg):
    """Every claim §6's prose makes about a rival is one the card records or states.

    The rival rows and the note-carried figures already had guards, but the prose beside
    the table also says where each part's figure comes from and what it counts:
    Lightmatter's 16-bit block floating point with 7-bit cells and its precision claim,
    PACE's 7.6-bit matrix-vector product, Taichi's diffraction and its precision claim,
    Xu et al.'s off-chip comb, Q.ANT's product page, and the H100's memory, bandwidth,
    derived efficiency and gap. Each sentence is read back from the card's own notes and
    fields here. The prose called Q.ANT's 8 GOPS a data sheet while the card recorded the
    vendor's product page; the sentence now names the page the card records.

    Not checked, because the card still rounds the GPU to its 989.0 TFLOPS dense count:
    the H100's 1,979 TFLOPS with structured sparsity. That figure is only asserted to
    stay stated.
    """
    section = doc_section(_SECTION_6, DOC)
    prose = doc_section(_SECTION_6, DOC, one_line=True)
    rows = _table(section, "Design")
    rivals = [row for row in rows if not row[0].startswith("**This PTA**")]
    card = throughput.load_card()
    references = {reference.name: reference for reference in card.references}
    report = metrics.evaluate(cfg, variation=False)

    def row_for(name):
        label = next(label for ref, label, _, _ in _RIVAL_ROWS if ref == name)
        return next(row for row in rivals if row[0].startswith(label))

    # The measured column follows the card: a note that says "not measured" belongs to a
    # vendor-spec row, and every other reference is a measured part.
    assert "The rival rows are measured silicon unless the row says otherwise." in prose
    for name, reference in references.items():
        measured = row_for(name)[3]
        if "not measured" in reference.note:
            assert "vendor spec" in measured and "not measured" in measured, (
                f"§6's {name} row reads {measured!r}; the card's note says the figure is "
                "not measured"
            )
        else:
            assert measured == "measured", (
                f"§6's {name} row reads {measured!r}; the card records a measured figure"
            )

    # Lightmatter: four cores, the precision accounting and the precision claim.
    lightmatter = references["lightmatter"]
    assert "four 128 x 128 cores" in lightmatter.note
    assert "package of four 128 \u00d7 128 cores" in prose
    assert "16-bit block floating point" in lightmatter.note
    assert "7 bits per weight cell" in lightmatter.note
    assert (
        "counts its operations as 16-bit block floating point, though each weight cell "
        "stores only 7 bits" in prose
    )
    assert "claims precision on real networks" in lightmatter.note
    assert "Lightmatter and Taichi claim precision on real networks" in prose
    assert "plus 1.6 W optical" in lightmatter.note

    # PACE: lasers counted, and the precision beside the model's own ENOB.
    pace = references["pace"]
    assert "lasers counted" in pace.note
    assert "both count their own lasers" in prose
    assert "7.6-bit matrix-vector product" in pace.note
    assert (
        f"{report['enob_bits']:.1f} ENOB against PACE's 7.6-bit matrix-vector product"
        in prose
    )

    # Taichi: diffraction, on-chip efficiency and the precision claim.
    taichi = references["taichi"]
    assert (
        "diffraction and interference rather than wavelength-multiplied weights"
        in taichi.note
    )
    assert (
        "Taichi computes with diffraction and interference rather than wavelength-multiplied "
        "weights" in prose
    )
    assert f"its {taichi.tops_per_w:.0f} TOPS/W is a different kind of operation" in prose
    assert "claims precision on real networks" in taichi.note

    # Xu et al.: the off-chip comb, which is why the row has no chip area to quote.
    xu = references["xu"]
    assert "comb they generate off the chip" in xu.note
    assert "bench is not a chip area" in xu.note
    assert (
        "spread the vector over a comb they generate off the chip, so their bench is not a "
        "chip area" in prose
    )

    # Q.ANT: the 8 GOPS is the vendor's product page, not a data sheet.
    qant = references["qant"]
    assert "vendor's product page" in qant.note
    assert (
        f"Q.ANT's {qant.tops * 1000:.0f} GOPS comes from the vendor's product page" in prose
    )
    assert "data sheet" not in prose, (
        "§6 calls Q.ANT's figure a data sheet; the card records the vendor's product page"
    )

    # The H100: memory and bandwidth from its note, the dense figure, the derived
    # efficiency and the rough gap from its fields and the model's own TOPS.
    h100 = references["h100"]
    assert "80 GB HBM3" in h100.note
    assert "80 GB HBM3" in row_for("h100")[0]
    bandwidth = re.search(r"([\d.]+) TB/s memory bandwidth", h100.note)
    assert bandwidth is not None, (
        f"the card no longer records the H100's bandwidth: {h100.note!r}"
    )
    assert f"{bandwidth.group(1)} TB/s of HBM3 bandwidth" in prose
    assert f"{h100.tops:,.0f} TFLOPS of dense fp16 tensor math" in prose
    assert "1,979 with structured sparsity" in prose
    assert (
        f"about {h100.tops / h100.power_w:.1f} TFLOPS/W if the dense fp16 figure is "
        f"divided by the {h100.power_w:.0f} W TDP" in prose
    )
    gap = h100.tops / report["tops"]
    assert f"about {round(gap, -2):.0f}\u00d7 below the first figure" in prose, (
        f"§6 no longer states the ~{round(gap, -2):.0f}\u00d7 gap the H100's "
        f"{h100.tops:.0f} TFLOPS gives over the model's {report['tops']:.1f} TOPS"
    )

    # The faster measured part is the table's first measured row, and the third target
    # answers the fastest reference on the shared MAC basis.
    measured_rows = [row for row in rivals if row[3] == "measured"]
    assert measured_rows[0][0].startswith("Lightmatter, four")
    assert (
        f"The table's first measured row is Lightmatter at {lightmatter.tops:.1f} TOPS and "
        f"{lightmatter.tops / lightmatter.power_w:.2f} TOPS/W" in prose
    )
    targets = [option for option in card.options if option.lever == "target"]
    assert [option.name for option in targets][2] == "gpu_league"
    assert "The card's third target answers the fastest row in the table" in prose

    def shared(reference):
        if reference.tops is None:
            return 0.0
        return reference.tops / throughput.OPS_PER_MAC[reference.counts]

    fastest = max(references, key=lambda name: shared(references[name]))
    assert targets[2].reference == fastest == "h100", (
        "§6 says the third target answers the fastest row; the card's fastest reference "
        f"is {fastest!r} and the target names {targets[2].reference!r}"
    )

def test_the_section_6_lightmatter_paragraph_names_the_bank_it_has_to_build(cfg):
    """The 31 lanes are arithmetic until a layout draws them; §6 names what that takes.

    The throughput report's build check holds every target bank to the drawn die and names
    the stages an analytic bank needs. The paragraph beside the Lightmatter row is where a
    reader meets the ratio, so it carries the check's own statement: the drawn lanes and
    lines, the 31-lane bank that is not among them, and the stages it would need first. A
    moved floorplan, a renamed stage or a drawing the bank grew into fails here beside the
    sentence. The manifest is built from the config the way the drawing's is shaped, so
    this runs without an artifacts directory.
    """
    prose = doc_section(_SECTION_6, DOC, one_line=True)
    envelope = layout.die_envelope_um(cfg)
    manifest = {
        "bounds_um": {"width": envelope["width_um"], "height": envelope["height_um"]},
        "blocks": [
            {
                "kind": "freeform_core",
                "ports": {f"IN_{i}": {} for i in range(cfg.N)}
                | {f"OUT_{i}": {} for i in range(cfg.N)},
            },
            {
                "kind": "wdm_mux",
                "ports": {f"CH_IN_{i}": {} for i in range(cfg.K)} | {"BUS_OUT": {}},
            },
        ],
        "drc": {"passes": True},
    }
    report = throughput.report(throughput.load_card(), cfg, manifest=manifest)
    build = report["build"]
    target = next(
        entry for entry in build["targets"] if entry["name"] == "lightmatter_target"
    )
    assert target["drawn"] is False
    assert (target["lanes"], target["lines"]) == (31, 3)

    needs = "; ".join(entry["needs"] for entry in build["steps"][:-1])
    needs += "; and " + build["steps"][-1]["needs"]
    sentence = (
        f"The layout draws {build['drawn']['lanes']} lanes and {build['drawn']['lines']} "
        f"lines, so its {target['lanes']} lanes on {target['lines']} lines are "
        "`die_envelope_um` arithmetic, not a build: the throughput report's build check "
        "says the bank needs " + needs + "."
    )
    assert sentence in prose, (
        "§6's Lightmatter paragraph does not state the bank and its stages as the build "
        f"check prints them: {sentence!r}"
    )

    # The port row is the second geometry fact: the golden region cannot hold 31 lanes,
    # and the 31-lane config grows it to 124 um.
    ports = report["ports"]
    span = next(
        entry for entry in ports["targets"] if entry["name"] == "lightmatter_target"
    )
    assert span["span_um"] == pytest.approx(120.0)
    assert span["edge_margin_um"] == pytest.approx(cfg.port_edge_margin_um)
    assert span["required_um"] == pytest.approx(120.0 + 2 * cfg.port_edge_margin_um)
    assert span["fits"] is False
    region = (
        f"The {target['lanes']} lanes also span {span['span_um']:g} µm at the "
        f"{ports['port_pitch_um']:g} µm `port_pitch`, with {span['edge_margin_um']:g} µm "
        f"clear at each edge inside the {span['required_um']:g} µm `design_ly` of "
        f"`configs/pta_31lane.yaml`, so that config's port row fits its region; the golden "
        f"build stays at {ports['design_ly_um']:g} µm and its throughput report says the region "
        "would have to grow before the bank is drawn."
    )
    assert region in prose, (
        "§6's Lightmatter paragraph does not state the port row the grown region holds: "
        f"{region!r}"
    )

    # The checks the sentences cite have to be the ones that report those facts.
    check = next(entry for entry in report["checks"] if entry["check"] == "build")
    assert check["passes"] is True
    assert "`die_envelope_um` arithmetic" in check["detail"]
    port_check = next(entry for entry in report["checks"] if entry["check"] == "ports")
    assert port_check["passes"] is True
    assert "lightmatter_target's 31 lanes span 120 um" in port_check["detail"]
    assert "need 140 um with edge margin" in port_check["detail"]
    assert "would have to grow" in port_check["detail"]
