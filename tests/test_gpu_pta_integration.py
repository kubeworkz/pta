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

The 10 mm row of §3's electrode table is the point of that table that nothing asserted
before: the 5 mm row is the golden build and the 20 mm row is pinned by the artifact tests in
``test_metrics.py``, so the middle length could drift without any test noticing.

Only formatting is trusted: each assertion compares the document's cell text with a string
formatted from the model, so a doc that rounds a figure differently is a failure rather than
a near-enough match. Nothing here changes a number; a figure the model no longer gives fails,
and the fix is in one of the two, decided by which is wrong.
"""

from __future__ import annotations

import math
import re

import pytest

from conftest import COMPACT_MODEL, DOCS, ROOT, doc_section
from pta import cpo, layout, metrics, variation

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
    assert grid == 1408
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
