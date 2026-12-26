"""The host-side contract must agree with the configuration, the layout and the link model."""

from __future__ import annotations

import dataclasses
import inspect
import json
import math
import re
from pathlib import Path

import gdstk
import numpy as np
import pytest
import yaml

from conftest import (
    CONFIG_PATH,
    backticked,
    backticked_identifiers,
    doc_section,
    layout_manifest,
    module_source,
)
from pta import blocks, core, host_interface, metrics, pdk, smodels, variation, verify
from pta.cli import main
from pta.config import ARTIFACTS, AcceleratorConfig

#: The checklist that closes the contract. Its `Row` column is what ties a question to the
#: `tbd` entry it answers, so these are parsed rather than restated.
_CHECKLIST = "### 2.1.6"
_ROW_LINE = re.compile(r"^\|\s*[^|]*?\s*\|\s*(?P<row>[^|]*?)\s*\|")


def test_mzm_drive_is_the_configs_v_pi_and_the_link_models_power(small_cfg, pipeline_result):
    payload = host_interface.build(small_cfg, layout_manifest(small_cfg))
    drive = payload["mzm_drive"]

    assert drive["v_pi_v"] == pytest.approx(small_cfg.v_pi)
    assert drive["peak_differential_v"] == pytest.approx(small_cfg.v_pi)
    assert drive["peak_to_peak_v"] == pytest.approx(2.0 * small_cfg.v_pi)
    assert drive["slope_at_null_v_per_unit_x"] == pytest.approx(2.0 * small_cfg.v_pi / math.pi)
    assert drive["null_v"] == 0.0
    assert drive["sample_rate_gs_s"] == pytest.approx(small_cfg.baud_ghz)
    assert drive["symbol_period_ps"] == pytest.approx(1000.0 / small_cfg.baud_ghz)

    # The same RF power the power table charges, so the file cannot disagree with metrics.json.
    report = metrics.evaluate(small_cfg, variation=False)
    assert drive["rf_power_w_total"] == pytest.approx(report["power_w"]["rf_drive"])
    assert drive["reference_impedance_ohm"] == pytest.approx(
        metrics.link_parameters(small_cfg).rf_termination_ohm
    )


def test_every_channel_names_a_pad_or_port_the_layout_has(small_cfg, pipeline_result):
    manifest = layout_manifest(small_cfg)
    payload = host_interface.build(small_cfg, manifest)
    pads = {terminal["name"]: terminal for terminal in manifest["terminals"]}

    pairs = payload["mzm_drive"]["channels"]
    assert len(pairs) == small_cfg.N * small_cfg.K
    for pair in pairs:
        name = f"MZM_L{pair['lane']}_C{pair['line']}"
        assert pair["name"] == name
        for key, pad_name in (("rf_p", f"RF_P_{name}"), ("rf_n", f"RF_N_{name}")):
            reference = pair["terminals"][key]
            assert reference["name"] == pad_name
            assert reference["name"] in pads, "the channel must name a pad in the manifest"
            assert reference["center_um"] == pytest.approx(pads[pad_name]["center_um"])
            assert reference["layer"] == "rf_metal"
        assert pair["center_um"] == pytest.approx(pads[f"RF_P_{name}"]["center_um"])
        assert pair["wavelength_nm"] == pytest.approx(small_cfg.wavelengths_um[pair["line"]] * 1000)

    # Each detector channel names its optical detector plane and its drawn pad on the
    # on-die photodiode inside the hybrid cell.
    detectors = payload["detection"]["channels"]
    net_names = {net["name"] for net in manifest["nets"]}
    assert len(detectors) == 2 * small_cfg.N
    for detector in detectors:
        assert detector["optical_port"] == detector["name"]
        assert detector["center_um"] == pytest.approx(manifest["ports"][detector["name"]]["center"])
        terminal = detector["terminal"]
        assert terminal["name"] == detector["name"]
        assert terminal["name"] in pads, "the channel must name a pad in the manifest"
        assert terminal["center_um"] == pytest.approx(pads[terminal["name"]]["center_um"])
        assert terminal["layer"] == "rf_metal"
        assert terminal["net"] in net_names

    for channel in payload["heater_control"]["list"]:
        assert channel["name"] in pads, "every heater channel must name a drawn pad"
        assert channel["center_um"] == pytest.approx(pads[channel["name"]]["center_um"])
        assert channel["layer"] == "heater"


def test_heater_channels_match_the_drawn_split_and_the_budget(small_cfg, pipeline_result):
    payload = host_interface.build(small_cfg, layout_manifest(small_cfg))
    heaters = payload["heater_control"]

    roles = [channel["role"] for channel in heaters["list"]]
    assert roles.count("mux_ring") == small_cfg.N * small_cfg.K
    assert roles.count("hybrid_lo_arm") == small_cfg.N
    assert roles.count("route_lead_in") == small_cfg.N * (small_cfg.K + 2)
    assert heaters["channels"] == 2 * small_cfg.N * small_cfg.K + 3 * small_cfg.N
    assert heaters["channels"] == len(heaters["list"])
    assert heaters["total_mw"] == pytest.approx(
        small_cfg.trim_budget_mw * heaters["channels"]
    )
    assert payload["counts"]["heater_channels"] == heaters["channels"]


def test_manifest_terminals_are_the_drawn_pads(small_cfg, pipeline_result):
    manifest = layout_manifest(small_cfg)
    terminals = manifest["terminals"]
    roles = {}
    for terminal in terminals:
        roles[terminal["role"]] = roles.get(terminal["role"], 0) + 1

    assert roles == {
        "mzm_rf_p": small_cfg.N * small_cfg.K,
        "mzm_rf_n": small_cfg.N * small_cfg.K,
        "mzm_rf_g": small_cfg.N * small_cfg.K,
        "pd_pos": small_cfg.N,
        "pd_neg": small_cfg.N,
        "mux_ring": small_cfg.N * small_cfg.K,
        "hybrid_lo_arm": small_cfg.N,
        "route_lead_in": small_cfg.N * (small_cfg.K + 2),
    }
    assert len({terminal["name"] for terminal in terminals}) == len(terminals)
    bounds = manifest["bounds_um"]
    for terminal in terminals:
        x, y = terminal["center_um"]
        half = 0.5 * terminal["pad_size_um"][0]
        # A pad inside the existing die: the terminals add no die area.
        assert bounds["x_min"] <= x - half and x + half <= bounds["x_max"]
        assert bounds["y_min"] <= y - half and y + half <= bounds["y_max"]
        assert terminal["layer_xy"] == (
            [12, 0] if terminal["kind"] in ("rf", "detector") else [10, 0]
        )


def test_netlist_maps_every_pad_to_the_net_of_its_device(small_cfg, pipeline_result):
    manifest = layout_manifest(small_cfg)
    nets = manifest["nets"]
    terminals = {terminal["name"]: terminal for terminal in manifest["terminals"]}

    assert len(nets) == len(terminals)
    assert len({net["name"] for net in nets}) == len(nets)
    kinds: dict[str, int] = {}
    for net in nets:
        kinds[net["kind"]] = kinds.get(net["kind"], 0) + 1
        # One pad per net today: the build draws a single pad for every drive, return and
        # trimmer, so a net with several pads would be a change to the mask.
        assert len(net["pads"]) == 1
        pad = terminals[net["pads"][0]]
        assert net["name"] == pad["net"]
        assert net["device"] == pad["anchor"]
        assert net["role"] == pad["role"]
        assert net["name"] == f"NET_{pad['name']}"
    assert kinds == {
        "rf_signal": small_cfg.N * small_cfg.K,
        # RF_N contacts the upper ground plane, RF_G the lower one: two returns per MZM.
        "rf_return": 2 * small_cfg.N * small_cfg.K,
        "thermal": 2 * small_cfg.N * small_cfg.K + 3 * small_cfg.N,
        "photocurrent": 2 * small_cfg.N,
    }

    # The contract carries the same netlist, and every channel it lists is on one of them.
    payload = host_interface.build(small_cfg, manifest)
    assert payload["nets"] == nets
    assert payload["counts"]["nets"] == len(nets)
    listed = {net["name"] for net in payload["nets"]}
    for pair in payload["mzm_drive"]["channels"]:
        for reference in pair["terminals"].values():
            assert reference["net"] in listed
    for channel in payload["heater_control"]["list"]:
        assert channel["net"] in listed


def test_a_manifest_without_pads_is_an_error_rather_than_a_guess(small_cfg, pipeline_result):
    manifest = dict(layout_manifest(small_cfg))
    manifest.pop("terminals")
    with pytest.raises(host_interface.HostInterfaceError, match="no terminals"):
        host_interface.build(small_cfg, manifest)


def test_a_manifest_without_nets_is_an_error_rather_than_a_guess(small_cfg, pipeline_result):
    manifest = dict(layout_manifest(small_cfg))
    manifest.pop("nets")
    with pytest.raises(host_interface.HostInterfaceError, match="no nets"):
        host_interface.build(small_cfg, manifest)


def test_unknown_parameters_are_null_rather_than_guessed(small_cfg, pipeline_result):
    payload = host_interface.build(small_cfg, layout_manifest(small_cfg))
    rows = {row["parameter"]: row for row in payload["tbd"]}

    assert set(rows) >= {"dac_bits", "adc_bits", "pair_skew", "heater_bus", "line_separation"}
    for row in payload["tbd"]:
        assert row["value"] is None
        assert row["reason"]
        assert row["section"].startswith("2.1.")
    # The absent config fields stay absent: nothing invents a resolution for the host.
    assert payload["status"]["netlist"] is None


def test_the_grxgpu_checklist_names_exactly_the_open_rows(small_cfg, pipeline_result):
    """§2.1.6 and the JSON's ``tbd`` list have to be the same set, in both directions.

    A new ``tbd`` row without a question leaves the host guessing what to answer; a question
    left behind after its row is filled tells the host to answer something already settled.
    """
    section = doc_section(_CHECKLIST)

    named = [
        name
        for line in section.splitlines()
        if (match := _ROW_LINE.match(line)) is not None
        for name in backticked_identifiers(match.group("row"))
    ]
    assert named, "§2.1.6's tables no longer name a `tbd` row in their second column"
    assert len(named) == len(set(named)), f"§2.1.6 asks the same row twice: {named}"

    open_rows = {row["parameter"] for row in host_interface.build(small_cfg, layout_manifest(small_cfg))["tbd"]}
    missing = sorted(open_rows - set(named))
    stale = sorted(set(named) - open_rows)
    assert not missing, f"§2.1.6 does not ask about {missing}"
    assert not stale, f"§2.1.6 names rows that are no longer `tbd`: {stale}"


#: The four questions an on-die diode would have to answer. §2.1.2's table and its "what the
#: diode would fill" paragraph both name them, and the contract keeps one `null` row each,
#: so the three have to be the same list.
_DETECTOR_ROWS = (
    "responsivity_source",
    "junction_capacitance",
    "dark_current",
    "reverse_bias",
)
_DIODE_PARAGRAPH = "What the on-die diode would fill."


def test_section_2_1_2_asks_the_detector_rows_the_file_emits(small_cfg, pipeline_result):
    """The detector rows, and the claim that no detector pad is drawn, must hold together.

    §2.1.2 names the four diode questions in its table and again in prose, and the contract
    keeps one `null` row for each. Both are read, so a row renamed in the JSON or dropped
    from the doc fails here; the pad wording is checked the same way, against the manifest's
    terminals rather than against the sentence alone.
    """
    manifest = layout_manifest(small_cfg)
    payload = host_interface.build(small_cfg, manifest)
    rows = {row["parameter"]: row for row in payload["tbd"]}
    for name in _DETECTOR_ROWS:
        assert name in rows, f"host_interface.json no longer emits a {name} row"
        assert rows[name]["section"] == "2.1.2", f"{name} is filed under {rows[name]['section']}"
        assert rows[name]["value"] is None

    section = doc_section("### 2.1.2 Detection")
    table = [line for line in section.splitlines() if "Detector device" in line]
    assert len(table) == 1, "§2.1.2 needs exactly one `Detector device` row"
    # `null` is prose in that row; everything else backticked there must be one of the four.
    listed = [name for name in backticked_identifiers(table[0]) if name != "null"]
    assert listed == list(_DETECTOR_ROWS), f"§2.1.2's detector row names {listed}"
    assert "four" in table[0], "the row no longer says how many `null` rows it stands for"

    # The prose paragraph has to name the same set: no stale name, none missing.
    assert _DIODE_PARAGRAPH in section, f"§2.1.2 lost its {_DIODE_PARAGRAPH!r} paragraph"
    paragraph = section.split(_DIODE_PARAGRAPH, 1)[1].split("\n\n", 1)[0]
    named = {name for name in backticked_identifiers(paragraph) if name in rows}
    assert named == set(_DETECTOR_ROWS), f"the diode paragraph names {sorted(named)}"

    # "Drawn" is a claim about the mask, so the manifest is what checks it.
    pads = {terminal["name"] for terminal in manifest["terminals"]}
    detector_pads = sorted(name for name in pads if name.startswith("PD_"))
    assert len(detector_pads) == 2 * small_cfg.N, (
        "the manifest does not hold one detector pad per photodiode"
    )
    for channel in payload["detection"]["channels"]:
        terminal = channel["terminal"]
        assert terminal["name"] in pads, f"{channel['name']} names an undrawn pad"
        assert terminal["name"].startswith("PD_")
    assert "**Drawn**" in section and "None drawn" not in section


#: Affirmative claims about a detector — a subject and the verb that would put it on the die.
#: The guard flags these; it never requires a reason to contain any particular word, so
#: "nothing on the die provides it" and "no diode geometry" both pass.
_AFFIRMATIVE_DETECTOR_CLAIMS = (
    re.compile(
        r"\b(?:diode|photodiode|absorber|detector pad|detector device)\b[^.;]{0,40}?"
        r"\b(?:is|are|was|were)?\s*(?:drawn|present|fabricated|exists?|laid out|built)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:drawn|present|fabricated|laid out|built)\b\s+(?:\w+\s+){0,2}?"
        r"(?:diode|photodiode|absorber|detector pad)\b",
        re.I,
    ),
    re.compile(r"\b(?:reverse|dc)\s+bias\b[^.;]{0,30}?\b(?:applied|set|held|swept)\b", re.I),
)

#: The mirror for the heater rows: the pads are drawn, so a reason may not report them absent.
_MISSING_PAD_CLAIMS = (
    re.compile(r"\bpads?\b[^.;]{0,25}?\b(?:missing|absent|not drawn)\b", re.I),
    re.compile(r"\b(?:no|without)\s+pads?\b", re.I),
)

#: A claim only counts when its clause asserts it. "The absorber is not drawn" is what the
#: file says; without this the subject-verb matcher would read it as the opposite.
_NEGATORS = re.compile(r"\b(?:no|not|never|none|nothing|without|nor|cannot)\b|\w+n't\b", re.I)


def _contradicted_claims(reason: str, patterns: tuple[re.Pattern[str], ...]) -> list[str]:
    """The claims in ``reason`` that are asserted rather than denied."""
    found = []
    for pattern in patterns:
        for match in pattern.finditer(reason):
            clause_start = max(
                reason.rfind(";", 0, match.start()), reason.rfind(". ", 0, match.start())
            )
            if _NEGATORS.search(reason[clause_start + 1 : match.end()]):
                continue
            found.append(match.group(0))
    return found


def test_every_tbd_reason_still_describes_this_file(small_cfg, pipeline_result):
    """A reason is a claim about the build, so only the claims the build contradicts are flagged.

    The wording is the reason's own business — "no diode geometry" and "nothing on the die
    provides it" are equally true. What is checked is that no reason asserts what the payload
    denies: a drawn diode for a channel whose pad is a name only, or missing pads where the
    layout draws them. A quoted number is compared with the value the file carries.
    """
    manifest = layout_manifest(small_cfg)
    payload = host_interface.build(small_cfg, manifest)
    rows = {row["parameter"]: row["reason"] for row in payload["tbd"]}
    detection = payload["detection"]

    # The facts the reasons have to agree with: drawn detector and heater pads.
    pads = {terminal["name"] for terminal in manifest["terminals"]}
    assert len([name for name in pads if name.startswith("PD_")]) == 2 * small_cfg.N
    drawn = [channel["terminal"]["name"] for channel in detection["channels"]]
    assert drawn and all(name in pads for name in drawn)
    assert payload["heater_control"]["channels"] == payload["counts"]["heater_channels"] > 0

    for name in _DETECTOR_ROWS:
        claims = _contradicted_claims(rows[name], _MISSING_PAD_CLAIMS)
        assert not claims, f"{name} reports drawn detector pads as missing {claims}: {rows[name]!r}"

    for name in ("heater_settling", "heater_drive", "heater_bus"):
        claims = _contradicted_claims(rows[name], _MISSING_PAD_CLAIMS)
        assert not claims, f"{name} reports drawn pads as missing {claims}: {rows[name]!r}"

    # A quoted number is a claim about the file: compare it with the value the file carries.
    quoted = re.search(r"([\d.]+) A/W", rows["responsivity_source"])
    assert quoted, f"responsivity_source no longer quotes a responsivity: {rows['responsivity_source']!r}"
    assert float(quoted[1]) == pytest.approx(detection["responsivity_a_per_w"])

    factor = re.search(r"([\d.]+)·symbol_rate", rows["junction_capacitance"])
    assert factor, "junction_capacitance no longer names the factor of symbol_rate it assumes"
    assert float(factor[1]) * detection["adc_rate_gs_s"] == pytest.approx(
        detection["detector_bandwidth_ghz"]
    )


#: Rows whose answer the model does not have, and the phrase §7 uses when it says so. §7 is
#: the doc's own list of what the pipeline deliberately omits, so a reason may lean on it only
#: while the sentence it leans on is still there.
_SECTION_7_BACKING = {
    "pair_skew": r"time-domain behaviour",
    "modulator_bandwidth": r"electro-optic bandwidth",
    "modulator_chirp": r"chirp",
    "tia_transfer": r"TIA transfer function",
    "heater_settling": r"thermal transients",
    "adc_bits": r"ADC quantization",
}

#: Affirmative claims about a modelled capability the pipeline does not have. Like the detector
#: table, these are subject-and-verb shapes, and a clause that denies the claim is not flagged.
_MODEL_ABSENT_CLAIMS = {
    "pair_skew": (
        r"\bskew\b[^.;]{0,40}\b(?:modell?ed|included|applied|calibrated|compensated)\b",
    ),
    "modulator_bandwidth": (
        r"\b(?:rise|settling) time\b[^.;]{0,40}\b(?:is|are)\s+(?:bounded|limited|set)\b",
    ),
    "modulator_chirp": (r"\bchirp\b[^.;]{0,40}\b(?:modell?ed|included|characteri[sz]ed|measured)\b",),
    "tia_transfer": (
        r"\bTIA\b[^.;]{0,40}\d[^.;]{0,20}\b(?:gain|bandwidth|transimpedance|common mode)\b",
        r"\bTIA\b[^.;]{0,60}\b(?:gain|bandwidth|transimpedance|common mode)\b[^.;]{0,20}\d",
    ),
    "adc_bits": (r"\b(?:ADC|converter|quantizer)\b[^.;]{0,40}\b(?:is|are)\s+(?:modell?ed|simulated|included)\b",),
    "dac_bits": (r"\bdac_bits\b[^.;]{0,40}\b(?:is|are|=|set to)\b\s*\d",),
    "electrode_impedance": (
        r"\b(?:transmission line|electrode)\b[^.;]{0,40}\b(?:extracted|de-?embedded|measured|modell?ed)\b",
    ),
    "driver": (r"\bdriver\b[^.;]{0,40}\b(?:is|are)\s+(?:included|provided|shipped|in (?:this|the) repo)\b",),
    "line_separation": (
        r"\bper-line (?:filter|converter)s?\b[^.;]{0,40}\b(?:modell?ed|included|simulated)\b",
    ),
    "heater_settling": (
        r"\bthermal (?:transient|crosstalk)\b[^.;]{0,40}\b(?:modell?ed|included|simulated|accounted)\b",
    ),
}


def test_the_absences_the_reasons_lean_on_are_still_absences(small_cfg, pipeline_result):
    """The §7 rows must not claim a capability the model or the config already denies.

    These reasons answer questions the pipeline does not model, so each rests on something
    real: §7's list of deliberate omissions, the config's field set, or the term the model
    charges instead. The reasons keep their own wording; what is pinned is that no reason
    asserts a modelled skew, TIA transfer function, chirp or thermal transient while §7 says
    there is none, and that the conversion charge it quotes is §7's number.
    """
    manifest = layout_manifest(small_cfg)
    payload = host_interface.build(small_cfg, manifest)
    rows = {row["parameter"]: row["reason"] for row in payload["tbd"]}
    section_7 = doc_section("## 7. What is deliberately absent", one_line=True)

    # The doc side: every one of these is on §7's list of what the pipeline does not model.
    for name, backing in _SECTION_7_BACKING.items():
        assert re.search(backing, section_7, re.I), (
            f"§7 no longer declares {name}'s absence as {backing!r}"
        )

    # The config side: there is no field to model any of them with.
    fields = {field.name for field in dataclasses.fields(small_cfg)}
    assert not [
        name for name in fields if re.search(r"skew|chirp|jitter|dac_bits|transimpedance", name)
    ], f"a new config field now models one of these: {sorted(fields)}"
    assert [name for name in fields if name.startswith("tia_")] == ["tia_noise_pa_sqrt_hz"], (
        "the only TIA term is noise; a gain or transfer function would fill `tia_transfer`"
    )

    # The reason side: no reason claims the model has what §7 and the fields say it has not.
    # Section pointers are stripped first: "(§7)" is a reference, not a quantity.
    for name, patterns in _MODEL_ABSENT_CLAIMS.items():
        reason = re.sub(r"§[\d.]+", "", rows[name])
        claims = _contradicted_claims(reason, tuple(re.compile(p, re.I) for p in patterns))
        assert not claims, f"{name} claims {claims}, which §7 declares absent: {rows[name]!r}"

    # dac_bits quotes the conversion charge the model applies: 0.8 pJ/symbol of the DAC share.
    charged = re.search(r"([\d.]+) pJ/symbol", rows["dac_bits"])
    assert charged, f"dac_bits no longer quotes the conversion charge: {rows['dac_bits']!r}"
    dac_share = re.search(r"([\d.]+) DAC", section_7)
    assert dac_share, "§7 no longer prices the DAC share of electrical_pj_per_symbol"
    assert float(charged[1]) == pytest.approx(float(dac_share[1]))
    assert "electrical_pj_per_symbol" in section_7, (
        "§7 no longer names the combined term the charge is applied to"
    )


#: The subsections whose prose quotes the build's figures next to the JSON rows that carry
#: them. §2.1.5 quotes no figure today — its prose is all section pointers — but it is where
#: a host-side number would be added, so it is guarded before one appears.
#: §2.1.6 quotes no figure — it is row names and answer shapes — and there is no §2.2, so the
#: sections above are the whole of §2.1's prose that carries the build's numbers.
_FIGURE_SECTIONS = (
    "### 2.1.1 MZM drive — 12 differential pairs",
    "### 2.1.2 Detection",
    "### 2.1.3 Trimmer control",
    "### 2.1.5 What this section deliberately leaves open",
)

_FIGURE = re.compile(r"(?<![\w.])[-−+]?\d+(?:\.\d+)?(?![\w.])")
#: The unit a figure is quoted in, keyed by the token that follows it. A unit not listed
#: leaves the number bare (a count or a factor), and is checked against the payload's fields.
_FIGURE_UNITS = {
    "a/w": "A/W",
    "db": "dB",
    "db/hz": "dB/Hz",
    "ghz": "GHz",
    "gs/s": "GS/s",
    "pa/√hz": "pA/√Hz",
    "pj/symbol": "pJ/symbol",
    "mw": "mW",
    "w": "W",
    "%": "%",
    "bit": "bit",
    "µm": "µm",
    "tops/w": "TOPS/W",
    "v": "V",
    "ω": "Ω",
    "mm": "mm",
    "ps": "ps",
}


def _numbers(value: object) -> set[float]:
    """Every number a JSON-shaped value carries, plus the length of every list in it."""
    if value is None or isinstance(value, bool):
        return set()
    if isinstance(value, (int, float)):
        return {float(value)}
    if isinstance(value, dict):
        found: set[float] = set()
        for item in value.values():
            found |= _numbers(item)
        return found
    if isinstance(value, (list, tuple)):
        found = {float(len(value))}
        for item in value:
            found |= _numbers(item)
        return found
    return set()


def _quoted_figures(section: str) -> list[tuple[str, float, int, str | None]]:
    """Every number the section quotes: token, value, decimals and unit (``None`` if bare).

    Section pointers are dropped first: ``§2.1.2`` is a reference, not a figure. The unit is
    the token after the number, so ``18.75 GHz`` is a GHz figure and ``0.75·symbol_rate`` is
    a bare factor. The decimals are what the prose rounds to, so ``0.92 TOPS/W`` is allowed
    to be the model's 0.9159 quoted to two places.
    """
    text = re.sub(r"§[\d.]+", " ", section)
    figures = []
    for match in _FIGURE.finditer(text):
        token = match.group(0).replace("−", "-").replace("+", "")
        rest = text[match.end() : match.end() + 12].lstrip()
        word = re.split(r"[\s|,;)]", rest, maxsplit=1)[0] if rest else ""
        decimals = len(token.partition(".")[2])
        figures.append(
            (token, abs(float(token)), decimals, _FIGURE_UNITS.get(word.lower().lstrip("-")))
        )
    return figures


def _matches_figure(value: float, decimals: int, candidate: float) -> bool:
    """A quoted figure matches when the build value rounds to it at the prose's precision."""
    return abs(value - abs(candidate)) <= 0.5 * 10.0 ** (-decimals) + 1e-12


def _figure_values(
    cfg, payload: dict, report: dict, process, shares: list[float]
) -> tuple[dict[str, list[float]], set[float]]:
    """What the doc's figures may be read from: values per unit, and the bare figures."""
    detection = payload["detection"]
    mzm = payload["mzm_drive"]
    heaters = 2 * cfg.N * cfg.K + 3 * cfg.N
    known = {
        "A/W": [detection["responsivity_a_per_w"]],
        "dB": [detection["cmrr_db"], detection["lo_boost_db"]],
        "dB/Hz": [detection["rin_db_hz"]],
        "GHz": [detection["detector_bandwidth_ghz"]],
        "GS/s": [detection["adc_rate_gs_s"]],
        "pA/√Hz": [detection["tia_noise_pa_sqrt_hz"]],
        "mW": [
            payload["heater_control"]["budget_mw"],
            cfg.laser_mw_per_line,
            mzm["rf_power_mw_per_pair"],
            report["power_w"]["thermal_tuning"] * 1e3,
            cfg.trim_budget_mw * heaters,
        ],
        "W": [
            report["power_w"]["thermal_tuning"],
            report["power_w"]["rf_drive"],
            report["power_w"]["dac_adc"],
            report["power_w"]["laser"],
        ],
        "%": [100.0 * process.tolerance.heater_efficiency, 100.0 * cfg.laser_wpe],
        "bit": [round(report["enob_bits"], 2)],
        "µm": [cfg.ring_radius_um, cfg.mod_length_um, cfg.fiber_pitch, cfg.port_pitch],
        "pJ/symbol": shares,
        "TOPS/W": [report["tops_per_w"]],
        "V": [
            mzm["v_pi_v"],
            mzm["peak_differential_v"],
            mzm["peak_to_peak_v"],
            mzm["slope_at_null_v_per_unit_x"],
            mzm["rms_per_pair_v"],
        ],
        "Ω": [mzm["reference_impedance_ohm"]],
        "mm": [mzm["electrode_length_mm"]],
        "ps": [mzm["symbol_period_ps"]],
    }

    # Dimensions the prose counts with, and the bare figures a payload or the power table holds.
    bare = (
        _numbers(payload)
        | _numbers(report)
        | {
            float(cfg.N),
            float(cfg.K),
            float(2 * cfg.N),
            float(cfg.N * cfg.K),
            float(cfg.N * cfg.K + 3 * cfg.N),
            float(cfg.N * (cfg.K + 2)),
            float(heaters),
            detection["detector_bandwidth_ghz"] / detection["adc_rate_gs_s"],  # the 0.75 factor
            0.0,
            1.0,  # index ranges (`i = 0..N−1`) and layer coordinates
        }
    )
    return known, bare


def _assert_quoted_figures(text: str, known: dict[str, list[float]], bare: set[float], where: str) -> int:
    """Every figure in ``text`` must be a value the build holds in the unit it quotes."""
    quoted = 0
    for token, value, decimals, unit in _quoted_figures(text):
        quoted += 1
        if unit is None:
            # A bare figure is a count or a dimension: 12 ports is not 12.3 rounded, so it
            # has to be a value the payload or the power table holds exactly. Only a figure
            # quoted with a unit gets the prose's rounding, where 0.92 TOPS/W is the model's
            # 0.9159 to two places.
            assert value in bare, (
                f"{where} quotes {token!r}, which no field carries exactly"
            )
            continue
        candidates = [abs(candidate) for candidate in known[unit]]
        assert any(_matches_figure(value, decimals, candidate) for candidate in candidates), (
            f"{where} quotes {token} {unit}, which the build does not hold (it has {sorted(candidates)})"
        )
    return quoted


def test_the_figures_section_2_1_quotes_are_the_builds(small_cfg, cfg, pipeline_result):
    """Every figure §2.1.2, §2.1.3 and §2.1.5 quote has to come from the build.

    A figure is not checked by its row agreeing with itself: the payload, the config and the
    power table are read for the numbers they hold in the unit the prose quotes, so an edit
    that turns 18.75 GHz into 19.75 GHz, or 90 mW into 95 mW, fails here rather than reading
    as plausible. Counts are the golden build's, taken from ``cfg``'s dimensions, because the
    sections describe the 4x3 chip while the test build is 2x2.
    """
    payload = host_interface.build(small_cfg, layout_manifest(small_cfg))
    detection = payload["detection"]
    report = metrics.evaluate(cfg, variation=False)
    process = variation.load_process()

    # The conversion charge is one term in the payload but two shares in the prose. §7 makes
    # the split, so it is read there and the split has to add up to the charge the model applies.
    section_7 = doc_section("## 7. What is deliberately absent", one_line=True)
    shares = [float(value) for value in re.findall(r"([\d.]+)\s+(?:DAC|ADC)\b", section_7)]
    assert len(shares) == 2, f"§7 no longer prices the DAC and ADC shares separately: {shares}"
    assert sum(shares) == pytest.approx(detection["conversion_pj_per_symbol"]), (
        f"§7's shares {shares} do not add up to the conversion charge"
    )

    known, bare = _figure_values(cfg, payload, report, process, shares)
    # `0.75·symbol_rate` is a bare factor, so the exact-match check would let 0.80 through: the
    # payload also holds 0.8 as the DAC share of the conversion charge. The factor is read for
    # what it means instead — the bandwidth the payload reports over the baud rate.
    bandwidth_ratio = detection["detector_bandwidth_ghz"] / cfg.baud_ghz
    quoted = 0
    for heading in _FIGURE_SECTIONS:
        text = doc_section(heading)
        for factor in re.findall(r"([\d.]+)·symbol_rate", text):
            assert float(factor) == pytest.approx(bandwidth_ratio), (
                f"{heading} makes the detector bandwidth {factor}·symbol_rate; the payload's "
                f"{detection['detector_bandwidth_ghz']} GHz over {cfg.baud_ghz} GBd is "
                f"{bandwidth_ratio}"
            )
        if heading.startswith("### 2.1.1"):
            # The electrode's 6/12/18 µm are §5.2's cross-section assumption restated, not
            # values this build computes; the cross-section test below holds them to §5.2.
            text = "\n".join(line for line in text.splitlines() if "GSG" not in line)
        quoted += _assert_quoted_figures(text, known, bare, heading)
    assert quoted >= 20, f"the scanner found only {quoted} figures; the sections moved"


#: §2.1.4's right-hand column is not this build: it is the same analytic model evaluated at a
#: different chip, `N = 16`, `K = 8`, 40 GBd. Its 176 optical ports (128 signal in, 16 LO in,
#: 32 PD out), 128 drive pairs, 16 balanced pairs, 304 heaters, 40 G symbols/s and 5.19 TOPS/W
#: are **estimates from a configuration this repository does not build** — no payload, power
#: table or layout can confirm them. They are declared here so the guard separates them from
#: the build's numbers: a figure in that column must be one of these, and these may not be
#: quoted where the build is the subject.
_SECTION_2_1_4 = "### 2.1.4 Counts the host has to cover"
_NEXT_POINT_ESTIMATES = frozenset({16.0, 8.0, 40.0, 176.0, 128.0, 32.0, 304.0, 5.19})


def test_the_figures_section_2_1_4_quotes_say_which_chip_they_describe(small_cfg, cfg, pipeline_result):
    """§2.1.4's left column and its prose are this build's; its right column is an estimate.

    The build figures (24 ports, 12 drive pairs, 4 pairs, 36 heaters, 25 GBd, 0.92 TOPS/W,
    0.735 W of RF drive, 0.60 W of conversion, 1.2 W wall-plug) are checked against the golden
    power table and dimensions, so an edit to any of them fails. The next-point column is
    checked the other way round: every figure there must be a declared estimate, which is
    what stops an estimate being read as a build fact or a build fact drifting into the
    estimate column.
    """
    payload = host_interface.build(small_cfg, layout_manifest(small_cfg))
    detection = payload["detection"]
    report = metrics.evaluate(cfg, variation=False)
    process = variation.load_process()

    section_7 = doc_section("## 7. What is deliberately absent", one_line=True)
    shares = [float(value) for value in re.findall(r"([\d.]+)\s+(?:DAC|ADC)\b", section_7)]
    known, bare = _figure_values(cfg, payload, report, process, shares)

    section = doc_section(_SECTION_2_1_4)
    table = [line for line in section.splitlines() if line.startswith("|")]
    cells = [[part.strip() for part in row.strip().strip("|").split("|")] for row in table]
    cells = [row for row in cells if len(row) >= 3]
    assert len(cells) >= 6, f"§2.1.4's table lost rows: {len(cells)}"
    assert "Model's next point" in cells[0][2] and "This build" in cells[0][1], (
        f"§2.1.4 no longer labels which column is the estimate: {cells[0]}"
    )

    prose = "\n".join(line for line in section.splitlines() if not line.startswith("|"))
    build_column = "\n".join(row[1] for row in cells)
    quoted = _assert_quoted_figures(
        build_column + "\n" + prose, known, bare, "§2.1.4's build column"
    )
    assert quoted >= 16, f"§2.1.4's build figures shrank to {quoted}; the table moved"

    for row in cells:
        for token, value, _decimals, _unit in _quoted_figures(row[2]):
            assert value in _NEXT_POINT_ESTIMATES, (
                f"§2.1.4's next-point column quotes {token}, which is not one of the declared "
                "estimates and not a figure of this build: name it in _NEXT_POINT_ESTIMATES "
                "and say there that it is an estimate, or move it to the build column"
            )


_PORT_TABLE = "## 2. Port table (chip level, `P = 24`)"


def test_the_port_table_counts_pitch_and_stack_are_the_configs(cfg):
    """The port table's sourceable figures have to be the config's.

    Checked here: the heading's `P`, the four row counts (`N·K` once, `N` three times), the
    127 µm pitch wherever it appears (reference planes and the lane-pitch formula), and the
    800 nm / 0.800 / 0.300 / 0.050 / 0.300 µm stack.

    Not checked here, and not checkable from a test: `lane_pitch = 631 µm`,
    `hybrid_x = 11 749.0 µm`, the port coordinates `(0, −819.5)`, `(11 679.0, −952.5)`,
    `(11 819.0, −940.5)`, `(11 819.0, −952.5)`, the ±70 and ±6 µm plane offsets, and the
    "18 blocks / 20 routes" line. Those are read from `artifacts/layout_manifest.json`,
    which is gitignored, so no test can compare them with a build — only a run of
    `pta layout` produces them. What this test does hold is the doc's pointer to that file,
    so a reader is still told where the unchecked numbers come from.
    """
    section = doc_section(_PORT_TABLE)

    ports = cfg.N * cfg.K + 3 * cfg.N
    # The section states P twice: in its heading and in the checked-against line. Both have to
    # be the config's count, which is why this reads every occurrence rather than the first.
    stated = [int(value) for value in re.findall(r"\bP = (\d+)", section)]
    assert stated, "§2 no longer states the chip's port count"
    assert set(stated) == {ports}, (
        f"§2 says P = {sorted(set(stated))}; the config's ports are {ports} "
        f"({cfg.N}·{cfg.K} signal in, {cfg.N} LO in, {2 * cfg.N} PD out)"
    )
    assert len(stated) == 2, f"§2 states P {len(stated)} times; the heading and the check line"

    signal = [int(value) for value in re.findall(r"`N·K = (\d+)`", section)]
    assert signal and set(signal) == {cfg.N * cfg.K}, (
        f"§2's signal-port row says {signal}; the config has N·K = {cfg.N * cfg.K}"
    )
    single = [int(value) for value in re.findall(r"`N = (\d+)`", section)]
    assert len(single) == 3 and set(single) == {cfg.N}, (
        f"§2's LO and PD rows say {single}; the config has N = {cfg.N} on each"
    )

    pitches = {float(value) for value in re.findall(r"·([\d.]+)", section)}
    assert pitches == {float(cfg.fiber_pitch)}, (
        f"§2 puts the ports on a {sorted(pitches)} µm pitch; fiber_pitch is {cfg.fiber_pitch}"
    )

    stack = re.search(
        r"width = ([\d.]+) µm`,\s*SiN core ([\d.]+) µm thick, ([\d.]+) µm gap to the "
        r"([\d.]+) µm bonded TFLN slab",
        section,
    )
    assert stack is not None, "§2 no longer states the port cross-section"
    quoted = [float(value) for value in stack.groups()]
    expected = [cfg.wg_width, cfg.t_sin, cfg.t_gap, cfg.t_tfln]
    assert quoted == expected, (
        f"§2 quotes the waveguide/core/gap/slab as {quoted} µm; the config says {expected}"
    )
    nm = re.search(r"(\d+) nm SiN strip", section)
    assert nm is not None and float(nm.group(1)) == cfg.wg_width * 1e3, (
        f"§2 calls the strip {nm and nm.group(1)} nm wide; wg_width is {cfg.wg_width} µm"
    )

    assert "layout_manifest.json → floorplan_um" in section, (
        "§2 no longer says where its manifest-only figures (lane_pitch 631 µm, hybrid_x, the "
        "port planes, block and route counts) come from"
    )


def test_the_mzm_electrode_cross_section_matches_section_5_2(small_cfg, pipeline_result):
    """The manifest comes from ``pipeline_result``; the payload needs one to build."""
    """§2.1.1's electrode line repeats §5.2's assumption, so the µm figures must agree.

    The GSG widths are a model input declared once, in §5.2; nothing in the payload or the
    config holds them, so the guard cannot check them against the build. What it can hold is
    the repetition: an edit to the cross-section in one section has to reach the other. The
    length on the same line is the build's, so it is checked against the payload.
    """
    section = doc_section("### 2.1.1 MZM drive — 12 differential pairs")
    line = next((ln for ln in section.splitlines() if "GSG" in ln), None)
    assert line is not None, "§2.1.1 no longer states the electrode cross-section"
    quoted = sorted(value for _t, value, _d, unit in _quoted_figures(line) if unit == "µm")

    payload = host_interface.build(small_cfg, layout_manifest(small_cfg))
    length = [value for _t, value, _d, unit in _quoted_figures(line) if unit == "mm"]
    assert length == [payload["mzm_drive"]["electrode_length_mm"]], (
        f"§2.1.1 quotes the electrode as {length} mm; the build's is "
        f"{payload['mzm_drive']['electrode_length_mm']} mm"
    )

    section_5_2 = doc_section("### 5.2 TFLN MZM (`MZM_L{i}_C{k}`) — status `analytic`")
    row = next((ln for ln in section_5_2.splitlines() if ln.startswith("| GSG electrode")), None)
    assert row is not None, "§5.2 lost its GSG electrode row"
    declared = sorted(float(token) for token in _FIGURE.findall(re.sub(r"§[\d.]+", " ", row)))

    assert quoted == declared, (
        f"§2.1.1 quotes {quoted} µm for the electrode; §5.2 declares {declared}"
    )


_SECTION_5_7 = "### 5.7 Link and receiver (model boundary, not a photonic block)"
_SECTION_8 = "## 8. Validation anchors"
_PARAMETER_ROW = re.compile(
    r"^\|\s*`(?P<name>[a-z_0-9]+)`\s*\|\s*(?P<value>[^|]*?)\s*\|\s*(?P<unit>[^|]*?)\s*\|\s*$",
    re.M,
)


def _row_number(cell: str) -> float:
    """The first number a table cell quotes, with the prose's minus sign accepted."""
    match = re.search(r"[−-]?\d+(?:\.\d+)?", cell)
    assert match is not None, f"the cell quotes no number: {cell!r}"
    return float(match.group(0).replace("−", "-"))


def test_the_figures_section_5_7_quotes_are_the_link_parameters(cfg, small_cfg, pipeline_result):
    """§5.7's table is the link model's parameter set, so each row is the field that holds it.

    §5.7 is the model boundary rather than a photonic block, so it is checked row by row
    against `configs/pta.yaml` and the payload's `detection` block instead of being scanned
    for plausible numbers. The two figures that are not fields are checked by what they
    produce: `(SNR_dB − 1.76)/6.02` has to turn the report's SNR into the report's ENOB, and
    `0.75·symbol_rate` has to be the bandwidth the payload reports over the baud rate.

    Every figure in this section has a config or payload field behind it, so the guard covers
    the table completely: unlike §2 and §8, nothing here is read from the gitignored manifest.
    """
    section = doc_section(_SECTION_5_7)
    detection = host_interface.build(small_cfg, layout_manifest(small_cfg))["detection"]
    sources = {
        "laser_mw_per_line": (cfg.laser_mw_per_line, "mW"),
        "laser_wpe": (cfg.laser_wpe, "—"),
        "lo_boost_db": (detection["lo_boost_db"], "dB"),
        "responsivity": (detection["responsivity_a_per_w"], "A/W"),
        "tia_noise_pa_sqrt_hz": (cfg.tia_noise_pa_sqrt_hz, "pA/√Hz"),
        "rin_db_hz": (cfg.rin_db_hz, "dB/Hz"),
        "cmrr_db": (detection["cmrr_db"], "dB"),
        "electrical_pj_per_symbol": (detection["conversion_pj_per_symbol"], "pJ/symbol"),
        "baud_ghz": (cfg.baud_ghz, "GBd"),
        "temperature_k": (cfg.temperature_k, "K"),
        "trim_budget_mw": (cfg.trim_budget_mw, "mW"),
    }

    rows = {match.group("name"): match for match in _PARAMETER_ROW.finditer(section)}
    assert set(rows) == set(sources), (
        f"§5.7's rows are {sorted(rows)}; this test knows {sorted(sources)}"
    )
    for name, (expected, unit) in sources.items():
        row = rows[name]
        assert _row_number(row.group("value")) == pytest.approx(expected), (
            f"§5.7 quotes `{name}` as {row.group('value')!r}; the build holds {expected}"
        )
        assert row.group("unit") == unit, (
            f"§5.7 reports `{name}` in {row.group('unit')!r}; the build holds it in {unit!r}"
        )

    # The conversion charge is quoted with the split it is made of, and the trimmers with the
    # count that pays for them, so both are read rather than restated.
    electrical = rows["electrical_pj_per_symbol"].group("value")
    shares = [float(value) for value in re.findall(r"([\d.]+)\s*(?:DAC|ADC)", electrical)]
    assert len(shares) == 2, f"§5.7 no longer splits the conversion charge: {electrical!r}"
    assert sum(shares) == pytest.approx(_row_number(electrical)), (
        f"§5.7's DAC and ADC shares {shares} do not add up to the charge it quotes"
    )
    trimmers = rows["trim_budget_mw"].group("value")
    count = re.search(r"=\s*(\d+)", trimmers)
    heaters = 2 * cfg.N * cfg.K + 3 * cfg.N
    assert count is not None and int(count.group(1)) == heaters, (
        f"§5.7 counts {count and count.group(1)} heaters; 2NK + 3N is {heaters}"
    )

    report = metrics.evaluate(cfg, variation=False)
    formula = re.search(r"ENOB = \(SNR_dB\s*[−-]\s*([\d.]+)\)\s*/\s*([\d.]+)", section)
    assert formula is not None, "§5.7 no longer states the ENOB formula"
    enob = (report["snr_db"] - float(formula.group(1))) / float(formula.group(2))
    assert enob == pytest.approx(report["enob_bits"], abs=0.005), (
        f"§5.7's formula ({formula.group(1)} and {formula.group(2)}) gives {enob:.4f} bits "
        f"from the report's SNR; the report holds {report['enob_bits']:.4f}"
    )

    factor = re.search(r"([\d.]+)·symbol_rate", section)
    assert factor is not None, "§5.7 no longer states the detector bandwidth factor"
    bandwidth = detection["detector_bandwidth_ghz"] / cfg.baud_ghz
    assert float(factor.group(1)) == pytest.approx(bandwidth), (
        f"§5.7 makes the detector bandwidth {factor.group(1)}·symbol_rate; the payload's "
        f"{detection['detector_bandwidth_ghz']} GHz over {cfg.baud_ghz} GBd is {bandwidth}"
    )


def test_the_figures_section_8_quotes_are_the_reports(cfg):
    """§8's anchors are the pipeline's own outputs, so each value is read from what it names.

    Recomputed here: ENOB and TOPS/W from `metrics.evaluate`, the passivity norm from
    `core.physics_report` against the `alpha_scale` the doc states by construction, the
    reciprocity tolerance, `n_g` from `variation.N_GROUP`, and the 10 % MVM default from
    `verify.verify_mvm`'s own signature.

    Not checked here, and not checkable in this repository: the signed-MVM worst line
    (`0.51 %`, `0.07 / 0.11 / 0.51`) and the `2 %` gate — those are in the golden
    `verification.json`, which is gitignored, and reproducing them means a full 4x3 pipeline
    run the suite does not make — and the `20 µm` the phase slope is fitted over, which is the
    source-to-monitor distance of a loaded Tidy3D simulation. This test holds the doc to still
    naming those figures, so removing or editing one has to be deliberate.
    """
    section = doc_section(_SECTION_8)
    report = metrics.evaluate(cfg, variation=False)
    physics = core.physics_report(core.build_core(cfg))

    rows: dict[str, list[str]] = {}
    for line in section.splitlines():
        if not line.startswith("|") or line.startswith("|---"):
            continue
        cells = [cell.strip() for cell in line.replace("\\|", "/").split("|")[1:-1]]
        if cells:
            rows[cells[0]] = cells[1:]

    def anchor(prefix: str) -> list[str]:
        for name, cells in rows.items():
            if name.startswith(prefix):
                return cells
        raise AssertionError(f"§8 has no {prefix!r} anchor")

    enob = anchor("ENOB")
    assert _row_number(enob[0]) == pytest.approx(round(report["enob_bits"], 2)), (
        f"§8 anchors ENOB at {enob[0]!r}; the report holds {report['enob_bits']:.4f} bits"
    )
    tops = anchor("TOPS/W")
    assert _row_number(tops[0]) == pytest.approx(round(report["tops_per_w"], 2)), (
        f"§8 anchors TOPS/W at {tops[0]!r}; the report holds {report['tops_per_w']:.6f}"
    )

    passivity = anchor("Passivity")
    assert _row_number(passivity[0]) == pytest.approx(cfg.alpha_scale), (
        f"§8 anchors passivity at {passivity[0]!r}; alpha_scale is {cfg.alpha_scale}"
    )
    worst_norm = max(line["max_singular_value"] for line in physics["lines"])
    assert worst_norm <= cfg.alpha_scale + 1e-9, (
        f"the core's largest singular value is {worst_norm:.6f}, above the "
        f"{cfg.alpha_scale} §8 anchors passivity at"
    )

    reciprocity = anchor("Reciprocity")
    tolerance = re.search(r"([\d.]+e-?\d+)", reciprocity[1])
    assert tolerance is not None, f"§8 gives reciprocity no tolerance: {reciprocity[1]!r}"
    assert _row_number(reciprocity[0]) == 0.0, (
        f"§8 anchors reciprocity at {reciprocity[0]!r}, which is not the ideal it claims"
    )
    worst_error = max(line["reciprocity_error"] for line in physics["lines"])
    assert worst_error < float(tolerance.group(1)), (
        f"the core's reciprocity error is {worst_error:.3e}, over §8's {tolerance.group(1)}"
    )

    slope = anchor("Phase slope")
    quoted_ng = re.search(r"n_g = ([\d.]+)", slope[0])
    assert quoted_ng is not None, f"§8 quotes no group index: {slope[0]!r}"
    assert float(quoted_ng.group(1)) == pytest.approx(variation.N_GROUP), (
        f"§8 quotes n_g = {quoted_ng.group(1)}; the process card's N_GROUP is "
        f"{variation.N_GROUP}"
    )

    mvm = anchor("Signed MVM")
    default = inspect.signature(verify.verify_mvm).parameters["pass_threshold"].default
    quoted_default = re.search(r"([\d.]+)\s*%\s*default", mvm[1])
    assert quoted_default is not None, f"§8 quotes no default MVM threshold: {mvm[1]!r}"
    assert float(quoted_default.group(1)) == pytest.approx(100.0 * default), (
        f"§8 makes the default MVM threshold {quoted_default.group(1)} %; "
        f"`verify.verify_mvm` defaults to {100.0 * default} %"
    )

    # Declared, not checked: everything here needs a run or a simulation this suite does not
    # make, so the guard is that the figure is still there to be found and explained.
    unchecked = {
        "0.51": "the signed-MVM worst line is the golden `verification.json`, which is gitignored",
        "0.07": "the per-line MVM errors are the golden `verification.json`, which is gitignored",
        "0.11": "the per-line MVM errors are the golden `verification.json`, which is gitignored",
        "2 %": "the 2 % gate is a review policy, not a constant in this repository",
        "20 µm": "the fit window is the source-to-monitor distance of a loaded Tidy3D simulation",
    }
    for figure, why in unchecked.items():
        assert figure in section, (
            f"§8 no longer quotes {figure!r}; {why}, so this test cannot tell whether a new "
            "value is right — check it against a run before changing it"
        )


_SECTION_10 = "## 10. Change rules"
_SECTION_5 = "## 5. Per-block parameter set and evaluation points"

#: §5 names some things that are not `AcceleratorConfig` fields, and some words that are not
#: parameters at all. Both lists are asserted to still be in §5, so a name cannot quietly move
#: from one bucket to the other; a parameter renamed in the config fails here and in the two
#: tests below. Declared rather than derived, because nothing in the config records that
#: `cmrr_db` is a payload field or that `pta_mzm` is a module.
_SECTION_5_NOT_CONFIG = {
    "n_eff": "§5.1 derives the phase index from n_sin and n_tfln_o",
    "cmrr_db": "the payload's detection block, not a config parameter",
    "electrical_pj_per_symbol": "a LinkParameters field, not a config parameter",
}
_SECTION_5_VOCABULARY = {
    "status",
    "core_backend",
    "analytic",
    "em_verified",
    "unverified",
    "unknown",
    "tidy3d",
    "meep",
    "fdtd",
    "pta_mzm",
    "model_scope",
    "baseline",
}

#: A unit in a parameter's name, longest suffix first, as §10's second rule asks for. §5's table
#: is read against this: a row whose field has the unit in its name must report that unit.
_UNIT_IN_NAME = (
    ("_pa_sqrt_hz", "pA/√Hz"),
    ("_db_cm", "dB/cm"),
    ("_db_hz", "dB/Hz"),
    ("_ghz", "GBd"),
    ("_um", "µm"),
    ("_nm", "nm"),
    ("_mm", "mm"),
    ("_mw", "mW"),
    ("_db", "dB"),
    ("_k", "K"),
)

#: §10's third rule protects these eight port names. The pattern is what the modules' source has
#: to still match: `IN_{i}` as an f-string, and the chip-side names plainly, since `verify`
#: reads them with a `COMB_` prefix. §10 says `verify.verify_mvm` and `smodels` both hard-code
#: them; only `smodels` names all eight — `verify` names the four chip-side ones — so each name
#: is held to at least one of the two, and this table's docstring is the record of which.
_PROTECTED_PORTS = {
    "IN_i": (r'(?<![A-Z_])IN_\{', "smodels"),
    "OUT_i": (r'(?<![A-Z_])OUT_\{', "smodels"),
    "CH_IN_k": (r'CH_IN_\{', "smodels"),
    "BUS_OUT": (r"BUS_OUT", "smodels"),
    "SIG_IN": (r"SIG_IN", "smodels|verify"),
    "LO_IN": (r"LO_IN", "smodels|verify"),
    "PD_POS": (r"PD_POS", "smodels|verify"),
    "PD_NEG": (r"PD_NEG", "smodels|verify"),
}


def test_the_change_rules_port_rule_is_the_stored_ports_array(small_cfg, pipeline_result):
    """§10 says the filename, the `ports` array and `verify.chip_s_matrix` are one chain.

    Checked here: the artifact §10 names is the one `ARTIFACTS` writes, the small build's own
    file carries exactly `N·K + 3N` ports and a `(K, P, P)` matrix, and `chip_s_matrix` keys
    every element by those names and by nothing else — so a port added to the array re-keys
    the matrix without a second table. §2's port table has to use the same families, which is
    what makes "update §2 in the same commit" a thing a reader can see: every port in the
    artifact belongs to one of §2's rows, and every row is used.

    Not checked here: that the golden `P = 24` is the length of the shipped
    `artifacts/chip_smatrix.npz`. That file is gitignored, so this test builds its own with
    `pipeline_result` (a 2x2 chip, 10 ports) and holds the rule, not the golden number; §2's
    `P` is checked against the config's `N·K + 3N` in the port-table test above.
    """
    section = doc_section(_SECTION_10)
    assert f"`{ARTIFACTS['chip_npz']}`" in section, (
        f"§10 names an artifact the config does not write; `ARTIFACTS['chip_npz']` is "
        f"{ARTIFACTS['chip_npz']!r}"
    )
    assert "`ports` array is the authority" in section, (
        "§10 no longer says which of the two, names or array, wins"
    )
    assert "`verify.chip_s_matrix`" in section, (
        "§10 no longer names the function that keys the matrix by the array"
    )

    npz = Path(small_cfg.artifacts_dir) / ARTIFACTS["chip_npz"]
    assert npz.exists(), f"the pipeline wrote no {npz.name}"
    stored = np.load(npz)
    ports = [str(name) for name in stored["ports"]]
    matrix = np.asarray(stored["s_matrix"], dtype=complex)

    expected = small_cfg.N * small_cfg.K + 3 * small_cfg.N
    assert len(ports) == expected, (
        f"{npz.name} holds {len(ports)} ports; N·K + 3N is {expected}"
    )
    assert matrix.shape == (len(small_cfg.wavelengths_um), len(ports), len(ports)), (
        f"{npz.name} stores {matrix.shape}; a `(K, P, P)` matrix for {len(ports)} ports and "
        f"K = {len(small_cfg.wavelengths_um)} is {(len(small_cfg.wavelengths_um), len(ports), len(ports))}"
    )

    keyed = verify.chip_s_matrix(ports, matrix)
    assert len(keyed) == len(ports) ** 2, (
        f"`verify.chip_s_matrix` keyed {len(keyed)} elements; {len(ports)} ports make "
        f"{len(ports) ** 2}"
    )
    assert {source for source, _target in keyed} == {f"{name}@0" for name in ports}, (
        "`verify.chip_s_matrix` invented a port name the array does not hold"
    )
    assert {target for _source, target in keyed} == {f"{name}@0" for name in ports}, (
        "`verify.chip_s_matrix` keys outputs the array does not hold"
    )

    table = doc_section(_PORT_TABLE)
    families = set(re.findall(r"`(COMB_[A-Z_]+|PD_[A-Z_]+)\{", table))
    assert families, "§2's port table no longer names the chip ports"
    for port in ports:
        matched = [family for family in families if port.startswith(family)]
        assert len(matched) == 1, (
            f"{npz.name} holds {port!r}, which matches {matched} of §2's rows {sorted(families)}"
        )
    used = {family for port in ports for family in families if port.startswith(family)}
    assert used == families, (
        f"§2 lists ports this build does not make: {sorted(families - used)}"
    )


def test_the_change_rules_protected_port_names_are_still_hard_coded():
    """§10's eight protected names have to be the eight the modules still spell out.

    The list is read from the doc, not restated, and each name is looked for in the source of
    the module that hard-codes it, so renaming a port in `smodels` or `verify` fails here
    rather than only in a test that grades the solve. `smodels` names all eight; `verify`
    names `SIG_IN`, `LO_IN`, `PD_POS` and `PD_NEG` (with a `COMB_` prefix on the first two),
    which is why each name is held to the module(s) that own it — §10's "both hard-code them"
    is true of the set, not of every name in it.

    Not checked: whether the list is complete. `smodels` also `f"LO_OUT_{i}"`, which §10 does
    not protect, so an omission here is invisible to a test; only a name that the doc lists
    and the code drops fails.
    """
    section = doc_section(_SECTION_10)
    # The names are mixed case and carry placeholders, so they are read as plain backticked
    # spans rather than as the lower-case identifiers `backticked_identifiers` keeps.
    listed = set(backticked(section)) & set(_PROTECTED_PORTS)
    assert listed == set(_PROTECTED_PORTS), (
        f"§10 protects {sorted(listed)}; the rename check knows {sorted(_PROTECTED_PORTS)}"
    )

    sources = {"smodels": module_source(smodels), "verify": module_source(verify)}
    for name, (pattern, owners) in _PROTECTED_PORTS.items():
        found = [owner for owner in sources if owner in owners and re.search(pattern, sources[owner])]
        assert found, (
            f"§10 protects {name!r} because {owners} hard-code it, but no such literal is left "
            f"in {sorted(owners)}; renaming a port is a change to this rule"
        )


def test_the_change_rules_parameter_rule_is_the_config_and_section_5(cfg):
    """§10's second rule: a parameter lives in `AcceleratorConfig` and in §5, not in a doc alone.

    Checked here: `configs/pta.yaml` and the dataclass have the same keys, so a field added
    with a default and no YAML line (or a YAML key with no field) fails; every parameter §5
    names is a field of `AcceleratorConfig`, with the non-config names declared; and
    every §5 row whose field carries its unit in its name reports that unit, which is how the
    table's `Unit` column is held to the field it documents rather than to itself.

    Not checked here: that a new field reached §5 at all. §5 quotes several values without
    naming their field (`stub_landing_max_um` is "stub landing limit 6.0 analytic / 0.6
    ingested", `dl_opt` is "`dl_opt` (pixel)"), so presence cannot be tested; and the
    unit-in-name half of the rule is only partly true of the shipped config — `wg_width`,
    `v_pi_l`, `port_pitch`, `laser_mw_per_line`, `responsivity`, `ring_q`, `alpha_scale` and
    `laser_wpe` state their unit in §5's `Unit` column without one in the name. Those rows are
    skipped rather than asserted, so the guard covers the parameters that do follow the
    convention and is silent on the ones that do not.
    """
    fields_ = {field.name for field in dataclasses.fields(AcceleratorConfig)}
    yaml_keys = set(yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {})
    assert yaml_keys == fields_, (
        f"`configs/pta.yaml` and `AcceleratorConfig` disagree: missing from the YAML "
        f"{sorted(fields_ - yaml_keys)}, not fields {sorted(yaml_keys - fields_)}"
    )

    rules = doc_section(_SECTION_10)
    assert "`AcceleratorConfig`" in rules and "§5" in rules, (
        "§10 no longer sends a new parameter to `AcceleratorConfig` and §5"
    )

    section = doc_section(_SECTION_5)
    named = set(backticked_identifiers(section))
    unknown = named - fields_ - set(_SECTION_5_NOT_CONFIG) - _SECTION_5_VOCABULARY
    assert not unknown, (
        f"§5 names {sorted(unknown)}, which is neither an `AcceleratorConfig` field nor a "
        "declared derived value: a parameter was renamed in one place and not the other"
    )

    # The declared names are asserted present, so the allowlist cannot hide a section rewrite:
    # if §5 stops deriving `n_eff` or stops naming the status vocabulary, this fails too.
    for name, reason in _SECTION_5_NOT_CONFIG.items():
        assert name in named, f"§5 no longer names `{name}`, the {reason}"
    for name in _SECTION_5_VOCABULARY:
        assert name in named, f"§5 no longer uses `{name}`"

    parameters = named & fields_
    assert len(parameters) >= 15, (
        f"only {len(parameters)} config fields are left in §5; the section moved or was gutted"
    )
    units = {
        match.group("name"): match.group("unit")
        for match in _PARAMETER_ROW.finditer(section)
        if match.group("name") in fields_
    }
    for name, unit in units.items():
        expected = next((value for suffix, value in _UNIT_IN_NAME if name.endswith(suffix)), None)
        if expected is None:
            continue
        assert unit == expected, (
            f"§5 reports `{name}` in {unit!r}; the unit is in the field's name, so the row "
            f"should say {expected!r}"
        )


#: §5.1-5.6's rows that restate a value the config holds, with the string the config writes at
#: that row's own precision. Only the first figure of a cell is compared, because a row may
#: explain its number after an ``=``: `n_eff` is half the sum of the two indices it names. The
#: three §5.2 rows beyond the list this guard was written for -- `mod_length_mm`,
#: `mod_insertion_db`, `taper_loss_db` -- are here too, because leaving them out would make the
#: coverage arbitrary. Rows that state a derived figure, or pack several fields into one cell
#: without naming any, are in `_SECTION_5_DERIVED` below.
_SECTION_5_VALUES = (
    ("`wg_width`", lambda cfg: f"{cfg.wg_width:.3f}"),
    ("`n_eff`", lambda cfg: f"{(cfg.n_sin + cfg.n_tfln_o) / 2:.4f}"),
    ("`waveguide_loss_db_cm`", lambda cfg: f"{cfg.waveguide_loss_db_cm:.2f}"),
    ("`v_pi_l`", lambda cfg: f"{cfg.v_pi_l:.1f}"),
    ("`mod_length_mm`", lambda cfg: f"{cfg.mod_length_mm:.1f}"),
    ("`mod_insertion_db`", lambda cfg: f"{cfg.mod_insertion_db:.2f}"),
    ("`taper_loss_db`", lambda cfg: f"{cfg.taper_loss_db:.2f}"),
    ("`ring_radius_um`", lambda cfg: f"{cfg.ring_radius_um:.1f}"),
    ("`ring_q`", lambda cfg: f"{cfg.ring_q:,.0f}".replace(",", " ")),
    ("`mux_loss_db`", lambda cfg: f"{cfg.mux_loss_db:.2f}"),
    ("`hybrid_excess_db`", lambda cfg: f"{cfg.hybrid_excess_db:.2f}"),
    ("`design_lx × design_ly`", lambda cfg: f"{cfg.design_lx:.1f} × {cfg.design_ly:.1f}"),
    ("`dl_opt`", lambda cfg: f"{cfg.dl_opt:.3f}"),
    ("`port_pitch`", lambda cfg: f"{cfg.port_pitch:.1f}"),
    ("`port_edge_margin_um`", lambda cfg: f"{cfg.port_edge_margin_um:.1f}"),
    ("`stub_len`", lambda cfg: f"{cfg.stub_len:.1f}"),
    ("`core_loss_db`", lambda cfg: f"{cfg.core_loss_db:.2f}"),
    ("`alpha_scale`", lambda cfg: f"{cfg.alpha_scale:.2f}"),
)


def _comb_centre_nm(cfg) -> float:
    """The middle comb line in nm: the λ_c §5.3's FWHM row divides by Q."""
    return cfg.wavelengths_um[len(cfg.wavelengths_um) // 2] * 1e3


#: The §5 rows that state a figure computed from config fields rather than a field's own value,
#: or that pack several fields into one cell without naming any. Each entry reads the figure out
#: of its cell, so the connective is pinned with it: `V_π` and the ring-bus gap put theirs after
#: an ``=``, FWHM after an ``≈``, and the last three state a shaped sentence. `V_π` keeps the
#: bold the doc gives it, so dropping the emphasis fails rather than passing on the number.
_SECTION_5_DERIVED = (
    (
        "`V_π`",
        lambda cfg: f"**{cfg.v_pi_l / cfg.mod_length_mm * 10:.1f}**",
        lambda cell: cell.split(" = ", 1)[0].strip(),
    ),
    (
        "FWHM",
        lambda cfg: f"{_comb_centre_nm(cfg) / cfg.ring_q:.4f}",
        lambda cell: cell.rsplit(" ≈ ", 1)[-1].strip(),
    ),
    (
        "ring–bus gap",
        lambda cfg: f"{cfg.drc_min_gap + 0.05:.3f}",
        lambda cell: cell.rsplit(" = ", 1)[-1].strip(),
    ),
    (
        "grid",
        lambda cfg: (
            f"{round(cfg.design_lx / cfg.dl_opt)} × {round(cfg.design_ly / cfg.dl_opt)}"
        ),
        lambda cell: cell.strip(),
    ),
    (
        "stub landing limit",
        lambda cfg: (
            f"{cfg.stub_landing_max_um:.1f} analytic / "
            f"{cfg.stub_landing_em_max_um:.1f} ingested"
        ),
        lambda cell: cell.strip(),
    ),
    (
        "port pad",
        lambda cfg: (
            f"{cfg.port_pad_depth_um:.2f} deep, {cfg.port_pad_margin_um:.2f} margin"
        ),
        lambda cell: cell.strip(),
    ),
)


def _section_5_row(section: str, marker: str) -> list[str]:
    """The §5 table row whose first cell starts with ``marker``, as its cells."""
    for line in section.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells and cells[0].startswith(marker):
            return cells
    raise AssertionError(f"§5 has no row whose first cell starts with {marker!r}")


def test_the_figures_section_5_quotes_are_the_configs(cfg):
    """§5 restates the config's own numbers, and only their names and units were read.

    The section is the contract a replacement model is built against, and it opens by saying
    the code wins if the two disagree -- but §10's rule test checks only that the names exist
    and that a field carrying its unit in its name reports it. A changed `ring_q`,
    `alpha_scale` or `wg_width` left the tables quoting the old numbers with every test green.

    Checked here: the config-backed rows of §5.1-5.6 hold the figures this config gives, at the
    precision each row states, including the two indices `n_eff` is derived from in its own
    row; the figures §5 computes rather than reads (`V_π` from `v_pi_l` and `mod_length_mm`,
    FWHM from the centre line and `ring_q`, the ring-bus gap from `drc_min_gap`, the 450 × 3100
    grid from the design region and `dl_opt`, and the stub-landing and port-pad rows that pack
    two fields each); and the row list cannot shrink, so a rewrite that drops one fails here.

    Not checked here: §5.1's route lengths (`path.length()`), or whether the physics is
    right. §5.5's phase error and port coordinates are in
    `test_the_compact_models_core_ports_and_phase_error_are_the_models` below, and the
    heater, slab and port geometry §5.1-§5.6 quote is in
    `test_the_compact_models_block_geometry_is_what_the_layout_draws`.
    """
    section = doc_section(_SECTION_5)
    rows = len(_SECTION_5_VALUES) + len(_SECTION_5_DERIVED)
    assert rows >= 23, f"the §5 row list shrank to {rows}; the section moved"
    for marker, expected in _SECTION_5_VALUES:
        figure = expected(cfg)
        quoted = _section_5_row(section, marker)[1].split(" = ")[0].strip()
        assert quoted == figure, (
            f"§5 quotes {marker} as {quoted!r}; the config holds {figure!r}, so the "
            "replacement-model contract is describing a chip this tree no longer builds"
        )
    for marker, expected, quoted_from_cell in _SECTION_5_DERIVED:
        figure = expected(cfg)
        cell = _section_5_row(section, marker)[1]
        assert quoted_from_cell(cell) == figure, (
            f"§5's {marker} row states {cell!r}, which does not give {figure!r} for this "
            "config; a derived figure moved without the table"
        )

    # `n_eff` is stated as the mean of the two indices, so both are quoted in that row: an edit
    # that moved one and not the other has to fail here, not only in the mean.
    phase = _section_5_row(section, "`n_eff`")[1]
    for name, value in (("n_sin", cfg.n_sin), ("n_tfln_o", cfg.n_tfln_o)):
        assert f"`{name}` {value:.3f}" in phase, (
            f"§5's `n_eff` row no longer derives the phase index from {name} = {value:.3f}: "
            f"{phase!r}"
        )


#: §5.5's two figures the config guard above skips: the per-element phase error is a kwarg
#: default in `core.build_core`, and the port coordinates are the arithmetic of `design_lx`,
#: `stub_len` and `port_pitch` written out. Neither is a field, so neither was read anywhere.
_COMPACT_5_5 = "### 5.5 Freeform core"


def test_the_compact_models_core_ports_and_phase_error_are_the_models(cfg):
    """§5.5 puts a number on the core's two assumptions and shows where its ports land.

    `±0.06 rad` is `core.build_core`'s `phase_error_rad` default -- the residual mismatch a
    replacement model is told to carry -- and the port sentence spells out the design region,
    stub and pitch that put `IN_*` at `−10.5` and the four lanes on a 4 µm ladder. The §5 guard
    beside this one reads config-backed rows, so a moved default or a resized design region
    would leave the contract describing an aperture this tree does not build.

    Checked here: the phase error against the signature's default, and the three figures the
    port sentence derives -- the x extent, the lane formula and the four y coordinates.

    Not checked here: the phase error's uniformity (the model draws from a uniform
    distribution, but the doc's word for it is prose), the rows the config guard already holds,
    or whether the core is any good.
    """
    section = doc_section(_COMPACT_5_5)
    default = inspect.signature(core.build_core).parameters["phase_error_rad"].default
    cell = _section_5_row(section, "analytic phase error")[1]
    assert _row_number(cell) == pytest.approx(default), (
        f"§5.5 quotes the analytic phase error as {cell!r}; `core.build_core` defaults to "
        f"{default} rad"
    )

    prose = doc_section(_COMPACT_5_5, one_line=True)
    extent = cfg.design_lx / 2 + cfg.stub_len
    assert f"x = −({cfg.design_lx / 2:g} + {cfg.stub_len:g}) = −{extent:g}" in prose, (
        f"§5.5's port sentence no longer derives x from the {cfg.design_lx:g} µm design region "
        f"and the {cfg.stub_len:g} µm stub, which put it at −{extent:g} µm"
    )
    assert f"`+{extent:g}`" in prose, f"§5.5 no longer lands OUT_* at +{extent:g} µm"
    ladder = ", ".join(
        f"{'+' if value > 0 else '−'}{abs(value):g}"
        for value in ((index - (cfg.N - 1) / 2) * cfg.port_pitch for index in range(cfg.N))
    )
    assert f"y = (i − {(cfg.N - 1) / 2:g})·{cfg.port_pitch:.1f}" in prose, (
        f"§5.5's port sentence no longer derives y from a {cfg.port_pitch:g} µm pitch"
    )
    assert f"= `{ladder}`" in prose, (
        f"§5.5 lands the {cfg.N} lanes on {ladder!r}; the sentence no longer says so"
    )


#: §5.1-§5.6's geometry rows are literals inside `blocks`: a splitter slab is a local in
#: `tfln_mzm`, a heater size a tuple beside `homodyne_hybrid`. No config field carries them,
#: so the config guard above cannot read them and the drawn shape is the only statement of
#: what the rows are talking about.
_COMPACT_5_1 = "### 5.1 Waveguide route"
_COMPACT_5_2 = "### 5.2 TFLN MZM"
_COMPACT_5_3 = "### 5.3 Ring WDM mux"
_COMPACT_5_4 = "### 5.4 180° hybrid"
_COMPACT_5_6 = "### 5.6 LO splitter"


def _drawn_boxes(component, cfg, layer_name: str, tmp_path) -> list[tuple[float, ...]]:
    """The bounding boxes one layer's shapes occupy in a block, in cell coordinates.

    The block is built fresh and written out, so what is measured is the polygon the layout
    would emit rather than a second copy of the number the doc states.
    """
    path = tmp_path / f"{component.name}.gds"
    component.write_gds(str(path))
    top = gdstk.read_gds(str(path)).top_level()[0]
    layer, datatype = cfg.layer(layer_name)
    boxes = []
    for polygon in top.get_polygons(layer=layer, datatype=datatype, depth=None):
        points = np.asarray(polygon.points, dtype=float)
        boxes.append(
            (points[:, 0].min(), points[:, 0].max(), points[:, 1].min(), points[:, 1].max())
        )
    return boxes


def test_the_compact_models_block_geometry_is_what_the_layout_draws(cfg, tmp_path):
    """§5 sizes each block it models; those sizes are literals in the blocks, not fields.

    Every geometry row in §5.1-§5.6 -- the route trimmer, the MZM's arm spacing, splitter
    slab, tapers and GSG traces, the mux's ring heater and drop pitch, the hybrid's port
    pitch, span and LO heater, and the standalone splitter's leaf pitch and length -- is
    written into `blocks` as a local or a tuple. The config guard beside this one reads
    config fields, so resizing a slab or moving a port left the contract describing a chip
    this tree does not draw.

    Checked here: eleven figures, each measured off the built component and compared with the
    row or sentence that quotes it, at the precision the doc states. Both length figures are
    port spans, as §5.4's row spells out: a component is placed by its ports, so the tapers
    at each end count toward its length.

    Not checked here: §5.1's route lengths, or whether the geometry works optically. §5.3's
    drop-path phase is not a drawn dimension, so the test below reads it out of the model.
    """
    pdk.install(cfg)
    freqs = cfg.freqs_hz

    # -- §5.1: the trimmer every route carries on its straight lead-in ---------------------
    # A 300 um route is long enough to hit the lead-in cap, so the heater is drawn at its
    # widest: 80 % of the capped lead-in, centred on it.
    route = blocks.s_connector(cfg, "ROUTE_GEOMETRY", 300.0, 0.0, freqs)
    [(route_x0, route_x1, route_y0, route_y1)] = _drawn_boxes(route, cfg, "heater", tmp_path)
    # The trimmer is centred on the lead-in it covers, so its centre doubled is the lead-in.
    lead_in = route_x0 + route_x1
    share = (route_x1 - route_x0) / lead_in
    cell = _section_5_row(doc_section(_COMPACT_5_1), "heater")[1]
    expected = (
        f"{route_y1 - route_y0:g} µm wide TiN over {share * 100:.0f} % of the "
        f"{lead_in:g} µm lead-in"
    )
    assert cell == expected, f"§5.1's heater row says {cell!r}; the drawn trimmer is {expected!r}"

    # -- §5.2: the MZM's splitter, its arm spacing and its electrodes ----------------------
    transfer = smodels.mzm_transfer(cfg, np.full(cfg.K, cfg.v_pi), freqs)
    mzm = blocks.tfln_mzm(cfg, "MZM_GEOMETRY", transfer, freqs)
    mzm_core = _drawn_boxes(mzm, cfg, "sin_core", tmp_path)
    # The two slabs are the only shapes wider than the 20 um tapers and taller than the 3 um
    # the tapers open to.
    slabs = sorted(box for box in mzm_core if box[1] - box[0] > 25.0 and box[3] - box[2] > 5.0)
    assert len(slabs) == 2, f"the MZM should draw a splitter and a combiner slab: {slabs}"
    slab_long = slabs[0][1] - slabs[0][0]
    slab_wide = slabs[0][3] - slabs[0][2]
    taper = slabs[0][0] - min(box[0] for box in mzm_core)
    section = doc_section(_COMPACT_5_2)
    cell = _section_5_row(section, "splitter slab")[1]
    expected = f"{slab_wide:.1f} wide × {slab_long:.1f} long, {taper:.0f} µm tapers"
    assert cell == expected, (
        f"§5.2's splitter-slab row says {cell!r}; the drawn slab is {expected!r}"
    )

    arms = [box for box in mzm_core if box[3] - box[2] == pytest.approx(cfg.wg_width)]
    assert len(arms) == 2, f"the MZM draws two arms: {arms}"
    arm_centres = [0.5 * (box[2] + box[3]) for box in arms]
    arm_offset = 0.5 * (max(arm_centres) - min(arm_centres))
    cell = _section_5_row(section, "arm separation / 2")[1]
    assert cell == f"{arm_offset:.1f}", (
        f"§5.2 puts the arm separation at {cell!r} µm; the drawn arms sit ±{arm_offset:g} µm"
    )

    metal = _drawn_boxes(mzm, cfg, "rf_metal", tmp_path)
    signal_box = min(metal, key=lambda box: abs(box[2] + box[3]))
    grounds = [box for box in metal if box is not signal_box]
    signal = signal_box[3] - signal_box[2]
    ground = grounds[0][3] - grounds[0][2]
    assert len(grounds) == 2, f"the MZM should draw two ground traces: {grounds}"
    assert [box[3] - box[2] for box in grounds] == pytest.approx([ground, ground]), (
        f"the two ground traces should be one width: {grounds}"
    )
    ground_offset = abs(0.5 * (grounds[0][2] + grounds[0][3]))
    cell = _section_5_row(section, "GSG electrode")[1]
    expected = f"{signal:.1f} signal, {ground:.1f} grounds at ±{ground_offset:.1f}"
    assert cell == expected, f"§5.2's GSG row says {cell!r}; the drawn traces are {expected!r}"

    # -- §5.3: the mux's ring trimmer and the pitch its drop ports land on ----------------
    mux = blocks.wdm_mux(cfg, "MUX_GEOMETRY", freqs)
    mux_heaters = _drawn_boxes(mux, cfg, "heater", tmp_path)
    assert len(mux_heaters) == cfg.K, f"one heater per ring: {mux_heaters}"
    heater_wide = mux_heaters[0][1] - mux_heaters[0][0]
    heater_tall = mux_heaters[0][3] - mux_heaters[0][2]
    assert [box[1] - box[0] for box in mux_heaters] == pytest.approx([heater_wide] * cfg.K), (
        f"the ring heaters should be one width: {mux_heaters}"
    )
    assert [box[3] - box[2] for box in mux_heaters] == pytest.approx([heater_tall] * cfg.K), (
        f"the ring heaters should be one height: {mux_heaters}"
    )
    section = doc_section(_COMPACT_5_3)
    cell = _section_5_row(section, "heater")[1]
    expected = f"{heater_wide:.1f} × {heater_tall:.1f} µm TiN per ring"
    assert cell == expected, f"§5.3's heater row says {cell!r}; the drawn heater is {expected!r}"

    drop_y = sorted(
        port.center[1] for name, port in mux.ports.items() if name.startswith("CH_IN_")
    )
    drop_pitch = float(np.diff(drop_y).mean())
    cell = _section_5_row(section, "drop port pitch")[1]
    assert _row_number(cell) == pytest.approx(drop_pitch), (
        f"§5.3 puts the drop port pitch at {cell!r} µm; the ports land {drop_pitch:g} µm apart"
    )

    # -- §5.4: the hybrid's ports and its LO-arm trimmer ----------------------------------
    hybrid = blocks.homodyne_hybrid(cfg, "HYBRID_GEOMETRY", freqs)
    hybrid_pitch = abs(hybrid.ports["SIG_IN"].center[1] - hybrid.ports["LO_IN"].center[1])
    hybrid_span = hybrid.ports["PD_POS"].center[0] - hybrid.ports["SIG_IN"].center[0]
    (lo_heater,) = _drawn_boxes(hybrid, cfg, "heater", tmp_path)
    lo_wide = lo_heater[1] - lo_heater[0]
    lo_tall = lo_heater[3] - lo_heater[2]
    section = doc_section(_COMPACT_5_4)
    cell = _section_5_row(section, "port pitch")[1]
    assert cell == f"{hybrid_pitch:.1f}", (
        f"§5.4 puts the hybrid port pitch at {cell!r} µm; the ports are {hybrid_pitch:g} µm apart"
    )
    cell = _section_5_row(section, "length (port to port)")[1]
    assert cell == f"{hybrid_span:.1f}", (
        f"§5.4 puts the hybrid at {cell!r} µm long; its ports span {hybrid_span:g} µm"
    )
    cell = _section_5_row(section, "LO-arm heater")[1]
    expected = f"{lo_wide:.1f} × {lo_tall:.1f} µm"
    assert cell == expected, (
        f"§5.4's LO-arm heater says {cell!r}; the drawn trimmer is {expected!r}"
    )

    # -- §5.6: the standalone splitter's leaf pitch and its length ------------------------
    splitter = blocks.lo_splitter(cfg, "LO_SPLITTER_GEOMETRY", cfg.N, freqs)
    leaves = sorted(
        port.center[1] for name, port in splitter.ports.items() if name.startswith("LO_OUT_")
    )
    assert len(leaves) == cfg.N, f"one leaf per hybrid: {leaves}"
    leaf_pitch = float(np.diff(leaves).mean())
    # The length is the port span, the same quantity §5.4's hybrid row quotes: the 20 um input
    # taper, the 120 um star and the 20 um leaf tapers, so 160 um in all. Measuring only to
    # the star's near face would leave out the input taper and quote 140 um.
    splitter_len = max(port.center[0] for port in splitter.ports.values()) - min(
        port.center[0] for port in splitter.ports.values()
    )
    star = max(_drawn_boxes(splitter, cfg, "sin_core", tmp_path), key=lambda box: box[3] - box[2])
    prose = doc_section(_COMPACT_5_6, one_line=True)
    expected = f"`{leaf_pitch:g} µm` leaf pitch, `{splitter_len:g} µm` long port to port"
    assert expected in prose, (
        f"§5.6 no longer describes the splitter as {expected!r}; its ports span "
        f"{splitter_len:g} µm, the star is {star[1] - star[0]:g} × {star[3] - star[2]:g} µm "
        f"and the leaves are {leaf_pitch:g} µm apart"
    )


def test_the_compact_models_mux_drop_path_is_the_models_phase(cfg):
    """§5.3 quotes a ``40.0 µm`` drop path; `mux_model` must apply exactly that length.

    The row is a phase length, not a dimension the layout draws: `blocks.wdm_mux` emits an
    s-bend whose horizontal run is also 40 µm, but `mux_model` multiplies its own literal
    `exp(2πj·n_eff·L/λ)` into every channel, so the two 40s could drift apart unseen.

    Checked here: `L` read back out of the model's own elements. At a channel centre the
    ring's Lorentzian is real, so the element's phase at that frequency is only the
    propagation term; the phase difference between two adjacent centres gives `L` without
    naming the literal. A wrapped angle carries only ±π, which folds a longer path onto a
    shorter one once `L` passes `1/(2·n_eff·Δ(1/λ))` -- 114 µm on this 5 nm comb -- so the
    quoted value is checked to sit under half of that, where the recovery is the real path.
    Both adjacent pairs must recover the same `L`, and the row must quote it to 1e-3 µm.

    Not checked here: whether 40 µm is the right drop length for the ring, or the 0.60 dB
    loss the row above charges.
    """
    assert cfg.K >= 2, "the drop-path phase needs two comb lines to difference"
    centres = np.asarray(cfg.wavelengths_um, dtype=float)
    model = smodels.mux_model(cfg, cfg.freqs_hz)
    flat = np.asarray(model.s_array)

    first, second = 1.0 / centres[0], 1.0 / centres[1]
    alias = 1.0 / abs(2.0 * cfg.n_eff * (first - second))
    cell = _section_5_row(doc_section(_COMPACT_5_3), "drop path (phase)")[1]
    quoted = _row_number(cell)
    assert quoted < 0.5 * alias, (
        f"§5.3 puts the drop path at {cell!r} µm, past half the {alias:.1f} µm where a "
        f"{cfg.K}-line comb's phase difference folds; the recovery would be ambiguous"
    )

    lengths, deltas = [], []
    for k in range(cfg.K - 1):
        z0 = flat[model.keys[(f"CH_IN_{k}@0", "BUS_OUT@0")]][k]
        z1 = flat[model.keys[(f"CH_IN_{k + 1}@0", "BUS_OUT@0")]][k + 1]
        delta = float(np.angle(z1 * np.conj(z0)))
        deltas.append(delta)
        inverse = 1.0 / centres[k + 1] - 1.0 / centres[k]
        lengths.append(delta / (2.0 * np.pi * cfg.n_eff * inverse))
    assert all(abs(delta) < np.pi for delta in deltas), (
        f"a phase difference reached ±π, where the recovery folds: {deltas}"
    )

    found = " and ".join(f"{length:.3f}" for length in lengths)
    assert lengths == pytest.approx([quoted] * len(lengths), abs=1e-3), (
        f"§5.3 says the drop path is {cell!r} µm; the model's phase says {found} µm"
    )


def test_the_change_rules_sign_rule_points_at_the_anchor_it_moves():
    """§10's last rule sends a sign change to §8's MVM anchor; that anchor has to be there.

    Checked here: §10 still names §8 and the MVM error, and §8 still carries the signed-MVM
    row the rule would move. Not checked, and not checkable from a test: the rule itself —
    re-running the suite and restating the anchor — and the figures it would move. The
    recorded error is in the gitignored `verification.json` (`0.51 %`, `0.07 / 0.11 / 0.51`,
    the 2 % gate), which needs a full 4x3 run to reproduce; the §8 test declares the same
    three and takes §10 at its word that they are what a sign change invalidates.
    """
    section = doc_section(_SECTION_10)
    assert "§8" in section and "MVM" in section, (
        "§10 no longer sends a sign-convention change to §8's MVM anchor"
    )
    anchors = doc_section(_SECTION_8)
    assert re.search(r"^\|\s*Signed MVM", anchors, re.M), (
        "§10 points a sign change at §8's signed-MVM anchor, and §8 no longer has that row"
    )


@pytest.mark.parametrize(
    ("sentence", "patterns", "expected"),
    [
        # An affirmative claim is what these tables exist to catch.
        ("a drawn photodiode sets C_j", _AFFIRMATIVE_DETECTOR_CLAIMS, ["drawn photodiode"]),
        # Denied before the claim or inside it, the sentence says what the file says.
        ("no photodiode is drawn; the pad is a name only", _AFFIRMATIVE_DETECTOR_CLAIMS, []),
        ("the absorber is not drawn", _AFFIRMATIVE_DETECTOR_CLAIMS, []),
        ("the pads are not missing, they are drawn", _MISSING_PAD_CLAIMS, []),
        # Quoting the claim does not turn it into something the reason is reporting.
        (
            "`diode is drawn` is the sentence this row must not contain",
            _AFFIRMATIVE_DETECTOR_CLAIMS,
            ["diode is drawn"],
        ),
        ("the pads are missing", _MISSING_PAD_CLAIMS, ["pads are missing"]),
        (
            "skew is modelled per pair",
            tuple(re.compile(p, re.I) for p in _MODEL_ABSENT_CLAIMS["pair_skew"]),
            ["skew is modelled"],
        ),
    ],
)


def test_contradicted_claims_reads_assertion_not_vocabulary(sentence, patterns, expected):
    """The claim tables are only as good as the matcher under them, so the matcher is tested.

    The reasons in the file are all truthful today, which means a pattern that stopped matching
    — or a negator that stopped skipping — would show up as nothing at all. These sentences pin
    both directions on text written for the purpose.
    """
    assert _contradicted_claims(sentence, patterns) == expected


def test_export_writes_the_file_and_the_cli_reads_it_back(small_cfg, pipeline_result, capsys):
    path = host_interface.export(small_cfg)
    assert path == small_cfg.path("host_interface")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema"] == host_interface.SCHEMA
    assert payload["provenance"]["manifest"] == str(small_cfg.path("layout"))
    assert path.read_text(encoding="utf-8").count("\r\n") == 0

    path.unlink()
    # The CLI reads the default config, so it needs the same shape as the manifest in
    # this directory: the 2x2 build the fixture solved, not the 4x4 golden one.
    assert main(
        [
            "host-interface",
            "--set",
            "N=2",
            "--set",
            "wavelengths_um=[1.55,1.56]",
            "--out",
            str(small_cfg.artifacts_dir),
        ]
    ) == 0
    output = capsys.readouterr().out
    assert "host interface" in output
    assert f"{payload['counts']['mzm_pairs']} MZM pairs" in output
    assert json.loads(path.read_text(encoding="utf-8"))["counts"] == payload["counts"]


def test_missing_manifest_names_the_command_that_writes_it(small_cfg, tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["host-interface", "--out", str(empty)]) == 1
    assert "run `pta layout` or `pta all` first" in capsys.readouterr().err
