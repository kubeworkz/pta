from __future__ import annotations

import json
import math
import re
from dataclasses import fields

import pytest

from conftest import backticked_identifiers, doc_section
from pta import cpo, metrics, variation
from pta.cli import main
from pta.config import ARTIFACTS, AcceleratorConfig

_SECTION_2_2 = "## 2.2 The co-packaged link to the host GPU"


def _doc_row(section: str, label: str) -> str:
    """The Value cell of a two-column table row, by its label."""
    match = re.search(rf"^\|\s*{re.escape(label)}\s*\|\s*(?P<value>[^|]+?)\s*\|", section, re.M)
    assert match, f"§2.2 has no {label!r} row"
    return match.group("value")


def _port_names(cfg) -> list[str]:
    names = [f"COMB_SIG_IN_{i}_{k}" for i in range(cfg.N) for k in range(cfg.K)]
    names += [f"COMB_LO_IN_{i}" for i in range(cfg.N)]
    names += [name for i in range(cfg.N) for name in (f"PD_POS_{i}", f"PD_NEG_{i}")]
    return names


def _manifest(cfg) -> dict:
    """A manifest carrying just the ports, which is all the link plan reads from one."""
    return {"ports": {name: {"center": [0.0, 0.0]} for name in _port_names(cfg)}}


def test_the_plan_covers_every_optical_port_of_the_contract(cfg):
    payload = cpo.build(cfg)

    names = [lane["port"] for lane in payload["lanes"]["tx"]]
    names += [lane["port"] for lane in payload["lanes"]["lo"]]
    names += [name for pair in payload["lanes"]["rx"] for name in pair["ports"]]

    assert len(names) == len(set(names)) == 24
    assert names == _port_names(cfg)
    # COMB_SIG_IN feeds the modulator's optical input: the lane carries CW comb, and the
    # operand never crosses this link.
    assert {lane["block_port"] for lane in payload["lanes"]["tx"]} == {
        f"MZM_L{i}_C{k}.OPT_IN" for i in range(cfg.N) for k in range(cfg.K)
    }
    assert "MZM" in payload["partition"]["carries"]
    assert payload["counts"] == {
        "N": cfg.N,
        "K": cfg.K,
        "tx_lanes": cfg.N * cfg.K,
        "lo_lanes": cfg.N,
        "rx_pairs": cfg.N,
        "optical_ports": len(_port_names(cfg)),
        "signal_bitrate_gb_s": pytest.approx(cfg.N * cfg.K * cfg.baud_ghz),
    }


def test_each_segment_is_the_configured_loss_and_nothing_else(cfg):
    """The budget must be read from the config, not restated as a constant in the module."""
    budget = cpo.build(cfg)["budget"]

    for segment in budget["segments"]:
        assert segment["loss_db"] == pytest.approx(getattr(cfg, segment["config_key"]))
        assert segment["source"] == "assumption"

    assert budget["one_way_loss_db"] == pytest.approx(
        cfg.cpo_tx_coupling_db + cfg.cpo_package_path_db + cfg.cpo_rx_coupling_db
    )
    assert budget["package_transmission"] == pytest.approx(
        10.0 ** (-budget["one_way_loss_db"] / 10.0)
    )
    assert budget["power_at_signal_port_dbm"] == pytest.approx(
        10.0 * math.log10(cfg.laser_mw_per_line * budget["package_transmission"])
    )


def test_the_link_costs_less_than_its_own_db_while_the_received_lo_sets_the_noise(cfg):
    """The signal and the received LO fall together, so the shot and RIN noise fall with
    them and the path costs less SNR than its dB — but only while that noise dominates."""
    payload = cpo.build(cfg)
    loss_db = payload["budget"]["one_way_loss_db"]

    assert 0.0 < payload["receiver"]["snr_cost_db"] < loss_db
    assert payload["receiver"]["enob_with_link_bits"] < payload["receiver"]["enob_on_chip_bits"]


def test_a_weak_laser_makes_the_same_path_cost_more_than_its_db(cfg):
    """The other regime: at a low launch power the TIA's fixed floor dominates, the signal
    and the LO still both fall while it does not, so the cost passes the path's dB and
    tends to twice it. The bound in the section above is conditional, and this pins it."""
    weak = cfg.with_overrides(laser_mw_per_line=0.05)
    payload = cpo.build(weak)
    loss_db = payload["budget"]["one_way_loss_db"]

    assert payload["receiver"]["snr_cost_db"] > loss_db
    assert payload["receiver"]["snr_cost_db"] <= 2.0 * loss_db + 1e-9


def test_more_laser_per_line_buys_the_loss_back(cfg):
    payload = cpo.build(cfg)
    recovery = payload["recovery"]

    assert recovery["laser_boost_db"] == pytest.approx(payload["budget"]["one_way_loss_db"])
    assert recovery["enob_bits"] >= payload["receiver"]["enob_with_link_bits"]
    assert recovery["enob_bits"] == pytest.approx(
        payload["receiver"]["enob_on_chip_bits"], abs=0.05
    )
    assert recovery["power_w_total"] > recovery["power_w_on_chip"]


def test_the_package_stays_out_of_the_golden_metrics(cfg):
    """`pta all` describes the chip alone: the link model must not leak into metrics.json."""
    assert cfg.cpo_one_way_loss_db > 0.0
    assert metrics.link_parameters(cfg).cpo_link_loss_db == 0.0

    golden = metrics.evaluate(cfg, variation=False)
    assert golden["receiver"]["package_transmission"] == 1.0
    assert golden["snr_db"] == pytest.approx(47.98, abs=0.02)


def test_a_manifest_missing_a_contract_port_is_refused(cfg):
    manifest = {"ports": {name: {} for name in _port_names(cfg) if name != "COMB_SIG_IN_1_2"}}

    with pytest.raises(cpo.CpoLinkError, match="COMB_SIG_IN_1_2"):
        cpo.build(cfg, manifest)


def test_the_plan_is_built_without_a_manifest_and_says_the_names_were_not_checked(cfg, tmp_path):
    destination = cpo.export(cfg, manifest_path=tmp_path / "absent.json", out_path=tmp_path / "cpo.json")

    payload = json.loads(destination.read_text(encoding="utf-8"))
    assert payload["schema"] == "pta-cpo-link/1"
    assert payload["provenance"]["ports_verified"] is False


def test_export_checks_the_ports_when_a_manifest_is_given(cfg, tmp_path):
    manifest = tmp_path / "layout_manifest.json"
    manifest.write_text(json.dumps(_manifest(cfg)), encoding="utf-8")

    destination = cpo.export(cfg, manifest_path=manifest, out_path=tmp_path / "cpo.json")

    payload = json.loads(destination.read_text(encoding="utf-8"))
    assert payload["provenance"]["ports_verified"] is True
    assert {row["parameter"] for row in payload["tbd"]} == {
        "detector_location",
        "host_light_source",
        "heater_efficiency",
        "connector",
        "package_thermal",
    }


def test_the_trim_reach_is_the_budget_divided_by_the_shift_and_the_trim_power(cfg):
    thermal = cpo.build(cfg)["thermal"]

    expected = cfg.trim_budget_mw / (thermal["mw_per_nm"] * thermal["shift_pm_per_k"] / 1e3)
    assert thermal["reach_k"] == pytest.approx(expected)
    assert thermal["trim_mw_at_operating"] == pytest.approx(
        thermal["rise_over_nominal_k"]
        * thermal["shift_pm_per_k"]
        / 1e3
        * thermal["mw_per_nm"]
    )
    assert thermal["trim_mw_at_operating"] > 0.0
    assert thermal["trim_mw_at_operating_reason"] is None
    assert thermal["headroom"] == pytest.approx(
        thermal["reach_k"] / thermal["rise_over_nominal_k"]
    )
    # The derated reach is the same ceiling divided by the named heater divisor, nothing else.
    divisor = cfg.heater_mw_per_pi_design / thermal["heater_mw_per_pi_model"]
    assert thermal["heater_efficiency_divisor"] == pytest.approx(divisor)
    assert thermal["reach_k_derated"] == pytest.approx(thermal["reach_k"] / divisor)
    assert thermal["headroom_derated"] == pytest.approx(
        thermal["reach_k_derated"] / thermal["rise_over_nominal_k"]
    )
    # A real heater cannot reach further than the assumed one.
    assert thermal["reach_k_derated"] < thermal["reach_k"]
    # The trim is single-valued only while the reach stays inside one FSR, and both are in
    # the payload so a doc can cite the report instead of a comment on the radius.
    assert thermal["ring_fsr_nm"] == pytest.approx(variation.fsr_nm(cfg))
    assert thermal["reach_fraction_of_fsr"] == pytest.approx(
        thermal["reach_nm"] / thermal["ring_fsr_nm"]
    )
    assert thermal["reach_fraction_of_fsr"] < 1.0, "the reach must stay single-valued"


def test_a_hotter_operating_point_costs_trim_power_without_moving_the_ceiling(cfg):
    cool = cpo.build(cfg.with_overrides(optics_temperature_c=30.0))["thermal"]
    hot = cpo.build(cfg)["thermal"]

    assert hot["rise_over_nominal_k"] > cool["rise_over_nominal_k"]
    assert hot["trim_mw_at_operating"] > cool["trim_mw_at_operating"]
    assert hot["headroom"] < cool["headroom"]
    # The ceiling is a property of the process and the budget, not of where it sits.
    assert hot["reach_k"] == pytest.approx(cool["reach_k"])


def test_a_cold_operating_point_has_no_headroom_to_state(cfg):
    """At or below the nominal point there is no rise to cover, so headroom is null -- not a
    division by a negative rise, and not a number the artifact claims."""
    cold = cpo.build(cfg.with_overrides(optics_temperature_c=20.0))["thermal"]
    warm = cpo.build(cfg)["thermal"]

    assert cold["rise_over_nominal_k"] < 0.0
    assert cold["headroom"] is None
    assert cold["headroom_derated"] is None
    # Cooling is not something a heater provides: null with a reason, not a negative power.
    assert cold["trim_mw_at_operating"] is None
    assert "cooling" in cold["trim_mw_at_operating_reason"]
    # The ceiling is still a property of the process and the budget, so it does not vanish.
    assert cold["reach_k"] == pytest.approx(warm["reach_k"])
    assert cold["reach_k_derated"] == pytest.approx(warm["reach_k_derated"])


def test_the_cli_prints_n_a_for_a_null_headroom(tmp_path, capsys):
    """`pta cpo --set optics_temperature_c=20` used to raise on formatting a null."""
    assert main(["cpo", "--set", "optics_temperature_c=20", "--out", str(tmp_path)]) == 0

    printed = capsys.readouterr().out
    assert "n/a" in printed
    assert "mux trim" in printed


def test_the_section_2_2_thermal_figures_are_the_ones_the_model_computes(cfg):
    """§2.2's heat table is what the CLI prints, so the doc is held to the model."""
    section = doc_section(_SECTION_2_2)
    thermal = cpo.build(cfg)["thermal"]

    assert _doc_row(section, "Optics operating point") == (
        f"{thermal['operating_temperature_c']:.1f} °C"
    )
    assert _doc_row(section, "Shift of a mux resonance") == (
        f"{thermal['shift_pm_per_k']:.1f} pm/K = {thermal['linewidths_per_k']:.2f} linewidth/K"
    )
    assert _doc_row(section, "Trim power to hold a ring") == f"{thermal['mw_per_nm']:.3f} mW/nm"
    assert _doc_row(section, "Trim budget per ring") == f"{thermal['budget_mw']:.1f} mW"
    assert _doc_row(section, "Reach at that budget") == f"{thermal['reach_k']:.0f} K"
    assert _doc_row(section, "Design heater, per ring") == (
        f"{thermal['heater_mw_per_pi_design']:.1f} mW/π"
    )
    assert _doc_row(section, "Reach at the design heater") == (
        f"{thermal['reach_k_derated']:.1f} K (÷ {thermal['heater_efficiency_divisor']:.1f})"
    )


def test_the_doc_quotes_the_fsr_and_reach_fraction_the_artifact_cites(cfg):
    """The integration artifact quotes `thermal.ring_fsr_nm` and `reach_fraction_of_fsr`.

    Those two figures have no home in the artifact that anything can reparse, so §2.2 states
    them and this holds the document to `variation.fsr_nm` and the payload field, the way the
    rest of the heat table is held to `cpo.build`. A doc that quotes an FSR the arithmetic
    does not give fails here instead of in a reader's head.
    """
    section = doc_section(_SECTION_2_2)
    thermal = cpo.build(cfg)["thermal"]

    assert _doc_row(section, "FSR of a mux ring") == f"{variation.fsr_nm(cfg):.1f} nm"
    assert _doc_row(section, "Trim reach as a fraction of the FSR") == (
        f"{thermal['reach_fraction_of_fsr']:.2f}"
    )
    # The pointers the artifact relies on stay in the doc, and the payload carries them.
    for quoted in ("`variation.fsr_nm`", "`ring_fsr_nm`", "`reach_fraction_of_fsr`"):
        assert quoted in section
    assert thermal["ring_fsr_nm"] == pytest.approx(variation.fsr_nm(cfg))


def test_the_interface_cost_the_integration_artifact_quotes_is_the_models(cfg):
    """The artifact's §2 numbers, pinned to the payload they were read from.

    It claims 0.735 + 0.600 = 1.335 W at 51 % of 2.62 W and 4.45 pJ/bit, 3.3 dB one-way,
    2.80 dB of SNR at 4 mW/line and 8.55 mW/line to restore it. Each is asserted here rather
    than left to the range checks the physics tests use, because the artifact quotes the point
    values and a doc that drifts is not caught by a bound.
    """
    payload = cpo.build(cfg)
    m = metrics.evaluate(cfg, variation=False)

    interface = m["power_w"]["rf_drive"] + m["power_w"]["dac_adc"]
    assert interface == pytest.approx(1.335, abs=1e-3)
    assert interface / m["power_w"]["total"] == pytest.approx(0.509, abs=1e-3)
    bitrate_gb_s = 300.0  # 12 lanes x 25 GBd, the artifact's "25 GBd each"
    assert interface / (bitrate_gb_s * 1e9) * 1e12 == pytest.approx(4.45, abs=0.01)

    assert payload["budget"]["one_way_loss_db"] == pytest.approx(3.3)
    assert payload["receiver"]["snr_cost_db"] == pytest.approx(2.80, abs=0.01)
    assert payload["receiver"]["enob_with_link_bits"] == pytest.approx(7.21, abs=0.005)
    assert payload["recovery"]["laser_mw_per_line"] == pytest.approx(8.55, abs=0.01)


def test_the_link_section_documents_the_segments_and_the_artifact(cfg):
    """§2.2 is a third boundary and has to name the keys and file the model really uses."""
    section = doc_section(_SECTION_2_2)

    for segment in cpo.build(cfg)["budget"]["segments"]:
        assert f"`{segment['config_key']}`" in section

    known = {item.name for item in fields(AcceleratorConfig)}
    keys = [name for name in backticked_identifiers(section) if name.startswith("cpo_")]
    assert keys and set(keys) <= known
    assert f"artifacts/{ARTIFACTS['cpo_link']}" in section
