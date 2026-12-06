from __future__ import annotations

import json
import math
from dataclasses import fields

import pytest

from conftest import backticked_identifiers, doc_section
from pta import cpo, metrics
from pta.config import ARTIFACTS, AcceleratorConfig

_SECTION_2_2 = "## 2.2 The co-packaged link to the host GPU"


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
        "connector",
        "package_thermal",
    }


def test_the_link_section_documents_the_segments_and_the_artifact(cfg):
    """§2.2 is a third boundary and has to name the keys and file the model really uses."""
    section = doc_section(_SECTION_2_2)

    for segment in cpo.build(cfg)["budget"]["segments"]:
        assert f"`{segment['config_key']}`" in section

    known = {item.name for item in fields(AcceleratorConfig)}
    keys = [name for name in backticked_identifiers(section) if name.startswith("cpo_")]
    assert keys and set(keys) <= known
    assert f"artifacts/{ARTIFACTS['cpo_link']}" in section
