"""The host-side contract must agree with the configuration, the layout and the link model."""

from __future__ import annotations

import json
import math

import pytest

from pta import host_interface, metrics
from pta.cli import main


def _manifest(cfg):
    return json.loads(cfg.path("layout").read_text(encoding="utf-8"))


def test_mzm_drive_is_the_configs_v_pi_and_the_link_models_power(small_cfg, pipeline_result):
    payload = host_interface.build(small_cfg, _manifest(small_cfg))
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


def test_every_mzm_and_pd_channel_is_named_from_the_layout(small_cfg, pipeline_result):
    manifest = _manifest(small_cfg)
    payload = host_interface.build(small_cfg, manifest)
    blocks = {block["name"]: block for block in manifest["blocks"]}

    pairs = payload["mzm_drive"]["channels"]
    assert len(pairs) == small_cfg.N * small_cfg.K
    for pair in pairs:
        name = f"MZM_L{pair['lane']}_C{pair['line']}"
        assert pair["name"] == name
        assert pair["center_um"] == pytest.approx(blocks[name]["ports"]["OPT_IN"]["center"])
        assert pair["wavelength_nm"] == pytest.approx(small_cfg.wavelengths_um[pair["line"]] * 1000)

    detectors = payload["detection"]["channels"]
    assert len(detectors) == 2 * small_cfg.N
    for detector in detectors:
        assert detector["center_um"] == pytest.approx(manifest["ports"][detector["name"]]["center"])


def test_heater_channels_match_the_drawn_split_and_the_budget(small_cfg, pipeline_result):
    payload = host_interface.build(small_cfg, _manifest(small_cfg))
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


def test_unknown_parameters_are_null_rather_than_guessed(small_cfg, pipeline_result):
    payload = host_interface.build(small_cfg, _manifest(small_cfg))
    rows = {row["parameter"]: row for row in payload["tbd"]}

    assert set(rows) >= {"dac_bits", "adc_bits", "pair_skew", "heater_bus", "line_separation"}
    for row in payload["tbd"]:
        assert row["value"] is None
        assert row["reason"]
        assert row["section"].startswith("2.1.")
    # The absent config fields stay absent: nothing invents a resolution for the host.
    assert payload["status"]["netlist"] is None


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
