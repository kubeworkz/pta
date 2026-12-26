"""The stage-3 laser tile and fibre feedthrough plan has to match the model and manifest.

The shipped card is built against the golden config and a manifest: port counts, tile
launch powers, wall-plug power, feedthrough fibres, local temperature limit and the cpo
link budget all have to agree with the sources they come from. The remaining tests break
one assumption at a time — a missing manifest port, a wrong port direction, detector
fibres requested, a feedthrough pitch mismatch, a face limit below the optics target, or
an invalid card — and look for the named check and detail. The doc test holds the stage-3
page to the report figures.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from pta import laser_tile
from pta.config import ARTIFACTS

ROOT = Path(__file__).resolve().parents[1]


def _card(tmp_path, **changes):
    payload = yaml.safe_load(laser_tile.CARD_PATH.read_text(encoding="utf-8"))
    for key, value in changes.items():
        if isinstance(value, dict):
            payload[key].update(value)
        else:
            payload[key] = value
    path = tmp_path / "laser_tile.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _manifest(cfg):
    """A minimal manifest with the 24 contract ports and their directions."""
    ports = {}
    for i in range(cfg.N):
        for k in range(cfg.K):
            ports[f"COMB_SIG_IN_{i}_{k}"] = {"center": [0.0, 0.0], "direction": 0.0}
    for i in range(cfg.N):
        ports[f"COMB_LO_IN_{i}"] = {"center": [11889.0, 0.0], "direction": 180.0}
        for sign in ("POS", "NEG"):
            ports[f"PD_{sign}_{i}"] = {"center": [11819.0, 0.0], "direction": 180.0}
    return {"ports": ports}


def _check(report: dict, name: str) -> dict:
    return next(check for check in report["checks"] if check["check"] == name)


def test_shipped_card_passes_on_the_golden_build(cfg):
    report = laser_tile.build(cfg, laser_tile.load_card(), manifest=_manifest(cfg))

    assert report["passes"], report["failures"]
    assert report["status"] == "local"
    assert report["schema"] == "pta-laser-tile/1"

    ports = report["ports"]
    assert ports["optical_ports"] == 24
    assert ports["light_inputs"] == 16
    assert ports["signal_inputs"] == 12
    assert ports["lo_inputs"] == 4
    assert ports["detector_planes"] == 8
    assert ports["detector_fibres"] == 0
    assert ports["feedthrough_fibres"] == 16
    assert ports["by_edge"] == {
        "signal": {"edge": "left", "fibres": 12},
        "lo": {"edge": "right", "fibres": 4},
    }
    assert ports["manifest_ports_verified"] is True
    assert "manifest and contract agree" in _check(report, "ports")["detail"]

    tile = report["tile"]
    assert tile["source"] == "cw_laser_per_line"
    assert tile["lasers_per_line"] == 1
    assert tile["lasers"] == 3
    assert tile["wavelengths_nm"] == [1545.0, 1550.0, 1555.0]
    assert tile["laser_wpe"] == pytest.approx(0.20)
    assert tile["lo_boost_db"] == pytest.approx(6.0)
    assert tile["signal_outputs"] == 12
    assert tile["lo_outputs"] == 4
    assert tile["signal_launch_mw_per_port"] == pytest.approx(4.0)
    assert tile["lo_launch_mw_per_port"] == pytest.approx(47.77286, abs=0.001)
    assert tile["lo_launch_mw_per_line"] == pytest.approx(15.92429, abs=0.001)
    assert tile["signal_optical_mw_total"] == pytest.approx(48.0)
    assert tile["lo_optical_mw_total"] == pytest.approx(191.09144, abs=0.01)
    assert tile["optical_launch_mw_total"] == pytest.approx(239.09144, abs=0.01)
    assert tile["per_laser_optical_mw"] == pytest.approx(79.69715, abs=0.01)
    assert tile["lo_combiners"] == 4
    assert tile["monitor_taps_per_output"] == 1
    assert tile["monitor_taps"] == 16
    assert tile["wall_plug_w"] == pytest.approx(1.19546, abs=0.001)
    assert tile["waste_heat_w"] == pytest.approx(0.95637, abs=0.001)

    feedthrough = report["feedthrough"]
    assert feedthrough["fibres"] == 16
    assert feedthrough["signal_fibres"] == 12
    assert feedthrough["lo_fibres"] == 4
    assert feedthrough["detector_fibres"] == 0
    assert feedthrough["detector_planes_on_die"] == 8
    assert feedthrough["edges"] == {"signal": "left", "lo": "right"}
    assert feedthrough["fibre_type"] == "single-mode fibre"
    assert feedthrough["ferrule"] == "MT-class multi-fibre ferrule"
    assert feedthrough["pitch_um"] == 127.0
    assert feedthrough["chip_fibre_pitch_um"] == 127.0
    assert feedthrough["carry_detector_fibres"] is False

    thermal = report["thermal"]
    assert thermal["optics_temperature_c"] == 65.0
    assert thermal["feedthrough_max_temperature_c"] == 80.0
    assert thermal["headroom_k"] == 15.0
    assert thermal["tile_waste_heat_w"] == pytest.approx(0.95637, abs=0.001)
    assert thermal["thermal_isolation"] is None
    assert "thermal" in thermal["thermal_isolation_reason"]

    link = report["link_budget"]
    assert link["one_way_loss_db"] == pytest.approx(3.3)
    assert [segment["name"] for segment in link["segments"]] == [
        "tx_coupling",
        "package_path",
        "rx_coupling",
    ]
    assert [segment["loss_db"] for segment in link["segments"]] == [1.5, 0.6, 1.2]
    assert all(segment["source"] == "assumption" for segment in link["segments"])
    assert link["power_at_signal_port_dbm"] == pytest.approx(2.7206, abs=0.001)
    assert link["power_at_lo_port_dbm"] == pytest.approx(13.4918, abs=0.001)
    assert link["enob_on_chip_bits"] == pytest.approx(7.68, abs=0.01)
    assert link["enob_with_link_bits"] == pytest.approx(7.21, abs=0.01)
    assert link["recovery_laser_mw_per_line"] == pytest.approx(8.55, abs=0.01)
    assert link["recovery_power_increase_w"] == pytest.approx(1.36, abs=0.01)

    assert [check["check"] for check in report["checks"]] == [
        "ports",
        "tile",
        "feedthrough",
        "thermal",
        "link",
    ]
    assert report["failures"] == []
    assert "laser tile:" in laser_tile.summarize(report)
    assert "5/5 checks pass" in laser_tile.summarize(report)


def test_a_small_build_reads_the_manifest_and_checks_its_ports(pipeline_result, small_cfg):
    manifest = json.loads(pipeline_result.artifacts["layout"].read_text(encoding="utf-8"))
    report = laser_tile.build(
        small_cfg,
        laser_tile.load_card(),
        manifest=manifest,
        manifest_path=pipeline_result.artifacts["layout"],
        metrics=pipeline_result.metrics,
    )

    assert report["passes"], report["failures"]
    # N=2, K=2: 4 signal ports, 2 LO ports, 4 on-die detector planes = 10 optical ports.
    assert report["ports"]["optical_ports"] == 10
    assert report["ports"]["light_inputs"] == 6
    assert report["ports"]["signal_inputs"] == 4
    assert report["ports"]["lo_inputs"] == 2
    assert report["ports"]["detector_planes"] == 4
    assert report["ports"]["feedthrough_fibres"] == 6
    assert report["tile"]["lasers"] == 2
    assert report["tile"]["monitor_taps"] == 6
    assert report["feedthrough"]["fibres"] == 6
    assert report["link_budget"]["one_way_loss_db"] == pytest.approx(3.3)
    assert "manifest and contract agree" in _check(report, "ports")["detail"]
    assert report["provenance"]["manifest"] == str(pipeline_result.artifacts["layout"])
    assert pipeline_result.artifacts["laser_tile"].is_file()


def test_a_manifest_missing_a_contract_port_fails_ports(cfg):
    manifest = _manifest(cfg)
    del manifest["ports"]["COMB_SIG_IN_1_2"]
    report = laser_tile.build(cfg, laser_tile.load_card(), manifest=manifest)

    ports = _check(report, "ports")
    assert not report["passes"]
    assert not ports["passes"]
    assert "COMB_SIG_IN_1_2" in ports["detail"]
    assert "not in the layout manifest" in ports["detail"]
    assert "23 optical port(s), expected 24" in ports["detail"]


def test_a_manifest_with_a_wrong_port_direction_fails_ports(cfg):
    manifest = _manifest(cfg)
    manifest["ports"]["COMB_LO_IN_0"]["direction"] = 0.0
    report = laser_tile.build(cfg, laser_tile.load_card(), manifest=manifest)

    ports = _check(report, "ports")
    assert not report["passes"]
    assert not ports["passes"]
    assert "COMB_LO_IN_0" in ports["detail"]
    assert "expected 180" in ports["detail"]


def test_the_plan_without_a_manifest_says_ports_were_not_checked(cfg):
    report = laser_tile.build(cfg, laser_tile.load_card())

    assert report["passes"], report["failures"]
    assert report["ports"]["manifest_ports_verified"] is False
    assert "no layout manifest supplied" in _check(report, "ports")["detail"]
    assert "manifest and contract agree" not in _check(report, "ports")["detail"]


def test_detector_fibres_fail_the_feedthrough_check(cfg, tmp_path):
    card = laser_tile.load_card(_card(tmp_path, feedthrough={"carry_detector_fibres": True}))
    report = laser_tile.build(cfg, card)

    feedthrough = _check(report, "feedthrough")
    assert not report["passes"]
    assert not feedthrough["passes"]
    assert "carry_detector_fibres" in feedthrough["detail"]
    assert "on-die" in feedthrough["detail"]
    assert report["feedthrough"]["fibres"] == 24
    assert report["feedthrough"]["detector_fibres"] == 8
    assert report["feedthrough"]["detector_planes_on_die"] == 0


def test_a_feedthrough_pitch_mismatch_fails_feedthrough(cfg, tmp_path):
    card = laser_tile.load_card(_card(tmp_path, feedthrough={"pitch_um": 250.0}))
    report = laser_tile.build(cfg, card)

    feedthrough = _check(report, "feedthrough")
    assert not report["passes"]
    assert not feedthrough["passes"]
    assert "250 um differs from the chip's fibre pitch 127 um" in feedthrough["detail"]


def test_a_face_limit_below_the_optics_target_fails_thermal(cfg, tmp_path):
    card = laser_tile.load_card(_card(tmp_path, feedthrough={"max_temperature_c": 50.0}))
    report = laser_tile.build(cfg, card)

    thermal = _check(report, "thermal")
    assert not report["passes"]
    assert not thermal["passes"]
    assert "optics target 65 C exceeds" in thermal["detail"]
    assert "limit 50 C" in thermal["detail"]
    assert report["thermal"]["headroom_k"] == -15.0


@pytest.mark.parametrize(
    ("section", "values", "match"),
    [
        ("tile", {"source": "comb_laser"}, "cw_laser_per_line"),
        ("tile", {"lasers_per_line": 0}, "at least 1"),
        ("tile", {"monitor_taps_per_output": -1}, "at least 0"),
        ("feedthrough", {"pitch_um": 0.0}, "positive number"),
        ("feedthrough", {"max_temperature_c": 0.0}, "positive number"),
        ("feedthrough", {"carry_detector_fibres": "no"}, "true or false"),
        ("feedthrough", {"ferrule": ""}, "non-empty"),
    ],
)
def test_invalid_card_values_are_refused(tmp_path, section, values, match):
    with pytest.raises(laser_tile.LaserTileError, match=match):
        laser_tile.load_card(_card(tmp_path, **{section: values}))


def test_a_card_missing_a_section_is_refused(tmp_path):
    payload = yaml.safe_load(laser_tile.CARD_PATH.read_text(encoding="utf-8"))
    payload.pop("feedthrough")
    path = tmp_path / "missing_feedthrough.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    with pytest.raises(laser_tile.LaserTileError, match="has no 'feedthrough' entry"):
        laser_tile.load_card(path)


def test_a_missing_card_file_is_an_error(tmp_path):
    with pytest.raises(laser_tile.LaserTileError, match="not found"):
        laser_tile.load_card(tmp_path / "absent.yaml")


def test_run_writes_the_report_and_reads_the_manifest(pipeline_result, small_cfg):
    result = laser_tile.run(
        small_cfg,
        manifest_path=pipeline_result.artifacts["layout"],
        metrics=pipeline_result.metrics,
    )

    assert result.report_path == small_cfg.path("laser_tile")
    payload = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert payload == result.report
    assert payload["passes"]
    assert payload["status"] == "local"
    assert "manifest and contract agree" in _check(payload, "ports")["detail"]


def test_run_refuses_an_explicit_missing_manifest(cfg, tmp_path):
    with pytest.raises(laser_tile.LaserTileError, match="layout manifest not found"):
        laser_tile.run(cfg, manifest_path=tmp_path / "absent.json")


def test_the_stage_3_doc_holds_the_report_figures_and_checks(cfg):
    payload = laser_tile.build(cfg, laser_tile.load_card(), manifest=_manifest(cfg))
    doc = (ROOT / "docs" / "laser-tile.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert "**Status: plan and checked local layout.**" in doc
    assert "pta laser-tile" in doc
    assert "configs/laser_tile.yaml" in doc
    assert ARTIFACTS["laser_tile"] in doc
    for phrase in (
        "24 optical ports",
        "16 fibres",
        "12 signal",
        "4 LO",
        "8 detector planes",
        "3 CW",
        "239.09 mW",
        "48.00 mW signal",
        "191.09 mW LO",
        "79.70 mW",
        "1.195 W",
        "0.956 W",
        "3.30 dB",
        "2.72 dBm",
        "13.49 dBm",
        "7.68 -> 7.21 bits",
        "8.55 mW/line",
        "1.36 W",
        "65 °C",
        "80 °C",
        "15 K",
        "127 µm",
        "local assumptions",
    ):
        assert phrase in doc, f"docs/laser-tile.md no longer states {phrase!r} from the report"
    for check in payload["checks"]:
        assert f"`{check['check']}`" in doc, (
            f"docs/laser-tile.md no longer names the {check['check']!r} check"
        )
    assert "laser_tile_report.json" in readme
    assert "docs/laser-tile.md" in readme
    assert "pta laser-tile" in readme
