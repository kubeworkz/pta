"""The stage-2 module/card plan has to match the build, and every check must fail on drift.

The shipped card is built against the golden config and against a layout manifest: counts,
swing, power, raw stream rates and the memory choice are all model outputs or checked card
choices. The remaining tests break one assumption at a time — an ADC below the ENOB floor,
host memory on a link too small for the raw streams, local DRAM below the total rate, a
clock skew above the bench target, a manifest pad mismatch, or an invalid card — and look
for the named check and detail. The doc test holds the stage-2 page to the report figures.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from pta import module_card
from pta.config import ARTIFACTS

ROOT = Path(__file__).resolve().parents[1]


def _card(tmp_path, **changes):
    payload = yaml.safe_load(module_card.CARD_PATH.read_text(encoding="utf-8"))
    for key, value in changes.items():
        if isinstance(value, dict):
            payload[key].update(value)
        else:
            payload[key] = value
    path = tmp_path / "module_card.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _golden_manifest():
    """A minimal golden manifest with only the terminal kinds and counts the plan reads."""
    terminals = (
        [{"kind": "rf"} for _ in range(36)]
        + [{"kind": "detector"} for _ in range(8)]
        + [{"kind": "thermal"} for _ in range(36)]
    )
    return {"terminals": terminals}


def _check(report: dict, name: str) -> dict:
    return next(check for check in report["checks"] if check["check"] == name)


def test_shipped_card_passes_on_the_golden_build(cfg):
    report = module_card.build(cfg, module_card.load_card(), manifest=_golden_manifest())

    assert report["passes"], report["failures"]
    assert report["status"] == "local"
    assert report["schema"] == "pta-module-card/1"
    interfaces = report["interfaces"]
    assert interfaces["mzm_pairs"] == 12
    assert interfaces["detector_pairs"] == 4
    assert interfaces["heater_channels"] == 36
    assert interfaces["pads"] == {"rf": 36, "detector": 8, "heater": 36, "total": 80}
    assert interfaces["optical_ports"] == {
        "signal_in": 12,
        "lo_in": 4,
        "detector_planes": 8,
        "external_fibres": 16,
    }

    driver = report["driver"]
    assert driver["chips"] == 2
    assert driver["channels"] == 12
    assert driver["channels_per_chip"] == 6
    assert driver["output_pp_v"] == pytest.approx(10.0)
    assert driver["load_ohm"] == 50.0
    assert driver["power_total_w"] == pytest.approx(0.735)
    assert driver["bandwidth_target_ghz"] == 25.0

    receiver = report["receiver"]
    assert receiver["chips"] == 1
    assert receiver["balanced_pairs"] == 4
    assert receiver["bandwidth_target_ghz"] == pytest.approx(18.75)
    assert receiver["input_noise_limit_pa_sqrt_hz"] == 12.0
    assert receiver["cmrr_db"] == 25.0
    assert receiver["transimpedance_ohm"] is None
    baseline = receiver["photodiode"]
    assert baseline["responsivity_a_per_w"] == pytest.approx(0.970, abs=0.001)
    assert baseline["total_capacitance_ff"] == pytest.approx(25.04, abs=0.01)
    assert baseline["dark_current_na"] == pytest.approx(44.32, abs=0.01)
    assert baseline["rc_bandwidth_ghz"] == pytest.approx(127.12, abs=0.01)

    converters = report["converters"]
    assert converters["dac"] == {
        "channels": 12,
        "channels_per_chip": 4,
        "chips": 3,
        "bits": 8,
        "sample_rate_gs_s": 25.0,
    }
    assert converters["adc"]["channels"] == 12
    assert converters["adc"]["chips"] == 3
    assert converters["adc"]["bits"] == 8
    assert converters["adc_bits_floor"] == 8
    assert converters["adc_architecture"] == "per_line"
    assert converters["power_w"] == pytest.approx(0.600)
    assert converters["raw_input_gb_s"] == pytest.approx(300.0)
    assert converters["raw_output_gb_s"] == pytest.approx(300.0)

    clock = report["clock"]
    assert clock["sample_clock_ghz"] == 25.0
    assert clock["period_ps"] == pytest.approx(40.0)
    assert clock["skew_limit_ui"] == 0.1
    assert clock["skew_limit_ps"] == pytest.approx(4.0)
    assert clock["jitter"] is None

    control = report["control"]
    assert control["heater_channels"] == 36
    assert control["heater_driver_chips"] == 3
    assert control["heater_power_total_mw"] == pytest.approx(90.0)
    assert control["calibration_observables"] == 8
    assert control["heater_settling"] is None

    memory = report["memory"]
    assert memory["selected"] == "local_dram"
    assert memory["raw_io_gb_s"] == pytest.approx(600.0)
    assert memory["raw_per_direction_gb_s"] == pytest.approx(300.0)
    assert memory["options"]["host"]["fits"] is False
    assert memory["options"]["host"]["required_gb_s"] == pytest.approx(300.0)
    assert memory["options"]["local_dram"]["fits"] is True
    assert memory["options"]["local_dram"]["capacity_seconds_at_full_rate"] == pytest.approx(
        4.0 / 600.0
    )
    assert memory["weights_bytes"] == pytest.approx(48.0)
    assert memory["symbol_bytes"] == pytest.approx(24.0)

    power = report["power"]["modelled_w"]
    assert power["host_share"] == pytest.approx(1.425)
    assert power["rf_drive"] == pytest.approx(0.735)
    assert power["dac_adc"] == pytest.approx(0.600)
    assert power["thermal_tuning"] == pytest.approx(0.090)
    assert power["total"] == pytest.approx(2.62, abs=0.01)

    local_power = report["power"]
    assert local_power["status"] == "local"
    assert "local placeholder" in local_power["source"]
    estimates = local_power["local_estimates_w"]
    assert estimates["tia"] == pytest.approx(0.100)
    assert estimates["clock"] == pytest.approx(0.200)
    assert estimates["control_mcu"] == pytest.approx(0.050)
    assert estimates["host_link"] == pytest.approx(1.500)
    assert estimates["local_dram"] == pytest.approx(1.000)
    assert estimates["total"] == pytest.approx(2.850)
    assert local_power["local_estimate_rules"]["tia"] == (
        "25 mW per balanced pair x 4 pair(s)"
    )
    assert "local placeholder" in local_power["local_estimate_rules"]["clock"]
    totals = local_power["whole_card_w"]
    assert totals["modelled_host_share"] == pytest.approx(1.425)
    assert totals["local_estimates_total"] == pytest.approx(2.850)
    assert totals["without_laser"] == pytest.approx(4.275)
    assert totals["with_laser"] == pytest.approx(5.47, abs=0.01)
    assert totals["model_total_without_local_estimates"] == pytest.approx(2.62, abs=0.01)
    assert local_power["not_modelled"] == [
        "board_losses",
        "power_regulation",
        "cooling",
        "thermal_design",
    ]
    assert "local power assumptions" in _check(report, "power")["detail"]
    assert "whole card 4.275 W without laser" in _check(report, "power")["detail"]

    assert [check["check"] for check in report["checks"]] == [
        "pads",
        "driver",
        "receiver",
        "converters",
        "clock",
        "control",
        "memory",
        "power",
    ]
    assert report["failures"] == []
    assert "module/card:" in module_card.summarize(report)
    assert "8/8 checks pass" in module_card.summarize(report)


def test_a_small_build_reads_the_manifest_and_checks_its_pads(pipeline_result, small_cfg):
    manifest = json.loads(pipeline_result.artifacts["layout"].read_text(encoding="utf-8"))
    report = module_card.build(
        small_cfg,
        module_card.load_card(),
        manifest=manifest,
        manifest_path=pipeline_result.artifacts["layout"],
        metrics=pipeline_result.metrics,
    )

    assert report["passes"], report["failures"]
    # N=2, K=2: 4 drive pairs, 2 detector pairs, 2NK + 3N = 14 heaters.
    assert report["interfaces"]["mzm_pairs"] == 4
    assert report["interfaces"]["detector_pairs"] == 2
    assert report["interfaces"]["heater_channels"] == 14
    assert report["interfaces"]["pads"] == {"rf": 12, "detector": 4, "heater": 14, "total": 30}
    assert report["driver"]["chips"] == 1
    assert report["receiver"]["chips"] == 1
    assert report["converters"]["dac"]["channels"] == 4
    assert report["converters"]["adc"]["channels"] == 4
    assert report["converters"]["dac"]["chips"] == 1
    assert report["converters"]["raw_input_gb_s"] == pytest.approx(100.0)
    assert report["converters"]["raw_output_gb_s"] == pytest.approx(100.0)
    assert report["memory"]["raw_io_gb_s"] == pytest.approx(200.0)
    assert report["power"]["status"] == "local"
    assert report["power"]["local_estimates_w"]["tia"] == pytest.approx(0.050)
    assert report["power"]["local_estimates_w"]["total"] == pytest.approx(2.800)
    assert report["power"]["whole_card_w"]["without_laser"] == pytest.approx(
        report["power"]["whole_card_w"]["modelled_host_share"] + 2.800
    )
    assert "manifest and configuration agree" in _check(report, "pads")["detail"]
    assert report["provenance"]["manifest"] == str(pipeline_result.artifacts["layout"])


def test_a_manifest_pad_mismatch_fails_pads(cfg):
    manifest = _golden_manifest()
    manifest["terminals"].pop()  # 35 heater pads instead of 36
    report = module_card.build(cfg, module_card.load_card(), manifest=manifest)

    pads = _check(report, "pads")
    assert not report["passes"]
    assert not pads["passes"]
    assert "79 terminal(s), expected 80" in pads["detail"]
    assert "35 thermal pad(s), expected 36" in pads["detail"]


def test_an_adc_below_the_enob_floor_fails_converters(cfg, tmp_path):
    card = module_card.load_card(_card(tmp_path, converters={"adc_bits": 4}))
    report = module_card.build(cfg, card)

    converters = _check(report, "converters")
    assert not report["passes"]
    assert not converters["passes"]
    assert "adc_bits 4 is below the 8-bit floor" in converters["detail"]
    assert "7.68-bit ENOB" in converters["detail"]


def test_host_memory_fails_on_the_golden_raw_streams(cfg, tmp_path):
    card = module_card.load_card(_card(tmp_path, link={"memory": "host"}))
    report = module_card.build(cfg, card)

    memory = _check(report, "memory")
    assert not report["passes"]
    assert not memory["passes"]
    assert report["memory"]["selected"] == "host"
    assert "selected host" in memory["detail"]
    assert "63 GB/s per direction" in memory["detail"]
    assert "300 GB/s" in memory["detail"]
    # Both options stay in the report, so the failed choice has its alternative beside it.
    assert report["memory"]["options"]["host"]["fits"] is False
    assert report["memory"]["options"]["local_dram"]["fits"] is True


def test_local_dram_below_the_total_stream_fails_memory(cfg, tmp_path):
    card = module_card.load_card(
        _card(tmp_path, link={"memory": "local_dram", "local_dram_gb_s": 100.0})
    )
    report = module_card.build(cfg, card)

    memory = _check(report, "memory")
    assert not report["passes"]
    assert not memory["passes"]
    assert "selected local_dram" in memory["detail"]
    assert "100 GB/s shared" in memory["detail"]
    assert "600 GB/s" in memory["detail"]


def test_clock_skew_above_the_bench_target_fails_clock(cfg, tmp_path):
    card = module_card.load_card(_card(tmp_path, clock={"skew_ui": 0.2}))
    report = module_card.build(cfg, card)

    clock = _check(report, "clock")
    assert not report["passes"]
    assert not clock["passes"]
    assert "0.2 UI exceeds the 0.1 UI" in clock["detail"]
    assert report["clock"]["skew_limit_ps"] == pytest.approx(8.0)


@pytest.mark.parametrize(
    ("section", "values", "match"),
    [
        ("driver", {"channels_per_chip": 0}, "positive|whole number"),
        ("converters", {"adc_bits": 1}, "at least 2"),
        ("converters", {"adc_architecture": "mystery"}, "adc_architecture"),
        ("link", {"memory": "hbm"}, "link.memory"),
        ("clock", {"skew_ui": -0.1}, "positive number"),
        ("power", {"clock_w": 0.0}, "positive number"),
        ("power", {"status": "vendor"}, "power.status must be 'local'"),
    ],
)
def test_invalid_card_values_are_refused(tmp_path, section, values, match):
    with pytest.raises(module_card.ModuleCardError, match=match):
        module_card.load_card(_card(tmp_path, **{section: values}))


def test_a_card_missing_a_section_is_refused(tmp_path):
    payload = yaml.safe_load(module_card.CARD_PATH.read_text(encoding="utf-8"))
    payload.pop("link")
    path = tmp_path / "missing_link.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    with pytest.raises(module_card.ModuleCardError, match="has no 'link' entry"):
        module_card.load_card(path)


def test_a_missing_card_file_is_an_error(tmp_path):
    with pytest.raises(module_card.ModuleCardError, match="not found"):
        module_card.load_card(tmp_path / "absent.yaml")


def test_run_writes_the_report_and_reads_the_manifest(pipeline_result, small_cfg):
    result = module_card.run(
        small_cfg,
        manifest_path=pipeline_result.artifacts["layout"],
        metrics=pipeline_result.metrics,
    )

    assert result.report_path == small_cfg.path("module_card")
    payload = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert payload == result.report
    assert payload["passes"]
    assert payload["status"] == "local"
    assert "manifest and configuration agree" in _check(payload, "pads")["detail"]


def test_run_refuses_an_explicit_missing_manifest(cfg, tmp_path):
    with pytest.raises(module_card.ModuleCardError, match="layout manifest not found"):
        module_card.run(cfg, manifest_path=tmp_path / "absent.json")


def test_the_stage_2_doc_holds_the_report_figures_and_checks(cfg):
    payload = module_card.build(cfg, module_card.load_card(), manifest=_golden_manifest())
    doc = (ROOT / "docs" / "module-card.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert "**Status: plan only.**" in doc
    assert "pta module-card" in doc
    assert "configs/module_card.yaml" in doc
    assert ARTIFACTS["module_card"] in doc
    for phrase in (
        "12 MZM pairs",
        "4 balanced detector pairs",
        "36 heater channels",
        "80 pads",
        "16 external optical fibres",
        "10.0 V peak-to-peak differential",
        "0.735 W",
        "18.75 GHz",
        "12 pA/√Hz",
        "25.04 fF",
        "44.32 nA",
        "300 GB/s",
        "600 GB/s",
        "640 GB/s",
        "6.67 ms",
        "1.425 W",
        "2.62 W",
        "2.850 W",
        "4.275 W",
        "5.47 W",
        "local assumptions",
    ):
        assert phrase in doc, f"docs/module-card.md no longer states {phrase!r} from the report"
    for check in payload["checks"]:
        assert f"`{check['check']}`" in doc, (
            f"docs/module-card.md no longer names the {check['check']!r} check"
        )
    assert "module_card_report.json" in readme
    assert "docs/module-card.md" in readme
    assert "pta module-card" in readme
