"""The larger-accelerator plan has to match the models, cards and its block rule.

The shipped card is built on the golden config. It selects 16 lanes, 8 lines and 40 GBd,
checks the memory interface against the stage-2 converter stream, checks the on-chip LO
splitter against the standalone block model and cpo link, tightens the thermal target,
and requires only the PTA block list. The mutation tests change memory, thermal and block
choices one at a time, plus bad card values, and look for the named check. The doc test
holds the plan page and README to the report artifacts and figures.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import yaml

from pta import larger_accelerator
from pta.config import ARTIFACTS

ROOT = Path(__file__).resolve().parents[1]


def _card(tmp_path, **changes):
    payload = yaml.safe_load(larger_accelerator.CARD_PATH.read_text(encoding="utf-8"))
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(payload.get(key), dict):
            payload[key].update(value)
        else:
            payload[key] = value
    path = tmp_path / "larger_accelerator.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _raw_card(tmp_path):
    return yaml.safe_load(larger_accelerator.CARD_PATH.read_text(encoding="utf-8"))


def _write_card(tmp_path, payload):
    path = tmp_path / "larger_accelerator_custom.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _check(report: dict, name: str) -> dict:
    return next(check for check in report["checks"] if check["check"] == name)


def test_shipped_card_plans_the_larger_build(cfg):
    report = larger_accelerator.build(cfg, larger_accelerator.load_card())

    assert report["passes"], report["failures"]
    assert report["status"] == "local"
    assert report["schema"] == "pta-larger-accelerator/1"

    scale = report["scale"]
    assert scale["lanes"] == 16
    assert scale["lines"] == 8
    assert scale["baud_ghz"] == 40.0
    assert len(scale["wavelengths_um"]) == 8
    assert scale["wavelengths_um"][0] == 1.545
    assert scale["wavelengths_um"][-1] == 1.58
    assert scale["tops"] == pytest.approx(163.84, abs=0.01)
    assert scale["power_w"] == pytest.approx(31.59, abs=0.05)
    assert scale["tops_per_w"] == pytest.approx(5.19, abs=0.02)
    assert scale["enob_bits"] == pytest.approx(7.34, abs=0.01)
    assert scale["die_width_mm"] == pytest.approx(12.609, abs=0.01)
    assert scale["die_height_mm"] == pytest.approx(19.983, abs=0.01)
    assert scale["die_area_mm2"] == pytest.approx(251.97, abs=0.1)
    assert scale["dies_per_200mm_wafer"] == 99
    assert scale["limits"]["power_w"] == 150.0
    assert scale["limits"]["area_mm2"] == 600.0
    assert "not a measurement" in scale["model"]

    memory = report["memory"]
    assert memory["selected"] == "hbm4_class"
    assert memory["raw_input_gb_s"] == pytest.approx(5120.0)
    assert memory["raw_output_gb_s"] == pytest.approx(5120.0)
    assert memory["raw_io_gb_s"] == pytest.approx(10240.0)
    options = {entry["name"]: entry for entry in memory["options"]}
    assert options["local_dram"]["fits"] is False
    assert options["hbm3_class"]["fits"] is False
    assert options["hbm4_class"]["fits"] is True
    assert options["hbm4_class"]["bandwidth_gb_s"] == 16000.0
    assert options["hbm4_class"]["capacity_gb"] == 64.0
    assert options["hbm4_class"]["capacity_seconds_at_full_rate"] == pytest.approx(
        0.00625
    )
    assert memory["selected_option"]["capacity_seconds_at_full_rate"] * 1000.0 == pytest.approx(
        6.25
    )
    assert memory["weights_bytes"] == pytest.approx(2048.0)
    assert memory["symbol_bytes"] == pytest.approx(256.0)
    assert memory["power_w"] == 8.0
    assert "local placeholders" in memory["note"]

    lo = report["lo_distribution"]
    assert lo["topology"] == "on_chip_mmi_star"
    assert lo["placement"] == "hybrid_column_faces_splitter"
    assert lo["input_fibres"] == 1
    assert lo["outputs"] == 16
    assert lo["output_order"] == "matches lane order"
    assert lo["amplitudes_equal"] is True
    assert lo["splitting_loss_db"] == pytest.approx(10.0 * math.log10(16), abs=1e-9)
    assert lo["excess_loss_db"] == pytest.approx(0.2, abs=1e-6)
    assert lo["total_loss_db"] == pytest.approx(10.0 * math.log10(16) + 0.2, abs=1e-6)
    assert lo["per_output_launch_mw"] == pytest.approx(127.394, abs=0.01)
    assert lo["input_launch_mw"] == pytest.approx(2134.37, abs=0.05)
    assert lo["off_chip_lo_fibres_replaced"] == 16
    assert lo["feedthrough_fibres_removed"] == 15
    assert lo["signal_inputs"] == 128
    assert lo["detector_planes"] == 32
    assert lo["feedthrough_fibres"] == 129
    assert lo["optical_ports"] == 161
    assert lo["external_lo_baseline_ports"] == 176

    thermal = report["thermal_control"]
    assert thermal["base_optics_temperature_c"] == 65.0
    assert thermal["optics_target_c"] == 50.0
    assert thermal["target_below_base_k"] == 15.0
    assert thermal["feedthrough_max_temperature_c"] == 80.0
    assert thermal["headroom_k"] == 30.0
    assert thermal["control_tolerance_k"] == 1.0
    assert thermal["zones"] == 16
    assert thermal["sensors"] == 16
    assert thermal["heater_channels"] == 304
    assert thermal["trim_power_w"] == pytest.approx(0.76, abs=0.001)
    assert thermal["cpo_trim_mw_at_operating"] == pytest.approx(0.0835, abs=0.002)
    assert thermal["cpo_trim_budget_mw"] == 2.5
    assert thermal["cpo_trim_headroom_derated"] == pytest.approx(2.993, abs=0.01)
    assert thermal["tile_laser_power_w"] == pytest.approx(12.75, abs=0.05)
    assert thermal["tile_waste_heat_w"] == pytest.approx(10.20, abs=0.05)
    assert thermal["local_power_w"] == pytest.approx(
        {
            "tia_w": 0.4,
            "clock_w": 0.2,
            "control_mcu_w": 0.05,
            "host_link_w": 1.5,
            "memory_interface_w": 8.0,
        }
    )
    assert thermal["local_power_total_w"] == pytest.approx(10.15, abs=0.001)
    assert thermal["card_power_w"] == pytest.approx(41.74, abs=0.05)
    assert thermal["cooling_capacity_w"] == 60.0
    assert thermal["thermal_model"] is None
    assert "model" in thermal["thermal_model_reason"]

    architecture = report["architecture"]
    assert architecture["required_blocks"] == list(
        larger_accelerator.PTA_REQUIRED_BLOCKS
    )
    assert len(architecture["required_blocks"]) == 16
    assert len(architecture["excluded_gpu_blocks"]) == 8
    for block in (
        "tensor_core",
        "shader_core",
        "l1_cache",
        "l2_cache",
        "rasterizer",
        "display_engine",
        "video_codec",
        "ray_tracing_unit",
    ):
        assert block in architecture["excluded_gpu_blocks"]
        assert block not in architecture["required_blocks"]

    assert [check["check"] for check in report["checks"]] == [
        "scale",
        "memory",
        "lo_distribution",
        "thermal",
        "architecture",
    ]
    assert report["failures"] == []
    assert "larger accelerator:" in larger_accelerator.summarize(report)
    assert "5/5 checks pass" in larger_accelerator.summarize(report)


def test_small_pipeline_run_writes_the_report(pipeline_result, small_cfg):
    result = larger_accelerator.run(small_cfg)

    assert result.report_path == small_cfg.path("larger_accelerator")
    payload = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert payload == result.report
    assert payload["passes"], payload["failures"]
    assert payload["schema"] == "pta-larger-accelerator/1"
    assert payload["scale"]["lanes"] == 16
    assert payload["memory"]["selected"] == "hbm4_class"
    assert pipeline_result.artifacts["larger_accelerator"].is_file()


@pytest.mark.parametrize(
    ("name", "match"),
    [
        ("local_dram", "640 GB/s shared is below the 10240 GB/s raw input plus output stream"),
        ("hbm3_class", "3350 GB/s shared is below the 10240 GB/s raw input plus output stream"),
    ],
)
def test_a_memory_option_that_does_not_fit_fails_memory(cfg, tmp_path, name, match):
    card = larger_accelerator.load_card(
        _card(tmp_path, memory={"selected": name})
    )
    report = larger_accelerator.build(cfg, card)

    memory = _check(report, "memory")
    assert not report["passes"]
    assert not memory["passes"]
    assert f"selected {name}" in memory["detail"]
    assert match in memory["detail"]


@pytest.mark.parametrize(
    ("values", "match"),
    [
        (
            {"optics_target_c": 70.0},
            "is not below the base optics target",
        ),
        (
            {"control_tolerance_k": 2.0},
            "exceeds the local maximum",
        ),
        (
            {"cooling_capacity_w": 30.0},
            "exceeds the local cooling capacity",
        ),
    ],
)
def test_a_thermal_rule_outside_the_limits_fails_thermal(cfg, tmp_path, values, match):
    card = larger_accelerator.load_card(
        _card(tmp_path, thermal_control=values)
    )
    report = larger_accelerator.build(cfg, card)

    thermal = _check(report, "thermal")
    assert not report["passes"]
    assert not thermal["passes"]
    assert match in thermal["detail"]


def test_a_missing_pta_block_fails_architecture(cfg, tmp_path):
    payload = _raw_card(tmp_path)
    payload["architecture"]["required_blocks"].remove("thermal_control_loop")
    card = larger_accelerator.load_card(_write_card(tmp_path, payload))
    report = larger_accelerator.build(cfg, card)

    architecture = _check(report, "architecture")
    assert not report["passes"]
    assert not architecture["passes"]
    assert "missing PTA block(s): thermal_control_loop" in architecture["detail"]


def test_copying_a_gpu_block_fails_architecture(cfg, tmp_path):
    payload = _raw_card(tmp_path)
    payload["architecture"]["excluded_gpu_blocks"].remove("tensor_core")
    payload["architecture"]["required_blocks"].append("tensor_core")
    card = larger_accelerator.load_card(_write_card(tmp_path, payload))
    report = larger_accelerator.build(cfg, card)

    architecture = _check(report, "architecture")
    assert not report["passes"]
    assert not architecture["passes"]
    assert "block(s) not used by the PTA: tensor_core" in architecture["detail"]


@pytest.mark.parametrize(
    ("section", "values", "match"),
    [
        ("scale", {"lanes": 0}, "scale.lanes must be a whole number"),
        ("scale", {"lines": 0}, "scale.lines must be a whole number"),
        ("scale", {"baud_ghz": 0.0}, "positive number"),
        ("memory", {"selected": "hbm5_class"}, "not one of"),
        ("lo_distribution", {"topology": "off_chip"}, "topology must be one of"),
        ("lo_distribution", {"input_fibres": 2}, "input_fibres must be 1"),
        ("lo_distribution", {"placement": "off_chip_fanout"}, "placement must be one of"),
        ("thermal_control", {"zones": "per_chip"}, "zones must be one of"),
        ("thermal_control", {"optics_target_c": 0.0}, "positive number"),
        ("thermal_control", {"control_tolerance_k": 0.0}, "positive number"),
        ("architecture", {"required_blocks": []}, "non-empty list"),
        ("architecture", {"excluded_gpu_blocks": []}, "non-empty list"),
    ],
)
def test_invalid_card_values_are_refused(tmp_path, section, values, match):
    with pytest.raises(larger_accelerator.LargerAcceleratorError, match=match):
        larger_accelerator.load_card(_card(tmp_path, **{section: values}))


def test_an_overlap_between_required_and_excluded_blocks_is_refused(tmp_path):
    payload = _raw_card(tmp_path)
    payload["architecture"]["excluded_gpu_blocks"].append("clock")
    with pytest.raises(
        larger_accelerator.LargerAcceleratorError, match="both required and excluded"
    ):
        larger_accelerator.load_card(_write_card(tmp_path, payload))


def test_a_card_missing_a_section_is_refused(tmp_path):
    payload = _raw_card(tmp_path)
    payload.pop("memory")
    with pytest.raises(larger_accelerator.LargerAcceleratorError, match="has no 'memory' entry"):
        larger_accelerator.load_card(_write_card(tmp_path, payload))


def test_a_missing_card_file_is_an_error(tmp_path):
    with pytest.raises(larger_accelerator.LargerAcceleratorError, match="not found"):
        larger_accelerator.load_card(tmp_path / "absent.yaml")


def test_the_larger_accelerator_doc_holds_the_report_and_checks(cfg):
    report = larger_accelerator.build(cfg, larger_accelerator.load_card())
    doc = (ROOT / "docs" / "larger-accelerator.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert "**Status: plan and checked local bank layout.**" in doc
    assert "pta larger-accelerator" in doc
    assert "configs/larger_accelerator.yaml" in doc
    assert ARTIFACTS["larger_accelerator"] in doc
    for phrase in (
        "16 lanes",
        "8 comb lines",
        "40 GBd",
        "163.84 TOPS",
        "31.59 W",
        "251.97 mm²",
        "5 120 GB/s",
        "10 240 GB/s",
        "hbm4_class",
        "16 000 GB/s",
        "1×16 MMI star splitter",
        "129",
        "161",
        "12.24 dB",
        "50 °C",
        "1 K",
        "304",
        "10.20 W",
        "60 W",
        "tensor_core",
        "l1_cache",
        "ray_tracing_unit",
        "status: local",
    ):
        assert phrase in doc, f"docs/larger-accelerator.md no longer states {phrase!r}"
    for check in report["checks"]:
        assert f"`{check['check']}`" in doc, (
            f"docs/larger-accelerator.md no longer names the {check['check']!r} check"
        )
    assert "larger_accelerator_report.json" in readme
    assert "docs/larger-accelerator.md" in readme
    assert "pta larger-accelerator" in readme
