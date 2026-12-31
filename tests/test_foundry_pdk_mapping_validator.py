from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from pta import foundry_mapping
from pta.cli import main

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "configs" / "foundry_pdk_mapping.template.yaml"


def _template() -> dict:
    return yaml.safe_load(TEMPLATE.read_text(encoding="utf-8"))


def _filled() -> dict:
    payload = deepcopy(_template())
    for index, entry in enumerate(payload["layers"].values()):
        entry.update(
            foundry_layer=100 + index,
            foundry_datatype=0,
            foundry_name=f"FOUNDRY_{index}",
            action="replace",
            verified=True,
        )
    payload["reserved"][0].update(foundry_layer=500, foundry_datatype=0, verified=True)
    for name, entry in payload["drc"]["optical"].items():
        entry.update(foundry_rule_id=f"OPT_{name.upper()}", action="replace", verified=True)
        if name == "shorts_connectivity":
            entry["foundry_check"] = "foundry connectivity check"
        else:
            entry["foundry_value_um"] = 0.2
    for index, entry in enumerate(payload["drc"]["electrical"].values()):
        if "foundry_layer" in entry:
            entry.update(
                foundry_layer=f"ELEC_{index}",
                foundry_width_rule=f"W{index}",
                foundry_space_rule=f"S{index}",
                foundry_pad_rule=f"P{index}",
                verified=True,
            )
        else:
            entry.update(
                foundry_opening_layer="OPEN_FOUNDRY",
                foundry_size_um=42.0,
                foundry_tolerance_um=1.5,
                verified=True,
            )
    payload["lvs"].update(
        foundry_metal_layers=["HEATER_FOUNDRY", "RF_FOUNDRY"],
        foundry_source_netlist="cdl",
        foundry_via_contact_layers=["VIA1"],
        foundry_rule_id="LVS1",
        verified=True,
    )
    return payload


def _write(path: Path, payload: dict) -> Path:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _issues(exc: pytest.ExceptionInfo[foundry_mapping.FoundryMappingError]) -> str:
    return "\n".join(exc.value.issues)


def test_filled_mapping_passes(tmp_path):
    path = _write(tmp_path / "filled.yaml", _filled())
    report = foundry_mapping.validate_foundry_mapping(path)
    assert report["passes"] is True
    assert report["layers_checked"] == 8
    assert report["electrical_rules_checked"] == 4


def test_blank_template_fails_on_empty_layer_and_deck_fields():
    with pytest.raises(foundry_mapping.FoundryMappingError) as exc:
        foundry_mapping.validate_foundry_mapping(TEMPLATE)
    issues = _issues(exc)
    assert "layers.sin_core.foundry_layer" in issues
    assert "layers.sin_core.verified" in issues
    assert "drc.optical.freeform_width.foundry_rule_id" in issues
    assert "drc.electrical.heater.foundry_width_rule" in issues
    assert "drc.electrical.pad_opening.foundry_size_um" in issues
    assert "lvs.foundry_metal_layers" in issues
    assert "lvs.foundry_via_contact_layers" in issues
    assert "lvs.verified" in issues


def test_missing_required_layer_fields_fail(tmp_path):
    payload = _filled()
    payload["layers"]["sin_core"]["foundry_name"] = ""
    payload["layers"]["tfln_slab"]["foundry_datatype"] = None
    payload["layers"]["heater"]["action"] = None
    payload["layers"]["rf_metal"]["verified"] = False
    payload["reserved"][0]["foundry_layer"] = None
    with pytest.raises(foundry_mapping.FoundryMappingError) as exc:
        foundry_mapping.validate_foundry_mapping(_write(tmp_path / "missing.yaml", payload))
    issues = _issues(exc)
    assert "layers.sin_core.foundry_name" in issues
    assert "layers.tfln_slab.foundry_datatype" in issues
    assert "layers.heater.action" in issues
    assert "layers.rf_metal.verified" in issues
    assert "reserved[0].foundry_layer" in issues


def test_layer_and_current_placeholders_must_match_local_configs(tmp_path):
    payload = _filled()
    payload["layers"]["sin_core"]["current_gds"] = [9, 0]
    payload["reserved"][0]["current_gds"] = [0, 1]
    payload["drc"]["optical"]["waveguide_gap"]["current_value_um"] = 0.251
    payload["drc"]["electrical"]["rf_metal"]["current_min_width_um"] = 4.1
    payload["drc"]["electrical"]["oxide_open"]["current_min_space_um"] = 1.0
    payload["drc"]["electrical"]["pad_opening"]["current_size_um"] = 39.0
    payload["lvs"]["current_metal_layers"] = ["heater"]
    payload["lvs"]["current_declared_nets"] = 81
    with pytest.raises(foundry_mapping.FoundryMappingError) as exc:
        foundry_mapping.validate_foundry_mapping(_write(tmp_path / "drift.yaml", payload))
    issues = _issues(exc)
    assert "layers.sin_core.current_gds" in issues
    assert "reserved[0].current_gds" in issues
    assert "drc.optical.waveguide_gap.current_value_um" in issues
    assert "drc.electrical.rf_metal.current_min_width_um" in issues
    assert "drc.electrical.oxide_open.current_min_space_um" in issues
    assert "drc.electrical.pad_opening.current_size_um" in issues
    assert "lvs.current_metal_layers" in issues
    assert "lvs.current_declared_nets" in issues


def test_empty_drc_and_lvs_foundry_fields_fail(tmp_path):
    payload = _filled()
    payload["drc"]["optical"]["freeform_width"]["foundry_rule_id"] = None
    payload["drc"]["optical"]["shorts_connectivity"]["foundry_check"] = ""
    payload["drc"]["electrical"]["heater"]["foundry_space_rule"] = None
    payload["drc"]["electrical"]["pad_opening"]["foundry_tolerance_um"] = None
    payload["lvs"]["foundry_metal_layers"] = []
    payload["lvs"]["foundry_source_netlist"] = " "
    payload["lvs"]["foundry_via_contact_layers"] = []
    payload["lvs"]["foundry_rule_id"] = None
    payload["lvs"]["verified"] = False
    with pytest.raises(foundry_mapping.FoundryMappingError) as exc:
        foundry_mapping.validate_foundry_mapping(_write(tmp_path / "empty_drc.yaml", payload))
    issues = _issues(exc)
    assert "drc.optical.freeform_width.foundry_rule_id" in issues
    assert "drc.optical.shorts_connectivity.foundry_check" in issues
    assert "drc.electrical.heater.foundry_space_rule" in issues
    assert "drc.electrical.pad_opening.foundry_tolerance_um" in issues
    assert "lvs.foundry_metal_layers" in issues
    assert "lvs.foundry_source_netlist" in issues
    assert "lvs.foundry_via_contact_layers" in issues
    assert "lvs.foundry_rule_id" in issues
    assert "lvs.verified" in issues


def test_cli_prints_pass_for_filled_mapping(tmp_path, capsys):
    path = _write(tmp_path / "filled.yaml", _filled())
    assert main(["foundry-mapping", str(path)]) == 0
    output = capsys.readouterr().out
    assert "PASS foundry mapping" in output
    assert "8 layer(s)" in output
    assert "4 electrical rule(s)" in output


def test_cli_prints_all_issues_in_one_run(tmp_path, capsys):
    payload = _filled()
    payload["layers"]["sin_core"]["foundry_layer"] = None
    payload["drc"]["electrical"]["heater"]["foundry_width_rule"] = None
    payload["lvs"]["foundry_rule_id"] = ""
    path = _write(tmp_path / "broken.yaml", payload)
    assert main(["foundry-mapping", str(path)]) == 1
    error = capsys.readouterr().err
    assert "3 issue(s)" in error
    assert "layers.sin_core.foundry_layer" in error
    assert "drc.electrical.heater.foundry_width_rule" in error
    assert "lvs.foundry_rule_id" in error
