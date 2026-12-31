from __future__ import annotations

from pathlib import Path

import yaml

from pta import pdk

ROOT = Path(__file__).resolve().parents[1]


def _load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_foundry_pdk_mapping_template_matches_local_cards(cfg):
    template = _load_yaml(ROOT / "configs" / "foundry_pdk_mapping.template.yaml")
    layer_map = _load_yaml(ROOT / "configs" / "layer_map.yaml")
    deck = _load_yaml(ROOT / "configs" / "electrical_deck.yaml")

    assert template["status"] == "template"
    assert set(template["layers"]) == set(layer_map["layers"])
    for name, local in layer_map["layers"].items():
        assert template["layers"][name]["current_gds"] == local["gds"]

    reserved = template["reserved"][0]
    assert reserved["current_gds"] == layer_map["reserved"][0]["gds"]
    assert reserved["must_remain_empty"] is True

    port = template["port_spec"]
    assert port["name"] == pdk.PORT_SPEC
    assert port["current_width_um"] == cfg.wg_width
    assert port["current_detection_width_um"] == (
        cfg.wg_width + 2.0 * pdk.PORT_MARGIN_UM
    )
    assert port["current_polarization"] == "TE"

    optical = template["drc"]["optical"]
    assert optical["freeform_width"]["current_value_um"] == cfg.drc_freeform_um
    assert optical["freeform_gap"]["current_value_um"] == cfg.drc_freeform_um
    assert optical["freeform_opening"]["current_radius_um"] == (
        0.5 * cfg.drc_freeform_um
    )
    assert optical["waveguide_width"]["current_value_um"] == cfg.drc_min_width
    assert optical["waveguide_gap"]["current_value_um"] == cfg.drc_min_gap
    assert optical["cross_reference_spacing"]["current_joint_width_um"] == cfg.wg_width
    assert optical["port_landing"]["current_limit_um"] == cfg.stub_landing_em_max_um

    electrical = template["drc"]["electrical"]
    assert set(electrical) == set(deck["drc"]["layers"]) | {"pad_opening"}
    for name, rule in deck["drc"]["layers"].items():
        mapped = electrical[name]
        assert mapped["current_gds"] == rule["gds"]
        assert mapped["current_min_width_um"] == rule["min_width_um"]
        assert mapped["current_min_space_um"] == rule["min_space_um"]
        assert mapped["current_min_pad_um"] == rule["min_pad_um"]

    pad = electrical["pad_opening"]
    assert pad["current_opening_layer"] == deck["pad"]["opening_layer"]
    assert pad["current_size_um"] == deck["pad"]["size_um"]
    assert pad["current_tolerance_um"] == deck["pad"]["tolerance_um"]

    assert template["lvs"]["current_metal_layers"] == deck["lvs"]["layers"]
    assert template["lvs"]["current_declared_nets"] == 80
