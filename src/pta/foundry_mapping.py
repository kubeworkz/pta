"""Validate a filled foundry PDK mapping template against the local cards.

The template in ``configs/foundry_pdk_mapping.template.yaml`` starts with empty foundry
fields. Before those fields become a build card, every layer, optical rule, electrical rule
and LVS entry must be filled. The ``current_*`` fields must still match the local layer map,
electrical deck and optical DRC settings, so a filled mapping cannot drift away from the
layout it describes.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml

from .config import AcceleratorConfig, load_config
from .deck import Deck, load_deck
from .submission import LayerMap, load_map

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "pta.yaml"
TEMPLATE_PATH = REPO_ROOT / "configs" / "foundry_pdk_mapping.template.yaml"

#: Current PTA chip has one declared net per electrical pad.
CURRENT_DECLARED_NETS = 80


class FoundryMappingError(ValueError):
    """The filled mapping is incomplete or disagrees with the local cards."""

    def __init__(self, issues: list[str]):
        self.issues = list(issues)
        message = "foundry PDK mapping failed validation:"
        message += "".join(f"\n  - {issue}" for issue in self.issues)
        super().__init__(message)


def _same_pair(value: Any, expected: tuple[int, int]) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 2
        and all(isinstance(item, int) and not isinstance(item, bool) for item in value)
        and (int(value[0]), int(value[1])) == tuple(expected)
    )


def _same_number(value: Any, expected: float | int | None) -> bool:
    if expected is None:
        return value is None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if not math.isfinite(float(value)):
        return False
    return abs(float(value) - float(expected)) <= 1e-9


def _require_text(entry: dict[str, Any], key: str, where: str, issues: list[str]) -> None:
    value = entry.get(key)
    if not isinstance(value, str) or not value.strip():
        issues.append(f"{where}.{key} is required and must not be empty")


def _require_int(entry: dict[str, Any], key: str, where: str, issues: list[str]) -> None:
    value = entry.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        issues.append(f"{where}.{key} must be a non-negative integer, got {value!r}")


def _require_number(
    entry: dict[str, Any],
    key: str,
    where: str,
    issues: list[str],
    *,
    positive: bool = True,
) -> None:
    value = entry.get(key)
    valid = (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and (float(value) > 0.0 if positive else float(value) >= 0.0)
    )
    if not valid:
        bound = "positive" if positive else "non-negative"
        issues.append(f"{where}.{key} must be a {bound} number, got {value!r}")


def _require_rule(entry: dict[str, Any], key: str, where: str, issues: list[str]) -> None:
    value = entry.get(key)
    if isinstance(value, bool) or value is None:
        valid = False
    elif isinstance(value, str):
        valid = bool(value.strip())
    elif isinstance(value, (int, float)):
        valid = math.isfinite(float(value)) and float(value) > 0.0
    else:
        valid = False
    if not valid:
        issues.append(f"{where}.{key} is required and must not be empty")


def _require_layer_ref(entry: dict[str, Any], key: str, where: str, issues: list[str]) -> None:
    value = entry.get(key)
    if isinstance(value, bool) or value is None:
        valid = False
    elif isinstance(value, str):
        valid = bool(value.strip())
    elif isinstance(value, int):
        valid = value >= 0
    else:
        valid = False
    if not valid:
        issues.append(f"{where}.{key} is required and must not be empty")


def _require_verified(entry: dict[str, Any], where: str, issues: list[str]) -> None:
    if entry.get("verified") is not True:
        issues.append(f"{where}.verified must be true")


def _check_pair(
    entry: dict[str, Any],
    key: str,
    expected: tuple[int, int],
    where: str,
    issues: list[str],
) -> None:
    value = entry.get(key)
    if not _same_pair(value, expected):
        issues.append(
            f"{where}.{key} is {value!r}, but the local layer map has {list(expected)!r}"
        )


def _check_number(
    entry: dict[str, Any],
    key: str,
    expected: float | int | None,
    where: str,
    issues: list[str],
) -> None:
    value = entry.get(key)
    if not _same_number(value, expected):
        issues.append(f"{where}.{key} is {value!r}, but the local config has {expected!r}")


def _check_text(
    entry: dict[str, Any],
    key: str,
    expected: str,
    where: str,
    issues: list[str],
) -> None:
    value = entry.get(key)
    if value != expected:
        issues.append(f"{where}.{key} is {value!r}, but the local config has {expected!r}")


def _load_mapping(path: str | Path) -> dict[str, Any]:
    card = Path(path)
    if not card.is_file():
        raise FoundryMappingError([f"mapping file not found: {card}"])
    try:
        payload = yaml.safe_load(card.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise FoundryMappingError([f"{card} is not valid YAML: {exc}"]) from exc
    if not isinstance(payload, dict):
        raise FoundryMappingError([f"{card} is not a mapping"])
    return payload


def _validate_layers(
    payload: dict[str, Any], layer_map: LayerMap, issues: list[str]
) -> None:
    section = payload.get("layers")
    if not isinstance(section, dict):
        issues.append("layers must be a mapping")
        return

    local = {entry.name: entry for entry in layer_map.layers.values()}
    for name in sorted(set(section) - set(local)):
        issues.append(f"layers.{name} is not in the local layer map")
    for name, entry_local in local.items():
        where = f"layers.{name}"
        entry = section.get(name)
        if not isinstance(entry, dict):
            issues.append(f"{where} is missing or not a mapping")
            continue
        _check_pair(entry, "current_gds", entry_local.gds, where, issues)
        _require_int(entry, "foundry_layer", where, issues)
        _require_int(entry, "foundry_datatype", where, issues)
        _require_text(entry, "foundry_name", where, issues)
        _require_text(entry, "action", where, issues)
        _require_verified(entry, where, issues)


def _validate_reserved(
    payload: dict[str, Any], layer_map: LayerMap, issues: list[str]
) -> None:
    section = payload.get("reserved")
    if not isinstance(section, list) or not section:
        issues.append("reserved must be a non-empty list")
        return

    local_pairs = set(layer_map.reserved)
    seen: set[tuple[int, int]] = set()
    for index, entry in enumerate(section):
        where = f"reserved[{index}]"
        if not isinstance(entry, dict):
            issues.append(f"{where} is not a mapping")
            continue
        pair = entry.get("current_gds")
        if isinstance(pair, list) and len(pair) == 2:
            key = tuple(pair)
            if key in local_pairs:
                if key in seen:
                    issues.append(f"{where}.current_gds duplicates {list(key)!r}")
                seen.add(key)  # type: ignore[arg-type]
            else:
                issues.append(
                    f"{where}.current_gds is {pair!r}, but the local reserved layers are "
                    f"{[list(item) for item in sorted(local_pairs)]!r}"
                )
        else:
            issues.append(
                f"{where}.current_gds must be [layer, datatype], got {pair!r}"
            )
        if entry.get("must_remain_empty") is not True:
            issues.append(f"{where}.must_remain_empty must be true")
        _require_int(entry, "foundry_layer", where, issues)
        _require_int(entry, "foundry_datatype", where, issues)
        _require_verified(entry, where, issues)

    missing = sorted(local_pairs - seen)
    if missing:
        issues.append(
            "reserved is missing local reserved layer(s): "
            + ", ".join(str(list(pair)) for pair in missing)
        )


def _validate_optical_foundry(
    name: str, entry: dict[str, Any], where: str, issues: list[str]
) -> None:
    _require_text(entry, "foundry_rule_id", where, issues)
    if name == "shorts_connectivity":
        _require_text(entry, "foundry_check", where, issues)
    else:
        _require_number(entry, "foundry_value_um", where, issues)
    _require_text(entry, "action", where, issues)
    _require_verified(entry, where, issues)


def _validate_optical(
    payload: dict[str, Any], cfg: AcceleratorConfig, issues: list[str]
) -> None:
    drc = payload.get("drc")
    if not isinstance(drc, dict):
        issues.append("drc must be a mapping")
        return
    optical = drc.get("optical")
    if not isinstance(optical, dict):
        issues.append("drc.optical must be a mapping")
        return

    expected = {
        "freeform_width": ("current_value_um", cfg.drc_freeform_um),
        "freeform_gap": ("current_value_um", cfg.drc_freeform_um),
        "freeform_opening": ("current_radius_um", 0.5 * cfg.drc_freeform_um),
        "waveguide_width": ("current_value_um", cfg.drc_min_width),
        "waveguide_gap": ("current_value_um", cfg.drc_min_gap),
        "cross_reference_spacing": ("current_joint_width_um", cfg.wg_width),
        "port_landing": ("current_limit_um", cfg.stub_landing_em_max_um),
    }
    expected_keys = set(expected) | {"shorts_connectivity"}
    for name in sorted(set(optical) - expected_keys):
        issues.append(f"drc.optical.{name} is not a local optical rule")
    for name, (field, value) in expected.items():
        where = f"drc.optical.{name}"
        entry = optical.get(name)
        if not isinstance(entry, dict):
            issues.append(f"{where} is missing or not a mapping")
            continue
        _check_number(entry, field, value, where, issues)
        _validate_optical_foundry(name, entry, where, issues)

    where = "drc.optical.shorts_connectivity"
    entry = optical.get("shorts_connectivity")
    if not isinstance(entry, dict):
        issues.append(f"{where} is missing or not a mapping")
    else:
        _require_text(entry, "current_check", where, issues)
        _validate_optical_foundry("shorts_connectivity", entry, where, issues)


def _validate_electrical(
    payload: dict[str, Any], deck: Deck, issues: list[str]
) -> None:
    drc = payload.get("drc")
    if not isinstance(drc, dict):
        return  # already reported by _validate_optical
    electrical = drc.get("electrical")
    if not isinstance(electrical, dict):
        issues.append("drc.electrical must be a mapping")
        return

    expected_keys = set(deck.layers) | {"pad_opening"}
    for name in sorted(set(electrical) - expected_keys):
        issues.append(f"drc.electrical.{name} is not a local electrical rule")
    for name, rule in deck.layers.items():
        where = f"drc.electrical.{name}"
        entry = electrical.get(name)
        if not isinstance(entry, dict):
            issues.append(f"{where} is missing or not a mapping")
            continue
        _check_pair(entry, "current_gds", rule.gds, where, issues)
        _check_number(entry, "current_min_width_um", rule.min_width_um, where, issues)
        _check_number(entry, "current_min_space_um", rule.min_space_um, where, issues)
        _check_number(entry, "current_min_pad_um", rule.min_pad_um, where, issues)
        _require_layer_ref(entry, "foundry_layer", where, issues)
        _require_rule(entry, "foundry_width_rule", where, issues)
        _require_rule(entry, "foundry_space_rule", where, issues)
        _require_rule(entry, "foundry_pad_rule", where, issues)
        _require_verified(entry, where, issues)

    where = "drc.electrical.pad_opening"
    pad = electrical.get("pad_opening")
    if not isinstance(pad, dict):
        issues.append(f"{where} is missing or not a mapping")
        return
    _check_text(pad, "current_opening_layer", deck.pad.opening_layer, where, issues)
    _check_number(pad, "current_size_um", deck.pad.size_um, where, issues)
    _check_number(pad, "current_tolerance_um", deck.pad.tolerance_um, where, issues)
    _require_text(pad, "foundry_opening_layer", where, issues)
    _require_number(pad, "foundry_size_um", where, issues)
    _require_number(pad, "foundry_tolerance_um", where, issues)
    _require_verified(pad, where, issues)


def _validate_lvs(
    payload: dict[str, Any], deck: Deck, issues: list[str]
) -> None:
    lvs = payload.get("lvs")
    if not isinstance(lvs, dict):
        issues.append("lvs must be a mapping")
        return

    e_where = "lvs.current_metal_layers"
    if lvs.get("current_metal_layers") != list(deck.lvs_layers):
        issues.append(
            f"{e_where} is {lvs.get('current_metal_layers')!r}, but the local deck has "
            f"{list(deck.lvs_layers)!r}"
        )
    _check_number(
        lvs,
        "current_declared_nets",
        CURRENT_DECLARED_NETS,
        "lvs",
        issues,
    )

    foundry_metal = lvs.get("foundry_metal_layers")
    if (
        not isinstance(foundry_metal, list)
        or not foundry_metal
        or not all(isinstance(name, str) and name.strip() for name in foundry_metal)
    ):
        issues.append(
            "lvs.foundry_metal_layers is required and must be a non-empty list of layer names"
        )
    _require_text(lvs, "foundry_source_netlist", "lvs", issues)
    foundry_via = lvs.get("foundry_via_contact_layers")
    if (
        not isinstance(foundry_via, list)
        or not foundry_via
        or not all(isinstance(name, str) and name.strip() for name in foundry_via)
    ):
        issues.append(
            "lvs.foundry_via_contact_layers is required and must be a non-empty list "
            "of layer names (use e.g. ['none'] if the stack has none)"
        )
    _require_text(lvs, "foundry_rule_id", "lvs", issues)
    _require_verified(lvs, "lvs", issues)


def validate_foundry_mapping(
    path: str | Path,
    *,
    cfg: AcceleratorConfig | None = None,
    config_path: str | Path | None = None,
    layer_map_path: str | Path | None = None,
    deck_path: str | Path | None = None,
) -> dict[str, Any]:
    """Check a filled mapping template and return a small pass report.

    Raises :class:`FoundryMappingError` with every missing or mismatched field. The local
    cards can be overridden in tests; by default they are ``configs/pta.yaml``,
    ``configs/layer_map.yaml`` and ``configs/electrical_deck.yaml``. Pass ``cfg`` when the
    caller already loaded the configuration, so CLI overrides are respected.
    """
    payload = _load_mapping(path)
    try:
        resolved_cfg = cfg if cfg is not None else load_config(
            CONFIG_PATH if config_path is None else config_path
        )
        layer_map = load_map(layer_map_path)
        deck = load_deck(deck_path)
    except (OSError, ValueError) as exc:
        raise FoundryMappingError([str(exc)]) from exc

    issues: list[str] = []
    _validate_layers(payload, layer_map, issues)
    _validate_reserved(payload, layer_map, issues)
    _validate_optical(payload, resolved_cfg, issues)
    _validate_electrical(payload, deck, issues)
    _validate_lvs(payload, deck, issues)

    if issues:
        raise FoundryMappingError(issues)
    return {
        "file": str(path),
        "passes": True,
        "layers_checked": len(layer_map.layers),
        "reserved_checked": len(layer_map.reserved),
        "optical_rules_checked": 8,
        "electrical_rules_checked": len(deck.layers) + 1,
        "lvs_checked": True,
    }
