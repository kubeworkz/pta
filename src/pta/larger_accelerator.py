"""Larger-accelerator plan: HBM-class memory, on-chip LO distribution and tighter thermal control.

The golden build (``configs/pta.yaml``) is 4 lanes, 3 comb lines and 25 GBd. This module
plans the first larger step from ``configs/larger_accelerator.yaml``: 16 lanes, 8 comb
lines and 40 GBd. It computes every scale figure with ``metrics.evaluate`` and
``layout.die_envelope_um``, then checks three additions the larger build needs:

* **scale** — the selected build is larger than the base configuration, gives its TOPS,
  power, efficiency, ENOB and die envelope on the model, and sits inside the power and
  area limits from ``configs/throughput_options.yaml``. Every figure is a model output
  at the assumed baud rate, not a measurement.
* **memory** — the raw input and output streams from the stage-2 converter rules are
  compared with the memory options in the card. The stage-2 local DRAM and HBM3-class
  placeholders do not carry this larger build; the selected faster HBM-class option
  must fit the shared raw stream. Capacity, hold time and power stay local placeholders.
* **lo_distribution** — one on-chip 1xN MMI star splitter, fed by one LO feedthrough
  fibre, replaces the N off-chip LO fibres. The split amplitude, excess loss and launch
  power come from ``smodels.lo_splitter_model`` and ``pta.cpo``, so the plan does not
  restate a second loss model. The splitter column faces the hybrid ports and keeps the
  lane order, so the fan-out stays crossing free in plan.
* **thermal** — the plan sets a lower optics target than the base point, checks its
  headroom to the stage-3 feedthrough face limit, keeps the control tolerance inside its
  local maximum, reads the operating-point trim reach from ``cpo.thermal_budget``, and
  compares the model plus local card power with a local cooling capacity. Transient,
  crosstalk, sensor accuracy and cooling hardware remain unmodelled and stated as null.
* **architecture** — the required block list must be exactly the blocks the PTA uses:
  photonic compute, converters, driver/TIA, clock, control, host link, memory interface,
  LO splitter and thermal loop. GPU-only blocks the PTA does not use (tensor or shader
  cores, caches, rasterizer, display/media and ray tracing) are listed as excluded; a
  missing PTA block, an extra block or a copied GPU block fails the check.

``status: local`` travels with the report: the scale, memory options, LO placement and
thermal numbers are local planning choices, and no larger chip, memory stack, splitter
layout or cooling part exists.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from . import cpo as cpo_module
from . import laser_tile as laser_tile_module
from . import layout as layout_module
from . import metrics as metrics_module
from . import module_card as module_card_module
from . import smodels as smodels_module
from . import throughput as throughput_module
from .config import AcceleratorConfig

SCHEMA = "pta-larger-accelerator/1"

#: The shipped larger-accelerator card. Resolved against the repository.
REPO_ROOT = Path(__file__).resolve().parents[2]
CARD_PATH = REPO_ROOT / "configs" / "larger_accelerator.yaml"


class LargerAcceleratorError(ValueError):
    """The card or the configuration cannot be read as this module needs."""


@dataclass(frozen=True)
class ScaleRule:
    lanes: int
    lines: int
    baud_ghz: float


@dataclass(frozen=True)
class MemoryOption:
    name: str
    where: str
    bandwidth_gb_s: float
    capacity_gb: float
    power_w: float


@dataclass(frozen=True)
class MemoryRule:
    selected: str
    options: tuple[MemoryOption, ...]


@dataclass(frozen=True)
class LoRule:
    topology: str
    input_fibres: int
    placement: str


@dataclass(frozen=True)
class ThermalRule:
    optics_target_c: float
    control_tolerance_k: float
    max_tolerance_k: float
    min_headroom_k: float
    zones: str
    cooling_capacity_w: float


@dataclass(frozen=True)
class ArchitectureRule:
    required_blocks: tuple[str, ...]
    excluded_gpu_blocks: tuple[str, ...]


@dataclass(frozen=True)
class LargerAcceleratorCard:
    name: str
    status: str
    source: str
    scale: ScaleRule
    memory: MemoryRule
    lo_distribution: LoRule
    thermal_control: ThermalRule
    architecture: ArchitectureRule


#: The blocks the PTA actually uses at this scale. The card must list these and no others.
PTA_REQUIRED_BLOCKS = (
    "photonic_core",
    "mzm_bank",
    "ring_mux_bank",
    "homodyne_hybrids",
    "photodiodes",
    "lane_heaters",
    "dac_array",
    "adc_array",
    "driver_amplifiers",
    "tia_receivers",
    "clock",
    "control_mcu",
    "host_link",
    "memory_interface",
    "on_chip_lo_splitter",
    "thermal_control_loop",
)

#: The local splitter topology and hybrid placement the plan supports.
_LO_TOPOLOGIES = ("on_chip_mmi_star",)
_LO_PLACEMENTS = ("hybrid_column_faces_splitter",)
_THERMAL_ZONES = ("per_lane",)


def _positive_int(value: Any, where: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise LargerAcceleratorError(
            f"{where} must be a whole number of at least {minimum}, got {value!r}"
        )
    return int(value)


def _positive_number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0.0:
        raise LargerAcceleratorError(f"{where} must be a positive number, got {value!r}")
    return float(value)


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LargerAcceleratorError(f"{where} must be a non-empty string, got {value!r}")
    return value.strip()


def _text_list(value: Any, where: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise LargerAcceleratorError(f"{where} must be a non-empty list")
    items = tuple(_text(item, f"{where}[{index}]") for index, item in enumerate(value))
    if len(set(items)) != len(items):
        raise LargerAcceleratorError(f"{where} has a duplicate entry: {items!r}")
    return items


def load_card(path: str | Path | None = None) -> LargerAcceleratorCard:
    """Read and check the larger-accelerator card."""
    card_path = CARD_PATH if path is None else Path(path)
    if not card_path.is_file():
        raise LargerAcceleratorError(f"larger accelerator card not found: {card_path}")
    try:
        payload = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise LargerAcceleratorError(f"card {card_path} is not valid YAML: {exc}") from exc
    if not isinstance(payload, dict):
        raise LargerAcceleratorError(f"card {card_path} is not a mapping")

    try:
        scale_raw = payload["scale"]
        memory_raw = payload["memory"]
        lo_raw = payload["lo_distribution"]
        thermal_raw = payload["thermal_control"]
        architecture_raw = payload["architecture"]

        options: list[MemoryOption] = []
        for index, entry in enumerate(memory_raw["options"]):
            where = f"memory.options[{index}]"
            options.append(
                MemoryOption(
                    name=_text(entry["name"], f"{where}.name"),
                    where=_text(entry["where"], f"{where}.where"),
                    bandwidth_gb_s=_positive_number(
                        entry["bandwidth_gb_s"], f"{where}.bandwidth_gb_s"
                    ),
                    capacity_gb=_positive_number(
                        entry["capacity_gb"], f"{where}.capacity_gb"
                    ),
                    power_w=_positive_number(entry["power_w"], f"{where}.power_w"),
                )
            )
        parsed = LargerAcceleratorCard(
            name=_text(payload["name"], "name"),
            status=_text(payload["status"], "status"),
            source=str(payload.get("source", "")).strip(),
            scale=ScaleRule(
                lanes=_positive_int(scale_raw["lanes"], "scale.lanes"),
                lines=_positive_int(scale_raw["lines"], "scale.lines"),
                baud_ghz=_positive_number(scale_raw["baud_ghz"], "scale.baud_ghz"),
            ),
            memory=MemoryRule(
                selected=_text(memory_raw["selected"], "memory.selected"),
                options=tuple(options),
            ),
            lo_distribution=LoRule(
                topology=_text(lo_raw["topology"], "lo_distribution.topology"),
                input_fibres=_positive_int(
                    lo_raw["input_fibres"], "lo_distribution.input_fibres"
                ),
                placement=_text(lo_raw["placement"], "lo_distribution.placement"),
            ),
            thermal_control=ThermalRule(
                optics_target_c=_positive_number(
                    thermal_raw["optics_target_c"], "thermal_control.optics_target_c"
                ),
                control_tolerance_k=_positive_number(
                    thermal_raw["control_tolerance_k"],
                    "thermal_control.control_tolerance_k",
                ),
                max_tolerance_k=_positive_number(
                    thermal_raw["max_tolerance_k"], "thermal_control.max_tolerance_k"
                ),
                min_headroom_k=_positive_number(
                    thermal_raw["min_headroom_k"], "thermal_control.min_headroom_k"
                ),
                zones=_text(thermal_raw["zones"], "thermal_control.zones"),
                cooling_capacity_w=_positive_number(
                    thermal_raw["cooling_capacity_w"],
                    "thermal_control.cooling_capacity_w",
                ),
            ),
            architecture=ArchitectureRule(
                required_blocks=_text_list(
                    architecture_raw["required_blocks"],
                    "architecture.required_blocks",
                ),
                excluded_gpu_blocks=_text_list(
                    architecture_raw["excluded_gpu_blocks"],
                    "architecture.excluded_gpu_blocks",
                ),
            ),
        )
    except KeyError as exc:
        raise LargerAcceleratorError(
            f"card {card_path} has no {exc.args[0]!r} entry"
        ) from exc

    names = [option.name for option in parsed.memory.options]
    if not names:
        raise LargerAcceleratorError("memory.options must list at least one option")
    if len(set(names)) != len(names):
        raise LargerAcceleratorError(f"memory.options has duplicate names: {names!r}")
    if parsed.memory.selected not in names:
        raise LargerAcceleratorError(
            f"memory.selected is {parsed.memory.selected!r}, not one of {names!r}"
        )
    if parsed.lo_distribution.topology not in _LO_TOPOLOGIES:
        raise LargerAcceleratorError(
            f"lo_distribution.topology must be one of {list(_LO_TOPOLOGIES)}, got "
            f"{parsed.lo_distribution.topology!r}"
        )
    if parsed.lo_distribution.input_fibres != 1:
        raise LargerAcceleratorError(
            "lo_distribution.input_fibres must be 1: one feedthrough fibre feeds the "
            "on-chip splitter"
        )
    if parsed.lo_distribution.placement not in _LO_PLACEMENTS:
        raise LargerAcceleratorError(
            f"lo_distribution.placement must be one of {list(_LO_PLACEMENTS)}, got "
            f"{parsed.lo_distribution.placement!r}"
        )
    if parsed.thermal_control.zones not in _THERMAL_ZONES:
        raise LargerAcceleratorError(
            f"thermal_control.zones must be one of {list(_THERMAL_ZONES)}, got "
            f"{parsed.thermal_control.zones!r}"
        )
    overlap = sorted(
        set(parsed.architecture.required_blocks)
        & set(parsed.architecture.excluded_gpu_blocks)
    )
    if overlap:
        raise LargerAcceleratorError(
            f"architecture lists {overlap} as both required and excluded"
        )
    return parsed


def _check(check: str, passes: bool, detail: str) -> dict[str, Any]:
    return {"check": check, "passes": bool(passes), "detail": detail}


def _comb(cfg: AcceleratorConfig, count: int) -> tuple[float, ...]:
    """A comb of ``count`` lines on the build's own wavelength grid."""
    start = float(cfg.wavelengths_um[0])
    step = (
        float(cfg.wavelengths_um[1] - cfg.wavelengths_um[0])
        if len(cfg.wavelengths_um) > 1
        else 0.005
    )
    return tuple(round(start + step * index, 6) for index in range(count))


def scaled_config(cfg: AcceleratorConfig, card: LargerAcceleratorCard) -> AcceleratorConfig:
    """The build configuration for the plan's lane count, comb lines and baud rate."""
    wavelengths = _comb(cfg, card.scale.lines)
    return cfg.with_overrides(
        N=card.scale.lanes,
        wavelengths_um=wavelengths,
        baud_ghz=card.scale.baud_ghz,
    )


def build(
    cfg: AcceleratorConfig,
    card: LargerAcceleratorCard,
    module_card: module_card_module.ModuleCard | None = None,
    tile_card: laser_tile_module.LaserTileCard | None = None,
    throughput_card: throughput_module.ThroughputCard | None = None,
) -> dict[str, Any]:
    """Assemble the larger-accelerator plan and check its five parts."""
    stage2 = module_card if module_card is not None else module_card_module.load_card()
    tile = tile_card if tile_card is not None else laser_tile_module.load_card()
    limits_card = (
        throughput_card if throughput_card is not None else throughput_module.load_card()
    )

    wavelengths = _comb(cfg, card.scale.lines)
    scaled_cfg = scaled_config(cfg, card)
    system = metrics_module.evaluate(scaled_cfg, variation=False)
    envelope = layout_module.die_envelope_um(scaled_cfg)
    width_mm = float(envelope["width_um"]) / 1000.0
    height_mm = float(envelope["height_um"]) / 1000.0
    area_mm2 = width_mm * height_mm
    dies = layout_module.dies_per_wafer(width_mm, height_mm)

    n, k = scaled_cfg.N, scaled_cfg.K
    baud = float(scaled_cfg.baud_ghz)
    power_w = float(system["power_w"]["total"])
    tops = float(system["tops"])
    tops_per_w = float(system["tops_per_w"])
    power_limit_w = float(limits_card.power_limit_w)
    area_limit_mm2 = float(limits_card.area_limit_mm2)

    # -- scale -------------------------------------------------------------------------
    scale_problems: list[str] = []
    if not (n > cfg.N or k > cfg.K or baud > cfg.baud_ghz):
        scale_problems.append(
            f"selected build ({n} lanes, {k} lines, {baud:g} GBd) is not larger than the "
            f"base configuration ({cfg.N} lanes, {cfg.K} lines, {cfg.baud_ghz:g} GBd)"
        )
    if power_w > power_limit_w + 1e-9:
        scale_problems.append(
            f"model power {power_w:.2f} W exceeds the {power_limit_w:g} W limit"
        )
    if area_mm2 > area_limit_mm2 + 1e-9:
        scale_problems.append(
            f"die envelope {area_mm2:.2f} mm2 exceeds the {area_limit_mm2:g} mm2 limit"
        )
    scale_detail = (
        f"{n} lanes x {k} lines at {baud:g} GBd: {tops:.2f} TOPS, {power_w:.2f} W, "
        f"{tops_per_w:.2f} TOPS/W, ENOB {float(system['enob_bits']):.2f} bits; "
        f"die {width_mm:.2f} x {height_mm:.2f} mm = {area_mm2:.2f} mm2 "
        f"({dies} gross dies per 200 mm wafer); limits {power_limit_w:g} W / "
        f"{area_limit_mm2:g} mm2; model output at the assumed {baud:g} GBd, not a "
        "measurement"
    )
    scale_check = _check(
        "scale",
        not scale_problems,
        "; ".join(scale_problems[:3]) if scale_problems else scale_detail,
    )
    scale_report = {
        "lanes": n,
        "lines": k,
        "baud_ghz": baud,
        "wavelengths_um": list(wavelengths),
        "tops": tops,
        "power_w": power_w,
        "power_breakdown_w": system["power_w"],
        "tops_per_w": tops_per_w,
        "energy_per_mac_fj": float(system["energy_per_mac_fj"]),
        "snr_db": float(system["snr_db"]),
        "enob_bits": float(system["enob_bits"]),
        "die_width_mm": width_mm,
        "die_height_mm": height_mm,
        "die_area_mm2": area_mm2,
        "dies_per_200mm_wafer": dies,
        "limits": {
            "power_w": power_limit_w,
            "area_mm2": area_limit_mm2,
            "source": "configs/throughput_options.yaml",
        },
        "model": f"model output at the assumed {baud:g} GBd, not a measurement",
        "problems": scale_problems,
    }

    # -- memory ------------------------------------------------------------------------
    memory_problems: list[str] = []
    dac_bits = int(stage2.converters.dac_bits)
    adc_bits = int(stage2.converters.adc_bits)
    dac_channels = n * k
    adc_channels = n * k if stage2.converters.adc_architecture == "per_line" else n
    raw_input_gb_s = dac_channels * baud * dac_bits / 8.0
    raw_output_gb_s = adc_channels * baud * adc_bits / 8.0
    raw_total_gb_s = raw_input_gb_s + raw_output_gb_s
    raw_per_direction_gb_s = max(raw_input_gb_s, raw_output_gb_s)
    weights_bytes = n * n * k * dac_bits / 8.0
    symbol_bytes = (dac_channels * dac_bits + adc_channels * adc_bits) / 8.0

    options_payload: list[dict[str, Any]] = []
    by_name: dict[str, dict[str, Any]] = {}
    for option in card.memory.options:
        entry = {
            "name": option.name,
            "where": option.where,
            "bandwidth_gb_s": option.bandwidth_gb_s,
            "capacity_gb": option.capacity_gb,
            "power_w": option.power_w,
            "topology": "shared",
            "required_gb_s": raw_total_gb_s,
            "fits": option.bandwidth_gb_s + 1e-9 >= raw_total_gb_s,
            "capacity_seconds_at_full_rate": (
                option.capacity_gb / raw_total_gb_s if raw_total_gb_s > 0.0 else None
            ),
            "source": "local placeholder",
        }
        options_payload.append(entry)
        by_name[option.name] = entry
    selected = by_name[card.memory.selected]
    if not selected["fits"]:
        memory_problems.append(
            f"selected {selected['name']}: {selected['bandwidth_gb_s']:g} GB/s shared is "
            f"below the {raw_total_gb_s:g} GB/s raw input plus output stream"
        )
    if selected["capacity_gb"] * 1e9 + 1e-9 < weights_bytes:
        memory_problems.append(
            f"selected {selected['name']}: {selected['capacity_gb']:g} GB does not hold "
            f"the {weights_bytes:g} B weight set"
        )
    memory_detail = (
        f"selected {selected['name']}: {selected['bandwidth_gb_s']:g} GB/s shared covers "
        f"{raw_total_gb_s:g} GB/s raw I/O ({raw_input_gb_s:g} in + {raw_output_gb_s:g} "
        f"out); capacity {selected['capacity_gb']:g} GB holds "
        f"{selected['capacity_seconds_at_full_rate'] * 1000.0:.2f} ms at full rate; "
        f"memory power {selected['power_w']:.3f} W is a local placeholder; "
        + (
            "; ".join(memory_problems[:3])
            if memory_problems
            else "other options: "
            + ", ".join(
                f"{entry['name']} {'fits' if entry['fits'] else 'does not fit'}"
                for entry in options_payload
                if entry["name"] != selected["name"]
            )
            + "; no HBM PHY, controller or stack exists"
        )
    )
    memory_check = _check("memory", not memory_problems, memory_detail)
    memory_report = {
        "selected": selected["name"],
        "raw_input_gb_s": raw_input_gb_s,
        "raw_output_gb_s": raw_output_gb_s,
        "raw_io_gb_s": raw_total_gb_s,
        "raw_per_direction_gb_s": raw_per_direction_gb_s,
        "converter_rule": (
            f"{dac_channels} DAC and {adc_channels} ADC channels at {dac_bits}/{adc_bits} "
            f"bits from configs/module_card.yaml ({stage2.converters.adc_architecture})"
        ),
        "options": options_payload,
        "selected_option": selected,
        "weights_bytes": weights_bytes,
        "symbol_bytes": symbol_bytes,
        "power_w": selected["power_w"],
        "note": "memory options, capacity and power are local placeholders, not vendor parts",
        "problems": memory_problems,
    }

    # -- on-chip LO distribution -------------------------------------------------------
    lo_problems: list[str] = []
    cpo_payload = cpo_module.build(scaled_cfg)
    per_output_mw = float(cpo_payload["budget"]["launch_mw_per_lo_port"])
    splitter_model = smodels_module.lo_splitter_model(
        scaled_cfg, n, scaled_cfg.freqs_hz
    )
    keys = splitter_model.keys
    amplitudes = []
    for index in range(n):
        key = keys[(f"LO_IN@0", f"LO_OUT_{index}@0")]
        amplitudes.append(abs(complex(splitter_model.s_array[key, 0])))
    if max(amplitudes) - min(amplitudes) > 1e-12:
        lo_problems.append("splitter outputs do not have equal amplitude")
    transmission = amplitudes[0] ** 2
    splitting_loss_db = 10.0 * math.log10(n)
    excess_loss_db = -10.0 * math.log10(max(transmission * n, 1e-30))
    total_loss_db = splitting_loss_db + excess_loss_db
    input_launch_mw = per_output_mw / transmission
    output_total_mw = per_output_mw * n
    if input_launch_mw + 1e-9 < output_total_mw:
        lo_problems.append("splitter input launch is below the sum of its outputs")
    if excess_loss_db <= 0.0:
        lo_problems.append("splitter model has no positive excess loss")
    if n < 2:
        lo_problems.append("on-chip LO splitter needs at least two lanes")
    if card.lo_distribution.placement != "hybrid_column_faces_splitter":
        lo_problems.append(
            "splitter placement does not face the hybrid column, so crossing-free "
            "fan-out is not claimed"
        )
    signal_inputs = n * k
    lo_input_fibres = card.lo_distribution.input_fibres
    detector_planes = 2 * n
    feedthrough_fibres = signal_inputs + lo_input_fibres
    optical_ports = signal_inputs + lo_input_fibres + detector_planes
    off_chip_lo_fibres = n
    removed_fibres = off_chip_lo_fibres - lo_input_fibres
    if abs((feedthrough_fibres - (signal_inputs + 1))) > 1e-9:
        lo_problems.append("feedthrough fibre count does not match one LO input")
    lo_detail = (
        f"on-chip 1x{n} MMI star splitter; {lo_input_fibres} LO feedthrough fibre replaces "
        f"{off_chip_lo_fibres} off-chip LO fibres ({removed_fibres} fewer); split loss "
        f"{splitting_loss_db:.2f} dB + excess {excess_loss_db:.3f} dB = "
        f"{total_loss_db:.2f} dB from smodels.lo_splitter_model; per-output launch "
        f"{per_output_mw:.2f} mW, input {input_launch_mw:.2f} mW; "
        f"{feedthrough_fibres} feedthrough fibres and {optical_ports} optical ports "
        f"({signal_inputs} signal + {lo_input_fibres} LO + {detector_planes} on-die "
        f"detector planes); placement {card.lo_distribution.placement}; lane order kept; "
        + ("ok" if not lo_problems else "; ".join(lo_problems[:3]))
    )
    lo_check = _check("lo_distribution", not lo_problems, lo_detail)
    lo_report = {
        "topology": card.lo_distribution.topology,
        "splitter": f"1x{n} MMI star coupler (standalone block model)",
        "placement": card.lo_distribution.placement,
        "input_fibres": lo_input_fibres,
        "outputs": n,
        "output_order": "matches lane order",
        "amplitudes_equal": max(amplitudes) - min(amplitudes) <= 1e-12,
        "splitting_loss_db": splitting_loss_db,
        "excess_loss_db": excess_loss_db,
        "total_loss_db": total_loss_db,
        "per_output_launch_mw": per_output_mw,
        "output_optical_total_mw": output_total_mw,
        "input_launch_mw": input_launch_mw,
        "off_chip_lo_fibres_replaced": off_chip_lo_fibres,
        "feedthrough_fibres_removed": removed_fibres,
        "signal_inputs": signal_inputs,
        "detector_planes": detector_planes,
        "feedthrough_fibres": feedthrough_fibres,
        "optical_ports": optical_ports,
        "external_lo_baseline_ports": int(cpo_payload["counts"]["optical_ports"]),
        "model": "loss and launch from smodels.lo_splitter_model and pta.cpo",
        "note": (
            "fan-out geometry plan; pta larger-layout draws the local bank and splitter "
            "fan-out GDS, not a foundry DRC or measured layout"
        ),
        "problems": lo_problems,
    }

    # -- thermal control ---------------------------------------------------------------
    thermal_problems: list[str] = []
    thermal_rule = card.thermal_control
    base_target_c = float(cfg.optics_temperature_c)
    target_c = thermal_rule.optics_target_c
    face_limit_c = float(tile.feedthrough.max_temperature_c)
    headroom_k = face_limit_c - target_c
    heater_channels = 2 * n * k + 3 * n
    trim_power_w = float(system["power_w"]["thermal_tuning"])
    expected_trim_w = heater_channels * float(scaled_cfg.trim_budget_mw) * 1e-3
    tile_laser_w = float(system["power_w"]["laser"])
    tile_waste_heat_w = tile_laser_w * (1.0 - float(scaled_cfg.laser_wpe))
    zones = n if thermal_rule.zones == "per_lane" else 0
    sensors = zones
    thermal_cfg = scaled_cfg.with_overrides(optics_temperature_c=target_c)
    cpo_thermal = cpo_module.thermal_budget(thermal_cfg)
    local_tia_w = n * float(stage2.power.tia_mw_per_pair) * 1e-3
    local_clock_w = float(stage2.power.clock_w)
    local_control_w = float(stage2.power.control_mcu_w)
    local_host_w = float(stage2.power.host_link_w)
    memory_power_w = float(selected["power_w"])
    local_power = {
        "tia_w": local_tia_w,
        "clock_w": local_clock_w,
        "control_mcu_w": local_control_w,
        "host_link_w": local_host_w,
        "memory_interface_w": memory_power_w,
    }
    local_total_w = sum(local_power.values())
    card_power_w = power_w + local_total_w
    cooling_capacity_w = thermal_rule.cooling_capacity_w

    if target_c >= base_target_c:
        thermal_problems.append(
            f"optics target {target_c:g} C is not below the base optics target "
            f"{base_target_c:g} C, so it is not tighter thermal control"
        )
    if target_c > face_limit_c + 1e-9:
        thermal_problems.append(
            f"optics target {target_c:g} C exceeds the feedthrough face limit "
            f"{face_limit_c:g} C"
        )
    if headroom_k + 1e-9 < thermal_rule.min_headroom_k:
        thermal_problems.append(
            f"feedthrough headroom {headroom_k:g} K is below the local minimum "
            f"{thermal_rule.min_headroom_k:g} K"
        )
    if thermal_rule.control_tolerance_k > thermal_rule.max_tolerance_k + 1e-9:
        thermal_problems.append(
            f"control tolerance {thermal_rule.control_tolerance_k:g} K exceeds the local "
            f"maximum {thermal_rule.max_tolerance_k:g} K"
        )
    if abs(trim_power_w - expected_trim_w) > 1e-9:
        thermal_problems.append(
            f"model heater power {trim_power_w:.6f} W disagrees with {heater_channels} "
            f"heaters at {scaled_cfg.trim_budget_mw:g} mW ({expected_trim_w:.6f} W)"
        )
    operating_trim = cpo_thermal.get("trim_mw_at_operating")
    if operating_trim is None:
        thermal_problems.append(
            "the model has no positive operating-point trim at this target temperature"
        )
    elif float(operating_trim) > float(scaled_cfg.trim_budget_mw) + 1e-9:
        thermal_problems.append(
            f"operating-point trim {float(operating_trim):.3f} mW per heater exceeds the "
            f"{scaled_cfg.trim_budget_mw:g} mW trim budget"
        )
    trim_headroom = cpo_thermal.get("headroom_derated")
    if trim_headroom is not None and float(trim_headroom) < 1.0 - 1e-9:
        thermal_problems.append(
            f"derated trim headroom {float(trim_headroom):.2f}x is below 1x at the target"
        )
    if tile_waste_heat_w > cooling_capacity_w + 1e-9:
        thermal_problems.append(
            f"tile waste heat {tile_waste_heat_w:.2f} W exceeds the local cooling "
            f"capacity {cooling_capacity_w:g} W"
        )
    if card_power_w > cooling_capacity_w + 1e-9:
        thermal_problems.append(
            f"model plus local card power {card_power_w:.2f} W exceeds the local cooling "
            f"capacity {cooling_capacity_w:g} W"
        )
    trim_text = (
        "none" if operating_trim is None else f"{float(operating_trim):.3f} mW"
    )
    trim_headroom_text = (
        "n/a" if trim_headroom is None else f"{float(trim_headroom):.2f}x"
    )
    thermal_detail = (
        f"optics target {target_c:g} C (base {base_target_c:g} C, "
        f"{base_target_c - target_c:g} K tighter) against feedthrough face limit "
        f"{face_limit_c:g} C ({headroom_k:g} K headroom, local minimum "
        f"{thermal_rule.min_headroom_k:g} K); control tolerance "
        f"{thermal_rule.control_tolerance_k:g} K (max {thermal_rule.max_tolerance_k:g} K) "
        f"in {zones} lane zone(s) with {sensors} sensor(s); {heater_channels} heaters use "
        f"{trim_power_w:.2f} W trim and {trim_text} at operating point "
        f"(derated headroom {trim_headroom_text}); tile waste heat "
        f"{tile_waste_heat_w:.2f} W; card {card_power_w:.2f} W with local estimates "
        f"against {cooling_capacity_w:g} W local cooling capacity; "
        + ("ok" if not thermal_problems else "; ".join(thermal_problems[:3]))
        + "; transient, crosstalk and cooling hardware are not modelled"
    )
    thermal_check = _check("thermal", not thermal_problems, thermal_detail)
    thermal_report = {
        "base_optics_temperature_c": base_target_c,
        "optics_target_c": target_c,
        "target_below_base_k": base_target_c - target_c,
        "feedthrough_max_temperature_c": face_limit_c,
        "headroom_k": headroom_k,
        "min_headroom_k": thermal_rule.min_headroom_k,
        "control_tolerance_k": thermal_rule.control_tolerance_k,
        "max_tolerance_k": thermal_rule.max_tolerance_k,
        "zones": zones,
        "sensors": sensors,
        "heater_channels": heater_channels,
        "trim_power_w": trim_power_w,
        "cpo_trim_mw_at_operating": operating_trim,
        "cpo_trim_budget_mw": float(scaled_cfg.trim_budget_mw),
        "cpo_trim_headroom_derated": trim_headroom,
        "cpo_trim_reach_k_derated": float(cpo_thermal["reach_k_derated"]),
        "tile_laser_power_w": tile_laser_w,
        "tile_waste_heat_w": tile_waste_heat_w,
        "local_power_w": local_power,
        "local_power_total_w": local_total_w,
        "model_power_w": power_w,
        "card_power_w": card_power_w,
        "cooling_capacity_w": cooling_capacity_w,
        "cooling_capacity_source": "local placeholder, not a part rating",
        "thermal_model": None,
        "thermal_model_reason": (
            "no thermal transient, lateral crosstalk, sensor accuracy or cooling hardware "
            "model exists; the target and cooling capacity are local planning values"
        ),
        "problems": thermal_problems,
    }

    # -- architecture: PTA blocks only, no unused GPU blocks ---------------------------
    architecture_problems: list[str] = []
    required = list(card.architecture.required_blocks)
    excluded = list(card.architecture.excluded_gpu_blocks)
    missing = [block for block in PTA_REQUIRED_BLOCKS if block not in required]
    extra = [block for block in required if block not in PTA_REQUIRED_BLOCKS]
    forbidden = [block for block in required if block in excluded]
    if missing:
        architecture_problems.append(
            f"missing PTA block(s): {', '.join(missing)}"
        )
    if extra:
        architecture_problems.append(
            f"block(s) not used by the PTA: {', '.join(extra)}"
        )
    if forbidden:
        architecture_problems.append(
            f"required block(s) are also listed as excluded GPU blocks: "
            f"{', '.join(forbidden)}"
        )
    architecture_detail = (
        f"{len(required)} PTA block(s) only: photonic core, MZM bank, ring mux, hybrids, "
        f"photodiodes, heaters, DAC/ADC, driver/TIA, clock, control, host link, memory "
        f"interface, on-chip LO splitter and thermal loop; {len(excluded)} GPU-only "
        f"block(s) excluded ({', '.join(excluded)}); "
        + (
            "ok"
            if not architecture_problems
            else "; ".join(architecture_problems[:3])
        )
    )
    architecture_check = _check(
        "architecture", not architecture_problems, architecture_detail
    )
    architecture_report = {
        "required_blocks": required,
        "excluded_gpu_blocks": excluded,
        "selected_memory_interface": selected["name"],
        "note": (
            "the PTA uses light for matrix multiplication and electrical conversion at "
            "the edges; GPU tensor/shader cores, caches, raster/display/media and ray "
            "tracing blocks are not copied"
        ),
        "problems": architecture_problems,
    }

    checks = [
        scale_check,
        memory_check,
        lo_check,
        thermal_check,
        architecture_check,
    ]
    failures = [check for check in checks if not check["passes"]]
    return {
        "schema": SCHEMA,
        "name": card.name,
        "status": card.status,
        "source": card.source,
        "scale": scale_report,
        "memory": memory_report,
        "lo_distribution": lo_report,
        "thermal_control": thermal_report,
        "architecture": architecture_report,
        "checks": checks,
        "failures": failures,
        "passes": not failures,
        "provenance": {
            "base_config": cfg.to_dict(),
            "module_card": str(module_card_module.CARD_PATH),
            "tile_card": str(laser_tile_module.CARD_PATH),
            "throughput_card": str(throughput_module.CARD_PATH),
            "models": [
                "metrics.evaluate",
                "layout.die_envelope_um",
                "layout.dies_per_wafer",
                "cpo.build",
                "cpo.thermal_budget",
                "smodels.lo_splitter_model",
            ],
        },
    }


@dataclass(frozen=True)
class LargerAcceleratorResult:
    """The report and the file it was written to."""

    report: dict[str, Any]
    report_path: Path


def _write(payload: dict[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return target


def run(
    cfg: AcceleratorConfig,
    card_path: str | Path | None = None,
) -> LargerAcceleratorResult:
    """Write the larger-accelerator report to ``artifacts/larger_accelerator_report.json``."""
    card = load_card(card_path)
    payload = build(cfg, card)
    return LargerAcceleratorResult(
        report=payload, report_path=_write(payload, cfg.path("larger_accelerator"))
    )


def summarize(payload: dict[str, Any]) -> str:
    """One line for the CLI: scale, memory, LO splitter, thermal target and checks."""
    scale = payload["scale"]
    memory = payload["memory"]
    lo = payload["lo_distribution"]
    thermal = payload["thermal_control"]
    checks = payload["checks"]
    failed = sum(1 for check in checks if not check["passes"])
    return (
        f"larger accelerator: {scale['lanes']} lanes x {scale['lines']} lines at "
        f"{scale['baud_ghz']:g} GBd, {scale['tops']:.2f} TOPS, {scale['power_w']:.2f} W "
        f"model; memory {memory['selected']} {memory['selected_option']['bandwidth_gb_s']:g} "
        f"GB/s; {lo['input_fibres']} LO fibre into {lo['outputs']}-way on-chip splitter; "
        f"thermal {thermal['optics_target_c']:g} C / {thermal['control_tolerance_k']:g} K; "
        f"{len(checks) - failed}/{len(checks)} checks pass"
    )
