"""Stage-2 module/card plan: the electrical and memory side around the photonic chip.

Stage 1 (``docs/bench-system.md``) measures the chip with bench instruments. Stage 2
moves the functions a product needs onto a module or card: custom driver and TIA chips,
DACs and ADCs, a clock, a control MCU, a host link and memory. Nothing here is a board,
an ASIC or a measurement; the card holds the local planning choices and the report
computes every count, swing, power, raw stream rate and memory fit from the build
configuration and the system model.

The report is tied to the model twice. Channel counts come from ``N`` and ``K`` (and are
checked against ``layout_manifest.json`` when one is supplied). Driver swing, RF power,
converter energy, heater count and power, the receiver ENOB and the photodiode baseline
come from ``metrics.evaluate`` and ``photodiode.baseline``, so the card cannot quote a
figure the model does not produce.

What the report states and checks:

* **pads** — 36 RF, 8 detector and 36 heater pads on the golden build (``3NK + 2N +
  (2NK + 3N) = 80``), held to the layout manifest's terminals when one is present.
* **driver** — ``N·K`` differential pairs, 10 V peak-to-peak differential into 50 Ω,
  ``2V_π`` swing, the model's RF power and the 3 dB bandwidth target at the assumed baud.
* **receiver** — ``N`` balanced pairs, the detector bandwidth ``0.75·baud``, the TIA
  noise and CMRR limits, and the drawn photodiode baseline.
* **converters** — one DAC per drive pair and one ADC per channel (``per_line``) or per
  pair (``per_pair``), the ADC bit floor from the model's ENOB, and the raw sample rates.
* **clock** — the shared sample clock and the skew limit in UI and ps.
* **control** — the heater channels, their count and power, and the calibration
  observables; heater settling and the bus map stay null.
* **memory** — the raw input and output streams compared with host DRAM over the host
  link and with local DRAM. The golden build's 300 GB/s in and 300 GB/s out exceed a
  PCIe Gen5 x16 host link, so the report selects local DRAM and records why.
* **power** — the model's host-side RF, conversion and heater power, plus local
  placeholder estimates for the blocks the system model does not charge (TIA, clock,
  control MCU, host link, local DRAM), all marked ``status: local`` with their rules, and
  whole-card totals with and without the laser. Board, regulation, cooling and thermal
  design stay outside the estimate.

``status: local`` travels with the report: the card's choices, bandwidths and local
power estimates are ours, and every figure is a plan, model output or marked local
assumption, not a measurement.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from . import metrics as metrics_module
from . import photodiode as photodiode_module
from .config import AcceleratorConfig

SCHEMA = "pta-module-card/1"

#: The shipped card. Resolved against the repository, not the working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
CARD_PATH = REPO_ROOT / "configs" / "module_card.yaml"

#: The two memory options the card can choose between.
_MEMORY_OPTIONS = ("host", "local_dram")

#: The bench acceptance target for pair-to-pair skew, in unit intervals.
_SKEW_LIMIT_UI = 0.1


class ModuleCardError(ValueError):
    """The card, the configuration or the manifest cannot be read as this module needs."""


@dataclass(frozen=True)
class DriverRule:
    channels_per_chip: int


@dataclass(frozen=True)
class ReceiverRule:
    channels_per_chip: int


@dataclass(frozen=True)
class ConverterRule:
    dac_bits: int
    adc_bits: int
    dac_channels_per_chip: int
    adc_channels_per_chip: int
    adc_architecture: str


@dataclass(frozen=True)
class ControlRule:
    heater_channels_per_chip: int
    bus: str


@dataclass(frozen=True)
class ClockRule:
    distribution: str
    skew_ui: float


@dataclass(frozen=True)
class LinkRule:
    host: str
    host_gb_s_per_direction: float
    local_dram: str
    local_dram_gb_s: float
    local_dram_capacity_gb: float
    memory: str


@dataclass(frozen=True)
class PowerRule:
    status: str
    source: str
    tia_mw_per_pair: float
    clock_w: float
    control_mcu_w: float
    host_link_w: float
    local_dram_w: float


@dataclass(frozen=True)
class ModuleCard:
    name: str
    status: str
    source: str
    driver: DriverRule
    receiver: ReceiverRule
    converters: ConverterRule
    control: ControlRule
    clock: ClockRule
    link: LinkRule
    power: PowerRule


def _positive_number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0.0:
        raise ModuleCardError(f"{where} must be a positive number, got {value!r}")
    return float(value)


def _positive_int(value: Any, where: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ModuleCardError(
            f"{where} must be a whole number of at least {minimum}, got {value!r}"
        )
    return int(value)


def _required_text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ModuleCardError(f"{where} must be a non-empty string, got {value!r}")
    return value.strip()


def load_card(path: str | Path | None = None) -> ModuleCard:
    """Read and check the card.

    A missing or half-filled card is an error, never a quiet default: every block the
    report prints has to be a decision someone wrote down.
    """
    card_path = CARD_PATH if path is None else Path(path)
    if not card_path.is_file():
        raise ModuleCardError(f"module card not found: {card_path}")
    try:
        payload = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ModuleCardError(f"card {card_path} is not valid YAML: {exc}") from exc
    if not isinstance(payload, dict):
        raise ModuleCardError(f"card {card_path} is not a mapping")

    try:
        driver_raw = payload["driver"]
        receiver_raw = payload["receiver"]
        converters_raw = payload["converters"]
        control_raw = payload["control"]
        clock_raw = payload["clock"]
        link_raw = payload["link"]
        power_raw = payload["power"]
        parsed = ModuleCard(
            name=str(payload["name"]),
            status=str(payload["status"]),
            source=str(payload.get("source", "")),
            driver=DriverRule(
                channels_per_chip=_positive_int(
                    driver_raw["channels_per_chip"], "driver.channels_per_chip"
                )
            ),
            receiver=ReceiverRule(
                channels_per_chip=_positive_int(
                    receiver_raw["channels_per_chip"], "receiver.channels_per_chip"
                )
            ),
            converters=ConverterRule(
                dac_bits=_positive_int(converters_raw["dac_bits"], "converters.dac_bits", 2),
                adc_bits=_positive_int(converters_raw["adc_bits"], "converters.adc_bits", 2),
                dac_channels_per_chip=_positive_int(
                    converters_raw["dac_channels_per_chip"], "converters.dac_channels_per_chip"
                ),
                adc_channels_per_chip=_positive_int(
                    converters_raw["adc_channels_per_chip"], "converters.adc_channels_per_chip"
                ),
                adc_architecture=_required_text(
                    converters_raw["adc_architecture"], "converters.adc_architecture"
                ),
            ),
            control=ControlRule(
                heater_channels_per_chip=_positive_int(
                    control_raw["heater_channels_per_chip"], "control.heater_channels_per_chip"
                ),
                bus=_required_text(control_raw["bus"], "control.bus"),
            ),
            clock=ClockRule(
                distribution=_required_text(clock_raw["distribution"], "clock.distribution"),
                skew_ui=_positive_number(clock_raw["skew_ui"], "clock.skew_ui"),
            ),
            link=LinkRule(
                host=_required_text(link_raw["host"], "link.host"),
                host_gb_s_per_direction=_positive_number(
                    link_raw["host_gb_s_per_direction"], "link.host_gb_s_per_direction"
                ),
                local_dram=_required_text(link_raw["local_dram"], "link.local_dram"),
                local_dram_gb_s=_positive_number(
                    link_raw["local_dram_gb_s"], "link.local_dram_gb_s"
                ),
                local_dram_capacity_gb=_positive_number(
                    link_raw["local_dram_capacity_gb"], "link.local_dram_capacity_gb"
                ),
                memory=_required_text(link_raw["memory"], "link.memory"),
            ),
            power=PowerRule(
                status=_required_text(power_raw["status"], "power.status"),
                source=_required_text(power_raw["source"], "power.source"),
                tia_mw_per_pair=_positive_number(
                    power_raw["tia_mw_per_pair"], "power.tia_mw_per_pair"
                ),
                clock_w=_positive_number(power_raw["clock_w"], "power.clock_w"),
                control_mcu_w=_positive_number(
                    power_raw["control_mcu_w"], "power.control_mcu_w"
                ),
                host_link_w=_positive_number(power_raw["host_link_w"], "power.host_link_w"),
                local_dram_w=_positive_number(power_raw["local_dram_w"], "power.local_dram_w"),
            ),
        )
    except KeyError as exc:
        raise ModuleCardError(f"card {card_path} has no {exc.args[0]!r} entry") from exc

    if parsed.converters.adc_architecture not in ("per_line", "per_pair"):
        raise ModuleCardError(
            "converters.adc_architecture must be 'per_line' or 'per_pair', got "
            f"{parsed.converters.adc_architecture!r}"
        )
    if parsed.link.memory not in _MEMORY_OPTIONS:
        raise ModuleCardError(
            f"link.memory must be one of {', '.join(_MEMORY_OPTIONS)}, got "
            f"{parsed.link.memory!r}"
        )
    if parsed.power.status != "local":
        raise ModuleCardError(
            "power.status must be 'local' for these placeholder estimates, got "
            f"{parsed.power.status!r}"
        )
    return parsed


def _check(check: str, passes: bool, detail: str) -> dict[str, Any]:
    return {"check": check, "passes": bool(passes), "detail": detail}


def _ceil_div(channels: int, per_chip: int) -> int:
    return int(math.ceil(channels / per_chip))


def build(
    cfg: AcceleratorConfig,
    card: ModuleCard,
    manifest: dict[str, Any] | None = None,
    manifest_path: Path | str | None = None,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the stage-2 module/card plan and check it against the model."""
    system = metrics if metrics is not None else metrics_module.evaluate(cfg, variation=False)
    link = metrics_module.link_parameters(cfg)
    n, k = cfg.N, cfg.K
    baud = float(link.baud_ghz)

    mzm_pairs = n * k
    detector_pairs = n
    detector_pads = 2 * n
    rf_pads = 3 * mzm_pairs
    heater_channels = 2 * n * k + 3 * n
    heater_pads = heater_channels
    total_pads = rf_pads + detector_pads + heater_pads

    p_rf = float(system["power_w"]["rf_drive"])
    p_conversion = float(system["power_w"]["dac_adc"])
    p_thermal = float(system["power_w"]["thermal_tuning"])
    p_laser = float(system["power_w"]["laser"])
    p_total = float(system["power_w"]["total"])
    p_host_modelled = p_rf + p_conversion + p_thermal

    v_pi = float(link.v_pi)
    output_pp_v = 2.0 * v_pi
    p_pair_w = (0.35 * v_pi) ** 2 / link.rf_termination_ohm
    p_driver_total = p_pair_w * mzm_pairs
    driver_chips = _ceil_div(mzm_pairs, card.driver.channels_per_chip)

    tia_bandwidth_ghz = 0.75 * baud
    tia_chips = _ceil_div(detector_pairs, card.receiver.channels_per_chip)
    photodiode = photodiode_module.baseline(cfg)
    photodiode_summary = {
        "status": photodiode["status"],
        "source": photodiode["source"],
        "responsivity_a_per_w": float(photodiode["responsivity_a_per_w"]),
        "total_capacitance_ff": float(photodiode["total_capacitance_ff"]),
        "dark_current_na": float(photodiode["dark_current_na"]),
        "rc_bandwidth_ghz": float(photodiode["rc_bandwidth_ghz"]),
    }

    dac_channels = mzm_pairs
    if card.converters.adc_architecture == "per_line":
        adc_channels = n * k
        line_separation = (
            "per-line filters ahead of one converter per (lane, line); "
            "the choice is still TBD in the compact model"
        )
    else:
        adc_channels = n
        line_separation = (
            "one converter per balanced pair; separation of the K lines happens after "
            "conversion and is still TBD in the compact model"
        )
    dac_chips = _ceil_div(dac_channels, card.converters.dac_channels_per_chip)
    adc_chips = _ceil_div(adc_channels, card.converters.adc_channels_per_chip)
    raw_input_gb_s = dac_channels * baud * card.converters.dac_bits / 8.0
    raw_output_gb_s = adc_channels * baud * card.converters.adc_bits / 8.0
    raw_total_gb_s = raw_input_gb_s + raw_output_gb_s
    raw_per_direction_gb_s = max(raw_input_gb_s, raw_output_gb_s)

    host_gb_s = card.link.host_gb_s_per_direction
    local_gb_s = card.link.local_dram_gb_s
    host_option = {
        "name": "host",
        "where": f"host DRAM over {card.link.host}",
        "topology": "per_direction",
        "bandwidth_gb_s": host_gb_s,
        "required_gb_s": raw_per_direction_gb_s,
        "fits": host_gb_s + 1e-9 >= raw_per_direction_gb_s,
    }
    local_option = {
        "name": "local_dram",
        "where": card.link.local_dram,
        "topology": "shared",
        "bandwidth_gb_s": local_gb_s,
        "required_gb_s": raw_total_gb_s,
        "capacity_gb": card.link.local_dram_capacity_gb,
        "capacity_seconds_at_full_rate": (
            card.link.local_dram_capacity_gb / raw_total_gb_s if raw_total_gb_s > 0.0 else None
        ),
        "fits": local_gb_s + 1e-9 >= raw_total_gb_s,
    }
    options = {"host": host_option, "local_dram": local_option}
    selected = options[card.link.memory]

    symbol_bytes = (
        dac_channels * card.converters.dac_bits + adc_channels * card.converters.adc_bits
    ) / 8.0
    weights_bytes = n * n * k * card.converters.dac_bits / 8.0

    skew_ps = card.clock.skew_ui * 1000.0 / baud
    heater_chips = _ceil_div(heater_channels, card.control.heater_channels_per_chip)
    heater_power_mw = p_thermal * 1000.0

    # -- pads: formula from config, held to the manifest when one is supplied -----------
    pad_problems: list[str] = []
    manifest_note = "no layout manifest supplied, so the configuration formula is the count"
    if manifest is not None:
        terminals = manifest.get("terminals")
        if not isinstance(terminals, list) or not terminals:
            raise ModuleCardError("the layout manifest carries no terminals to count")
        kinds = Counter(
            str(terminal.get("kind", ""))
            for terminal in terminals
            if isinstance(terminal, dict)
        )
        wanted = {"rf": rf_pads, "detector": detector_pads, "thermal": heater_channels}
        if len(terminals) != total_pads:
            pad_problems.append(
                f"manifest has {len(terminals)} terminal(s), expected {total_pads}"
            )
        for kind, count in wanted.items():
            if kinds.get(kind, 0) != count:
                pad_problems.append(
                    f"manifest has {kinds.get(kind, 0)} {kind} pad(s), expected {count}"
                )
        extra = sorted(set(kinds) - set(wanted))
        if extra:
            pad_problems.append(f"manifest has unknown terminal kind(s): {', '.join(extra)}")
        manifest_note = "manifest and configuration agree"
    pad_detail = (
        f"{total_pads} pad(s): {rf_pads} RF, {detector_pads} detector, {heater_pads} heater; "
        + (manifest_note if not pad_problems else "; ".join(pad_problems[:3]))
    )
    pad_check = _check("pads", not pad_problems, pad_detail)

    # -- driver ------------------------------------------------------------------------
    driver_problems: list[str] = []
    if abs(p_driver_total - p_rf) > 1e-12:
        driver_problems.append(
            f"driver power {p_driver_total:.6f} W disagrees with model RF power {p_rf:.6f} W"
        )
    if driver_chips * card.driver.channels_per_chip < mzm_pairs:
        driver_problems.append(
            f"{driver_chips} driver chip(s) x {card.driver.channels_per_chip} channel(s) "
            f"do not cover {mzm_pairs} pair(s)"
        )
    driver = {
        "chips": driver_chips,
        "channels_per_chip": card.driver.channels_per_chip,
        "channels": mzm_pairs,
        "output_pp_v": output_pp_v,
        "load_ohm": float(link.rf_termination_ohm),
        "power_per_pair_w": p_pair_w,
        "power_total_w": p_driver_total,
        "bandwidth_target_ghz": baud,
    }
    driver_detail = (
        f"{mzm_pairs} pair(s) in {driver_chips} chip(s) x {card.driver.channels_per_chip} "
        f"channel(s); {output_pp_v:.1f} V peak-to-peak differential into "
        f"{link.rf_termination_ohm:g} ohm, {p_driver_total:.3f} W total; 3 dB target at or "
        f"above {baud:g} GHz"
    )
    driver_check = _check(
        "driver",
        not driver_problems,
        "; ".join(driver_problems[:3]) if driver_problems else driver_detail,
    )

    # -- receiver ----------------------------------------------------------------------
    receiver_problems: list[str] = []
    if tia_chips * card.receiver.channels_per_chip < detector_pairs:
        receiver_problems.append(
            f"{tia_chips} TIA chip(s) x {card.receiver.channels_per_chip} channel(s) do not "
            f"cover {detector_pairs} balanced pair(s)"
        )
    receiver = {
        "chips": tia_chips,
        "channels_per_chip": card.receiver.channels_per_chip,
        "balanced_pairs": detector_pairs,
        "input_pads": detector_pads,
        "bandwidth_target_ghz": tia_bandwidth_ghz,
        "input_noise_limit_pa_sqrt_hz": float(link.tia_noise_pa_sqrt_hz),
        "cmrr_db": float(link.cmrr_db),
        "photodiode": photodiode_summary,
        "transimpedance_ohm": None,
        "transimpedance_reason": "no TIA transfer function exists in the model",
    }
    receiver_detail = (
        f"{detector_pairs} balanced pair(s) in {tia_chips} chip(s) x "
        f"{card.receiver.channels_per_chip}; >= {tia_bandwidth_ghz:.2f} GHz, <= "
        f"{link.tia_noise_pa_sqrt_hz:g} pA/sqrt(Hz), CMRR >= {link.cmrr_db:g} dB; "
        f"photodiode baseline {photodiode_summary['responsivity_a_per_w']:.3f} A/W, "
        f"{photodiode_summary['total_capacitance_ff']:.2f} fF, "
        f"{photodiode_summary['dark_current_na']:.2f} nA"
    )
    receiver_check = _check(
        "receiver",
        not receiver_problems,
        "; ".join(receiver_problems[:3]) if receiver_problems else receiver_detail,
    )

    # -- converters --------------------------------------------------------------------
    adc_bits_floor = int(math.ceil(float(system["enob_bits"]) - 1e-9))
    converter_problems: list[str] = []
    if card.converters.adc_bits < adc_bits_floor:
        converter_problems.append(
            f"adc_bits {card.converters.adc_bits} is below the {adc_bits_floor}-bit floor "
            f"for the model's {float(system['enob_bits']):.2f}-bit ENOB"
        )
    conversion_check_power = (
        n
        * k
        * float(link.electrical_pj_per_symbol)
        * 1e-12
        * baud
        * 1e9
    )
    if abs(conversion_check_power - p_conversion) > 1e-12:
        converter_problems.append(
            f"converter power {conversion_check_power:.6f} W disagrees with model "
            f"DAC/ADC power {p_conversion:.6f} W"
        )
    converters = {
        "dac": {
            "channels": dac_channels,
            "channels_per_chip": card.converters.dac_channels_per_chip,
            "chips": dac_chips,
            "bits": card.converters.dac_bits,
            "sample_rate_gs_s": baud,
        },
        "adc": {
            "channels": adc_channels,
            "channels_per_chip": card.converters.adc_channels_per_chip,
            "chips": adc_chips,
            "bits": card.converters.adc_bits,
            "sample_rate_gs_s": baud,
        },
        "adc_architecture": card.converters.adc_architecture,
        "line_separation": line_separation,
        "adc_bits_floor": adc_bits_floor,
        "energy_per_symbol_pj": float(link.electrical_pj_per_symbol),
        "power_w": p_conversion,
        "raw_input_gb_s": raw_input_gb_s,
        "raw_output_gb_s": raw_output_gb_s,
    }
    converter_detail = (
        f"{dac_channels} DAC channel(s) in {dac_chips} chip(s), {adc_channels} ADC "
        f"channel(s) in {adc_chips} chip(s), both {baud:g} GS/s at "
        f"{card.converters.dac_bits}-bit DAC / {card.converters.adc_bits}-bit ADC; ADC "
        f"floor {adc_bits_floor} bits from {float(system['enob_bits']):.2f}-bit ENOB; "
        f"raw {raw_input_gb_s:g} GB/s in, {raw_output_gb_s:g} GB/s out"
    )
    converter_check = _check(
        "converters",
        not converter_problems,
        "; ".join(converter_problems[:3]) if converter_problems else converter_detail,
    )

    # -- clock -------------------------------------------------------------------------
    clock_problems: list[str] = []
    if card.clock.skew_ui > _SKEW_LIMIT_UI + 1e-12:
        clock_problems.append(
            f"skew limit {card.clock.skew_ui:g} UI exceeds the {_SKEW_LIMIT_UI:g} UI "
            "bench acceptance target"
        )
    clock = {
        "distribution": card.clock.distribution,
        "sample_rate_gs_s": baud,
        "sample_clock_ghz": baud,
        "period_ps": 1000.0 / baud,
        "skew_limit_ui": card.clock.skew_ui,
        "skew_limit_ps": skew_ps,
        "jitter": None,
        "jitter_reason": "no clock-jitter model exists in the tree",
    }
    clock_detail = (
        f"{baud:g} GS/s {card.clock.distribution} sample clock; skew limit "
        f"{skew_ps:.2f} ps ({card.clock.skew_ui:g} UI); jitter is not modelled"
    )
    clock_check = _check(
        "clock",
        not clock_problems,
        "; ".join(clock_problems[:3]) if clock_problems else clock_detail,
    )

    # -- control -----------------------------------------------------------------------
    control_problems: list[str] = []
    if int(system["heater_count"]) != heater_channels:
        control_problems.append(
            f"model heater_count {system['heater_count']} disagrees with the "
            f"configuration formula {heater_channels}"
        )
    expected_heater_power_mw = float(cfg.trim_budget_mw) * heater_channels
    if abs(heater_power_mw - expected_heater_power_mw) > 1e-9:
        control_problems.append(
            f"heater power {heater_power_mw:.6f} mW disagrees with "
            f"{cfg.trim_budget_mw:g} mW x {heater_channels} = {expected_heater_power_mw:.6f} mW"
        )
    control = {
        "mcu": 1,
        "bus": card.control.bus,
        "heater_channels": heater_channels,
        "heater_channels_per_chip": card.control.heater_channels_per_chip,
        "heater_driver_chips": heater_chips,
        "heater_budget_mw_each": float(cfg.trim_budget_mw),
        "heater_power_total_mw": heater_power_mw,
        "heater_mw_per_pi_design": float(cfg.heater_mw_per_pi_design),
        "calibration_observables": detector_pads,
        "calibration": (
            "startup lane-trim sequence from verify.lane_trim; the chip offers only the "
            "balanced detector pairs as observables"
        ),
        "heater_settling": None,
        "heater_settling_reason": "no thermal transient or crosstalk model exists",
        "heater_drive_range": None,
        "heater_drive_range_reason": "no measured heater resistance or pi-per-mW exists",
    }
    control_detail = (
        f"{heater_channels} heater channel(s) in {heater_chips} driver chip(s) x "
        f"{card.control.heater_channels_per_chip}; {cfg.trim_budget_mw:g} mW each = "
        f"{heater_power_mw:.0f} mW total, {cfg.heater_mw_per_pi_design:g} mW/pi design "
        f"heater; {detector_pads} detector pads are the calibration observables; no "
        "register map or settling model yet"
    )
    control_check = _check(
        "control",
        not control_problems,
        "; ".join(control_problems[:3]) if control_problems else control_detail,
    )

    # -- memory ------------------------------------------------------------------------
    memory_problems: list[str] = []
    if not selected["fits"]:
        if card.link.memory == "host":
            memory_problems.append(
                f"selected host: {host_gb_s:g} GB/s per direction is below the "
                f"{raw_per_direction_gb_s:g} GB/s raw stream required per direction"
            )
        else:
            memory_problems.append(
                f"selected local_dram: {local_gb_s:g} GB/s shared is below the "
                f"{raw_total_gb_s:g} GB/s raw input plus output stream"
            )
    if card.link.memory == "local_dram":
        memory_detail = (
            f"selected local_dram: {local_gb_s:g} GB/s shared covers {raw_total_gb_s:g} "
            f"GB/s raw I/O ({raw_input_gb_s:g} in + {raw_output_gb_s:g} out); host link "
            f"{host_gb_s:g} GB/s per direction carries control and buffered transfers, "
            f"not raw streams; {card.link.local_dram_capacity_gb:g} GB holds "
            f"{local_option['capacity_seconds_at_full_rate'] * 1000.0:.2f} ms at full rate"
        )
    else:
        memory_detail = (
            f"selected host: {host_gb_s:g} GB/s per direction covers "
            f"{raw_per_direction_gb_s:g} GB/s raw stream per direction; local DRAM "
            f"option is {local_gb_s:g} GB/s shared"
        )
    memory = {
        "selected": card.link.memory,
        "raw_input_gb_s": raw_input_gb_s,
        "raw_output_gb_s": raw_output_gb_s,
        "raw_io_gb_s": raw_total_gb_s,
        "raw_per_direction_gb_s": raw_per_direction_gb_s,
        "options": options,
        "weights_bytes": weights_bytes,
        "symbol_bytes": symbol_bytes,
        "host_link": {
            "name": card.link.host,
            "gb_s_per_direction": host_gb_s,
        },
    }
    memory_check = _check(
        "memory",
        not memory_problems,
        "; ".join(memory_problems[:3]) if memory_problems else memory_detail,
    )

    # -- power -------------------------------------------------------------------------
    power_problems: list[str] = []
    if abs(p_host_modelled - (p_rf + p_conversion + p_thermal)) > 1e-12:
        power_problems.append("host power share does not equal its parts")
    if abs((p_laser + p_host_modelled) - p_total) > 1e-9:
        power_problems.append(
            f"laser {p_laser:.6f} W plus host share {p_host_modelled:.6f} W disagrees with "
            f"model total {p_total:.6f} W"
        )
    tia_local_w = detector_pairs * card.power.tia_mw_per_pair * 1e-3
    local_estimate_parts = {
        "tia": tia_local_w,
        "clock": float(card.power.clock_w),
        "control_mcu": float(card.power.control_mcu_w),
        "host_link": float(card.power.host_link_w),
        "local_dram": float(card.power.local_dram_w),
    }
    local_total_w = sum(local_estimate_parts.values())
    local_estimates_w = {**local_estimate_parts, "total": local_total_w}
    card_without_laser_w = p_host_modelled + local_total_w
    card_with_laser_w = p_total + local_total_w
    if abs(local_total_w - sum(local_estimate_parts.values())) > 1e-12:
        power_problems.append("local power estimates do not sum to their total")
    if abs(card_with_laser_w - (p_laser + card_without_laser_w)) > 1e-9:
        power_problems.append(
            f"whole card with laser {card_with_laser_w:.6f} W disagrees with laser plus "
            f"without-laser total {p_laser + card_without_laser_w:.6f} W"
        )
    local_estimate_rules = {
        "tia": (
            f"{card.power.tia_mw_per_pair:g} mW per balanced pair x {detector_pairs} pair(s)"
        ),
        "clock": f"one {card.clock.distribution} clock distribution, local placeholder",
        "control_mcu": "one control MCU and heater driver logic, excluding heater power",
        "host_link": f"{card.link.host} endpoint, local placeholder",
        "local_dram": f"{card.link.local_dram}, local placeholder",
    }
    power = {
        "status": card.power.status,
        "source": card.power.source,
        "modelled_w": {
            "rf_drive": p_rf,
            "dac_adc": p_conversion,
            "thermal_tuning": p_thermal,
            "host_share": p_host_modelled,
            "laser": p_laser,
            "total": p_total,
        },
        "local_estimates_w": local_estimates_w,
        "local_estimate_rules": local_estimate_rules,
        "whole_card_w": {
            "modelled_host_share": p_host_modelled,
            "local_estimates_total": local_total_w,
            "without_laser": card_without_laser_w,
            "with_laser": card_with_laser_w,
            "model_total_without_local_estimates": p_total,
        },
        "not_modelled": ["board_losses", "power_regulation", "cooling", "thermal_design"],
    }
    power_detail = (
        f"model host electronics {p_host_modelled:.3f} W (RF {p_rf:.3f} + DAC/ADC "
        f"{p_conversion:.3f} + heaters {p_thermal:.3f}); local power assumptions "
        f"{local_total_w:.3f} W (TIA {tia_local_w:.3f} + clock {local_estimates_w['clock']:.3f} "
        f"+ control MCU {local_estimates_w['control_mcu']:.3f} + host link "
        f"{local_estimates_w['host_link']:.3f} + local DRAM {local_estimates_w['local_dram']:.3f}), "
        f"marked {card.power.status}; whole card {card_without_laser_w:.3f} W without laser, "
        f"{card_with_laser_w:.2f} W with the {p_laser:.2f} W laser; board, regulation, cooling "
        "and thermal design are not modelled"
    )
    power_check = _check(
        "power",
        not power_problems,
        "; ".join(power_problems[:3]) if power_problems else power_detail,
    )

    checks = [
        pad_check,
        driver_check,
        receiver_check,
        converter_check,
        clock_check,
        control_check,
        memory_check,
        power_check,
    ]
    failures = [check for check in checks if not check["passes"]]
    return {
        "schema": SCHEMA,
        "name": card.name,
        "status": card.status,
        "source": card.source,
        "assumed_baud_ghz": baud,
        "interfaces": {
            "optical_ports": {
                "signal_in": n * k,
                "lo_in": n,
                "detector_planes": detector_pads,
                "external_fibres": n * k + n,
            },
            "mzm_pairs": mzm_pairs,
            "detector_pairs": detector_pairs,
            "heater_channels": heater_channels,
            "pads": {
                "rf": rf_pads,
                "detector": detector_pads,
                "heater": heater_pads,
                "total": total_pads,
            },
        },
        "driver": driver,
        "receiver": receiver,
        "converters": converters,
        "clock": clock,
        "control": control,
        "memory": memory,
        "power": power,
        "checks": checks,
        "failures": failures,
        "passes": not failures,
        "provenance": {
            "manifest": None if manifest_path is None else str(manifest_path),
            "metrics": "metrics.evaluate(cfg, variation=False)" if metrics is None else "supplied",
            "config": cfg.to_dict(),
        },
    }


@dataclass(frozen=True)
class ModuleCardResult:
    """The report and the file it was written to."""

    report: dict[str, Any]
    report_path: Path


def _write(payload: dict[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return target


def run(
    cfg: AcceleratorConfig,
    card_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
    metrics: dict[str, Any] | None = None,
) -> ModuleCardResult:
    """Write the module/card report to ``artifacts/module_card_report.json``.

    A layout manifest beside the artifacts is used to hold the pad counts when it exists.
    If a manifest path was given explicitly and is missing, that is an error rather than a
    silent plan; with no manifest the plan is still built from the configuration.
    """
    card = load_card(card_path)
    source = Path(manifest_path) if manifest_path is not None else cfg.path("layout")
    manifest: dict[str, Any] | None = None
    if source.is_file():
        try:
            manifest = json.loads(source.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ModuleCardError(f"cannot read {source}: not valid JSON") from exc
    elif manifest_path is not None:
        raise ModuleCardError(f"layout manifest not found: {source}")
    payload = build(
        cfg,
        card,
        manifest=manifest,
        manifest_path=source if manifest is not None else None,
        metrics=metrics,
    )
    return ModuleCardResult(report=payload, report_path=_write(payload, cfg.path("module_card")))


def summarize(payload: dict[str, Any]) -> str:
    """One line for the CLI: the module/card counts, memory choice and check count."""
    interfaces = payload["interfaces"]
    memory = payload["memory"]
    selected = memory["options"][memory["selected"]]
    checks = payload["checks"]
    failed = sum(1 for check in checks if not check["passes"])
    return (
        f"module/card: {interfaces['mzm_pairs']} drive pairs, "
        f"{interfaces['detector_pairs']} TIA pairs, "
        f"{payload['converters']['dac']['channels']} DAC / "
        f"{payload['converters']['adc']['channels']} ADC channels, "
        f"{interfaces['heater_channels']} heaters; memory {memory['selected']} "
        f"({selected['bandwidth_gb_s']:g} GB/s vs {selected['required_gb_s']:g} GB/s "
        f"required); {len(checks) - failed}/{len(checks)} checks pass"
    )
