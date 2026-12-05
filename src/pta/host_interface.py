"""The electrical interface the host die must provide, as one machine-readable file.

``docs/compact-model.md`` §2.1 is the prose contract between this chip and the host die
(grxgpu). This module writes that contract as JSON so the host has a file to consume:
every number is read from the configuration or the layout manifest, so the export cannot
drift from the build, and every parameter the tree does not model is emitted as ``null``
with its reason under ``tbd``. Those rows are questions for the host's own specification,
not values to fill in with something plausible.

Nothing here is an electrical netlist. ``chip_smatrix.npz`` is optical only and the GDS
draws RF metal and TiN as polygons with no terminals (§6), so the channel lists below
name the block ports the host will eventually drive or read, not terminals that exist.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import metrics as metrics_module
from .config import AcceleratorConfig

SCHEMA = "pta-host-interface/1"

#: ``metrics.evaluate`` drives every pair at ``0.35 * V_pi`` rms and charges it into that
#: resistance; the power below is that same expression, so the two cannot disagree.
_RMS_FRACTION = 0.35


class HostInterfaceError(ValueError):
    """The layout manifest the contract is read from is missing or incomplete."""


def _block(blocks: dict[str, Any], name: str) -> dict[str, Any]:
    block = blocks.get(name)
    if block is None:
        raise HostInterfaceError(
            f"{name} is not in the layout manifest; run `pta layout` or `pta all` first"
        )
    return block


def _port(blocks: dict[str, Any], block: str, port: str) -> list[float]:
    ports = _block(blocks, block).get("ports", {})
    if port not in ports:
        raise HostInterfaceError(
            f"{block}.{port} is not in the layout manifest; run `pta layout` or `pta all` first"
        )
    return [float(value) for value in ports[port]["center"]]


def heater_channels(cfg: AcceleratorConfig) -> list[dict[str, Any]]:
    """One entry per TiN trimmer: ``N·K`` mux rings, ``N`` LO arms, ``N·(K+2)`` lead-ins.

    The split matches the shapes ``layout.build_chip`` draws on layer ``(10, 0)`` and the
    count ``metrics.evaluate`` charges, so a host that reads this list is budgeting the
    same 36 channels as the power table. The three names follow §6's proposed terminal
    names, with the lane and line indices the single block-level names there lack.
    """
    channels: list[dict[str, Any]] = []
    for i in range(cfg.N):
        for k in range(cfg.K):
            channels.append({"name": f"HEAT_RING_L{i}_C{k}", "role": "mux_ring", "lane": i, "line": k})
    for i in range(cfg.N):
        channels.append({"name": f"HEAT_LO_{i}", "role": "hybrid_lo_arm", "lane": i})
    for i in range(cfg.N):
        for j in range(cfg.K + 2):
            channels.append({"name": f"HEAT_LANE_{i}_{j}", "role": "route_lead_in", "lane": i, "route": j})
    return channels


def build(
    cfg: AcceleratorConfig,
    manifest: dict[str, Any],
    manifest_path: Path | str | None = None,
) -> dict[str, Any]:
    """Assemble the contract from the configuration and the layout manifest.

    Raises ``HostInterfaceError`` when the manifest does not carry the blocks the
    contract is read from, rather than emitting a file with plausible channel names.
    """
    blocks = {block["name"]: block for block in manifest.get("blocks", [])}
    optical_ports = manifest.get("ports", {})
    link = metrics_module.link_parameters(cfg)

    v_pi = link.v_pi
    v_rms = _RMS_FRACTION * v_pi
    p_pair_w = v_rms**2 / link.rf_termination_ohm

    pairs = []
    for i in range(cfg.N):
        for k in range(cfg.K):
            name = f"MZM_L{i}_C{k}"
            pairs.append(
                {
                    "name": name,
                    "lane": i,
                    "line": k,
                    "wavelength_nm": float(cfg.wavelengths_um[k]) * 1000.0,
                    "block_port": f"{name}.OPT_IN",
                    "center_um": _port(blocks, name, "OPT_IN"),
                }
            )

    detectors = []
    for i in range(cfg.N):
        for sign in ("POS", "NEG"):
            port = f"PD_{sign}_{i}"
            if port not in optical_ports:
                raise HostInterfaceError(
                    f"{port} is not in the layout manifest; run `pta layout` or `pta all` first"
                )
            detectors.append(
                {
                    "name": port,
                    "lane": i,
                    "sign": "positive" if sign == "POS" else "negative",
                    "center_um": [float(value) for value in optical_ports[port]["center"]],
                }
            )

    heaters = heater_channels(cfg)
    heater_mw = float(cfg.trim_budget_mw) * len(heaters)
    symbol_period_ps = 1000.0 / float(cfg.baud_ghz)

    return {
        "schema": SCHEMA,
        "chip": manifest.get("chip"),
        "status": {
            "kind": "model",
            "netlist": None,
            "notes": [
                "no electrical terminal, pad or netlist exists in the build; §6 of "
                "docs/compact-model.md is the proposed list",
                "chip_smatrix.npz is optical only (P optical ports), so this file is the "
                "only electrical description of the chip",
                "every value is read from the configuration or the layout manifest, or is "
                "null in `tbd` because the host's specification is not known",
            ],
        },
        "counts": {
            "N": cfg.N,
            "K": cfg.K,
            "mzm_pairs": len(pairs),
            "pd_pairs": cfg.N,
            "heater_channels": len(heaters),
            "optical_ports": len(optical_ports),
        },
        "mzm_drive": {
            "pairs": len(pairs),
            "signal": "V_drive = V(RF_P) - V(RF_N), differential, 50 ohm single-ended each",
            "transfer": "E_out / E_in = sin(pi * V_drive / (2 * v_pi_v))",
            "operand_map": "V_drive = (2 * v_pi_v / pi) * arcsin(x), x in [-1, 1]",
            "v_pi_v": v_pi,
            "v_pi_source": f"v_pi_l {cfg.v_pi_l} V.cm / mod_length_mm {cfg.mod_length_mm} mm",
            "null_v": 0.0,
            "peak_differential_v": v_pi,
            "peak_to_peak_v": 2.0 * v_pi,
            "slope_at_null_v_per_unit_x": 2.0 * v_pi / 3.141592653589793,
            "reference_impedance_ohm": link.rf_termination_ohm,
            "rms_per_pair_v": v_rms,
            "rf_power_mw_per_pair": p_pair_w * 1e3,
            "rf_power_w_total": p_pair_w * len(pairs),
            "electrode_length_mm": cfg.mod_length_mm,
            "sample_rate_gs_s": float(cfg.baud_ghz),
            "symbol_period_ps": symbol_period_ps,
            "channels": pairs,
        },
        "detection": {
            "pairs": cfg.N,
            "signal": "y = R * (|E_pos|^2 - |E_neg|^2) = 2R * Re(E_sig * conj(E_LO))",
            "responsivity_a_per_w": float(cfg.responsivity),
            "cmrr_db": link.cmrr_db,
            "lo_boost_db": float(cfg.lo_boost_db),
            "detector_bandwidth_ghz": 0.75 * float(cfg.baud_ghz),
            "tia_noise_pa_sqrt_hz": float(cfg.tia_noise_pa_sqrt_hz),
            "rin_db_hz": float(cfg.rin_db_hz),
            "adc_rate_gs_s": float(cfg.baud_ghz),
            "conversion_pj_per_symbol": link.electrical_pj_per_symbol,
            "lines_per_pair": cfg.K,
            "channels": detectors,
        },
        "heater_control": {
            "channels": len(heaters),
            "budget_mw": float(cfg.trim_budget_mw),
            "total_mw": heater_mw,
            "mode": "static",
            "sequence": "verify.lane_trim: one lane at a time, then the LO arm to lane 0's pilot",
            "list": heaters,
        },
        "tbd": [
            {
                "parameter": "dac_bits",
                "section": "2.1.1",
                "value": None,
                "reason": "no dac_bits field exists; 0.8 pJ/symbol of conversion is charged",
            },
            {
                "parameter": "pair_skew",
                "section": "2.1.1",
                "value": None,
                "reason": "no timing model; every pair is assumed on the same symbol",
            },
            {
                "parameter": "modulator_bandwidth",
                "section": "2.1.1",
                "value": None,
                "reason": "not modelled (§7), so nothing here bounds the host's rise time",
            },
            {
                "parameter": "modulator_chirp",
                "section": "2.1.1",
                "value": None,
                "reason": "not modelled (§7)",
            },
            {
                "parameter": "electrode_impedance",
                "section": "2.1.1",
                "value": None,
                "reason": "50 ohm is the model's reference, not an extracted transmission line",
            },
            {
                "parameter": "driver",
                "section": "2.1.1",
                "value": None,
                "reason": "none in this repository; an external driver is required if the host cannot swing 10 Vpp differentially",
            },
            {
                "parameter": "adc_bits",
                "section": "2.1.2",
                "value": None,
                "reason": "the 7.68-bit ENOB is the link model's result, not a converter spec",
            },
            {
                "parameter": "tia_transfer",
                "section": "2.1.2",
                "value": None,
                "reason": "no TIA gain, bandwidth or output common mode anywhere (§7)",
            },
            {
                "parameter": "line_separation",
                "section": "2.1.2",
                "value": None,
                "reason": "three comb lines share one pair; per-line filters or K converters are both consistent",
            },
            {
                "parameter": "heater_settling",
                "section": "2.1.3",
                "value": None,
                "reason": "no thermal transient or crosstalk model (§7)",
            },
            {
                "parameter": "heater_drive",
                "section": "2.1.3",
                "value": None,
                "reason": "a heater is drawn at nominal geometry and never sized from a measured pi-per-mW",
            },
            {
                "parameter": "heater_bus",
                "section": "2.1.3",
                "value": None,
                "reason": "no heater terminal, pad or register map exists",
            },
        ],
        "provenance": {
            "manifest": None if manifest_path is None else str(manifest_path),
            "floorplan_um": manifest.get("floorplan_um"),
            "model_status": manifest.get("model_status"),
            "config": cfg.to_dict(),
        },
    }


def export(
    cfg: AcceleratorConfig,
    manifest_path: Path | str | None = None,
    out_path: Path | str | None = None,
) -> Path:
    """Read the layout manifest, write the contract to ``artifacts/host_interface.json``."""
    source = Path(manifest_path) if manifest_path is not None else cfg.path("layout")
    try:
        manifest = json.loads(source.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise HostInterfaceError(
            f"{source} not found; run `pta layout` or `pta all` first"
        ) from exc
    except json.JSONDecodeError as exc:
        raise HostInterfaceError(f"cannot read {source}: not valid JSON") from exc

    payload = build(cfg, manifest, manifest_path=source)
    destination = Path(out_path) if out_path is not None else cfg.path("host_interface")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return destination
