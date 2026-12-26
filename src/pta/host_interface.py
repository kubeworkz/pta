"""The electrical interface the host die must provide, as one machine-readable file.

``docs/compact-model.md`` §2.1 is the prose contract between this chip and the host die
(grxgpu). This module writes that contract as JSON so the host has a file to consume:
every number is read from the configuration or the layout manifest, so the export cannot
drift from the build, and every parameter the tree does not model is emitted as ``null``
with its reason under ``tbd``. Those rows are questions for the host's own specification,
not values to fill in with something plausible.

Drive and heater channels name the pad §6 proposes for them, as drawn: the RF pads on the
MZMs and the heater pads on the mux rings, the hybrid LO arm and the route lead-ins, each
with the net that pad carries. The pads and the nets are read from
``layout_manifest.json → terminals`` and ``→ nets``, so such a channel is a rectangle in
``pta_chip.gds`` with a coordinate and a net name, not a block port.

Detection channels name the drawn detector pad on the hybrid cell's on-die photodiode: the
channel carries its ``optical_port`` (the optical model's detector plane) and its bondable
``terminal``, a rectangle with a net on RF metal like every other drawn pad.

Either way this is a connectivity list, not a circuit: nothing here is simulated
electrically, no S-parameter or impedance is recorded and no bond pattern exists.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import metrics as metrics_module
from . import photodiode as photodiode_module
from .config import AcceleratorConfig

SCHEMA = "pta-host-interface/1"

#: ``metrics.evaluate`` drives every pair at ``0.35 * V_pi`` rms and charges it into that
#: resistance; the power below is that same expression, so the two cannot disagree.
_RMS_FRACTION = 0.35


class HostInterfaceError(ValueError):
    """The layout manifest the contract is read from is missing or incomplete."""


_HEATER_KEYS = ("name", "net", "role", "lane", "line", "center_um", "layer", "pad_size_um")


def _terminal_ref(terminal: dict[str, Any]) -> dict[str, Any]:
    """The pad fields a host needs, without the layout's own bookkeeping."""
    return {
        "name": terminal["name"],
        "net": terminal["net"],
        "layer": terminal["layer"],
        "center_um": terminal["center_um"],
        "pad_size_um": terminal["pad_size_um"],
    }


def heater_channels(terminals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The drawn TiN pads: ``N·K`` mux rings, ``N`` LO arms, ``N·(K+2)`` route lead-ins.

    The split is the one ``layout.build_chip`` draws on layer ``(10, 0)`` and the count
    ``metrics.evaluate`` charges, so a host reading this list budgets the same channels as
    the power table, and each entry is a pad that exists in the GDS.
    """
    return [
        {key: terminal[key] for key in _HEATER_KEYS if key in terminal}
        for terminal in terminals
        if terminal.get("kind") == "thermal"
    ]


def build(
    cfg: AcceleratorConfig,
    manifest: dict[str, Any],
    manifest_path: Path | str | None = None,
) -> dict[str, Any]:
    """Assemble the contract from the configuration and the layout manifest.

    Raises ``HostInterfaceError`` when the manifest does not carry what a channel is read
    from, rather than emitting a file with plausible channel names: a pad and its net for
    each drive, heater and detector channel, and an optical port for each detector channel.
    """
    optical_ports = manifest.get("ports", {})
    terminals = manifest.get("terminals") or []
    if not terminals:
        raise HostInterfaceError(
            "the layout manifest carries no terminals; run `pta layout` or `pta all` first"
        )
    pads = {(terminal["anchor"], terminal["role"]): terminal for terminal in terminals}
    nets = manifest.get("nets") or []
    if not nets:
        raise HostInterfaceError(
            "the layout manifest carries no nets; run `pta layout` or `pta all` first"
        )
    link = metrics_module.link_parameters(cfg)

    v_pi = link.v_pi
    v_rms = _RMS_FRACTION * v_pi
    p_pair_w = v_rms**2 / link.rf_termination_ohm

    pairs = []
    for i in range(cfg.N):
        for k in range(cfg.K):
            name = f"MZM_L{i}_C{k}"
            # The layout draws both pads; a manifest that names one and not the other is
            # a build this contract cannot describe.
            wanted = [(pads.get((name, "mzm_rf_p")), "RF_P"), (pads.get((name, "mzm_rf_n")), "RF_N")]
            for terminal, label in wanted:
                if terminal is None:
                    raise HostInterfaceError(
                        f"{name} has no {label} pad in the layout manifest; "
                        "run `pta layout` or `pta all` first"
                    )
            pairs.append(
                {
                    "name": name,
                    "lane": i,
                    "line": k,
                    "wavelength_nm": float(cfg.wavelengths_um[k]) * 1000.0,
                    "terminals": {
                        "rf_p": _terminal_ref(wanted[0][0]),
                        "rf_n": _terminal_ref(wanted[1][0]),
                    },
                    "center_um": wanted[0][0]["center_um"],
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
            anchor = f"HOMODYNE_HYBRID_L{i}"
            role = f"pd_{sign.lower()}"
            pad = pads.get((anchor, role))
            if pad is None:
                raise HostInterfaceError(
                    f"{port} has no detector pad in the layout manifest; "
                    "run `pta layout` or `pta all` first"
                )
            detectors.append(
                {
                    "name": port,
                    "lane": i,
                    "sign": "positive" if sign == "POS" else "negative",
                    # The detector plane of the optical model and the bondable pad on the
                    # on-die photodiode are one channel: light terminates at the port, and
                    # the bench reads the pad's photocurrent.
                    "optical_port": port,
                    "center_um": [float(value) for value in optical_ports[port]["center"]],
                    "terminal": _terminal_ref(pad),
                }
            )

    heaters = heater_channels(terminals)
    expected_heaters = 2 * cfg.N * cfg.K + 3 * cfg.N
    if len(heaters) != expected_heaters:
        raise HostInterfaceError(
            f"the layout manifest carries {len(heaters)} heater pads, not the "
            f"{expected_heaters} trimmers the power table charges; rebuild with `pta layout`"
        )
    heater_mw = float(cfg.trim_budget_mw) * len(heaters)
    symbol_period_ps = 1000.0 / float(cfg.baud_ghz)

    # Wiring is meant to come from the netlist, so a channel naming a net the manifest does
    # not list would leave a host with a dangling reference: refuse instead of emitting it.
    net_names = {net["name"] for net in nets}
    dangling = sorted(
        (
            {reference["net"] for pair in pairs for reference in pair["terminals"].values()}
            | {channel["net"] for channel in heaters}
            | {channel["terminal"]["net"] for channel in detectors}
        )
        - net_names
    )
    if dangling:
        raise HostInterfaceError(
            f"the layout manifest's netlist is missing {len(dangling)} net(s), "
            f"starting with {dangling[0]}"
        )

    return {
        "schema": SCHEMA,
        "chip": manifest.get("chip"),
        "status": {
            "kind": "model",
            "netlist": None,
            "notes": [
                "the pads named here are drawn (RF and detector pads on layer 12/0, heaters "
                "on 10/0) but there is no S-parameter and no measured pad impedance; §6 of "
                "docs/compact-model.md is the contract for them",
                "each detector channel's terminal is a drawn pad feeding the on-die "
                "photodiode in its hybrid cell; detection.photodiode holds the baseline "
                "approximation from the drawn absorber, not a measured or solved device",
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
            "nets": len(nets),
        },
        "nets": nets,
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
            "photodiode": photodiode_module.baseline(cfg),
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
            # What the on-die diode would have to answer, before its pads can carry
            # anything. The link model reads 0.85 A/W from the config and charges a detector
            # bandwidth of 0.75·symbol_rate, but no device produces either: nothing here is
            # sized, so the rows stay null rather than repeat the assumption as a spec.
            {
                "parameter": "responsivity_source",
                "section": "2.1.2",
                "value": None,
                "reason": "0.85 A/W is a config constant; detection.photodiode gives a baseline estimate from the drawn absorber, with no measured coupling efficiency or EM solve behind it",
            },
            {
                "parameter": "junction_capacitance",
                "section": "2.1.2",
                "value": None,
                "reason": "detection.photodiode gives a baseline C_j from the drawn absorber; detector_bandwidth_ghz stays the 0.75·symbol_rate assumption because no measured RC or voltage-dependent depletion model exists",
            },
            {
                "parameter": "dark_current",
                "section": "2.1.2",
                "value": None,
                "reason": "detection.photodiode gives a baseline dark current from bulk and sidewall terms; the receiver model is shot-limited by the LO, not by a diode's dark current, and no dark current is measured",
            },
            {
                "parameter": "reverse_bias",
                "section": "2.1.2",
                "value": None,
                "reason": "the baseline photodiode uses a fixed reverse bias from the config; no bias circuit is drawn and the depletion width has no voltage dependence",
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
                "reason": "the pads exist, but no bus, register map or bond pattern does",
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
