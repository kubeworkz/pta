"""The in-package optical link between the host GPU and this chip.

``docs/compact-model.md`` §2 is the chip's optical boundary and §2.1 the electrical contract
with the host die (grxgpu). This module is the third piece of that boundary: with a
co-packaged (CPO) chiplet partition the combs arrive through an in-package path instead of a
fibre pigtail, and that path is neither in ``chip_smatrix.npz`` (which starts at the port
plane) nor in ``host_interface.json`` (which is electrical). It is a loss budget and a lane
map, so it gets its own file.

Only light crosses this link. ``COMB_SIG_IN_{i}_{k}`` feeds ``MZM_L{i}_C{k}.OPT_IN``, the
modulator's own optical input, so the comb arrives unmodulated; the operand crosses on the
twelve differential pairs of §2.1.1 and no data is modulated in this path. The ``PD_*``
ports are the reverse direction, light out of the hybrid into on-die detectors.

Every number here is read from the configuration: the three segment losses are
``cpo_tx_coupling_db``, ``cpo_package_path_db`` and ``cpo_rx_coupling_db``, and the receiver
cost comes from ``metrics.evaluate`` with the same loss handed to it as
``LinkParameters.cpo_link_loss_db``. Nothing is re-derived by hand, so the file cannot drift
from the link model it describes.

What this module cannot check, and does not claim:

* that a package exists — no connector, fibre array, chiplet or bond pattern has been built,
  so each segment is recorded with ``source: "assumption"`` and its value is a placeholder
  for a package design, not a vendor figure;
* back-reflection, connector repeatability or polarisation — none is modelled, so the budget
  is a one-way, worst-case-free arithmetic sum;
* where the photodiodes are — §2.1.2 models them on the chip, and that is the partition this
  plan assumes; if the GPU chiplet carries them the 8 ``PD_*`` outputs become a second optical
  path that pays the same loss again, and the ``detector_location`` row stays ``null``;
* anything about the GPU's transmitter chiplet (ring or MZM, lane count, per-lane rate, WDM
  grid) or about in-package thermal crosstalk (§7 has no thermal model).

The port names are the §2 contract. When a layout manifest is supplied every name is checked
against it and a missing port is refused; when there is none the plan is still built, because
the contract does not need a build to be stated, and ``provenance.ports_verified`` records
that the names were not checked against a manifest.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from . import metrics as metrics_module
from . import variation as variation_module
from .config import AcceleratorConfig

SCHEMA = "pta-cpo-link/1"

#: The one-way segments of the in-package path, in the order the light travels. Each is a
#: field on ``AcceleratorConfig`` and is read, never restated, so the artifact and the config
#: cannot disagree about a segment's loss.
_SEGMENTS = (
    ("tx_coupling", "cpo_tx_coupling_db", "package light source to the package waveguide"),
    ("package_path", "cpo_package_path_db", "in-package waveguide or fibre route, per path"),
    ("rx_coupling", "cpo_rx_coupling_db", "package to the chip's edge coupler"),
)


class CpoLinkError(ValueError):
    """The link plan cannot be built from this configuration or manifest."""


def _dbm(power_mw: float) -> float:
    """Power in dBm; a non-positive launch is refused before this is called."""
    return 10.0 * math.log10(power_mw)


def signal_ports(cfg: AcceleratorConfig) -> list[dict[str, Any]]:
    """One lane per ``(lane, line)``: the ``COMB_SIG_IN_{i}_{k}`` ports of §2."""
    return [
        {
            "lane": i,
            "line": k,
            "wavelength_nm": float(cfg.wavelengths_um[k]) * 1000.0,
            "port": f"COMB_SIG_IN_{i}_{k}",
            "block_port": f"MZM_L{i}_C{k}.OPT_IN",
        }
        for i in range(cfg.N)
        for k in range(cfg.K)
    ]


def lo_ports(cfg: AcceleratorConfig) -> list[dict[str, Any]]:
    """One lane per row: the ``COMB_LO_IN_{i}`` ports, each carrying the whole LO comb."""
    return [
        {
            "lane": i,
            "port": f"COMB_LO_IN_{i}",
            "block_port": f"HOMODYNE_HYBRID_L{i}.LO_IN",
            "lines": cfg.K,
        }
        for i in range(cfg.N)
    ]


def detector_ports(cfg: AcceleratorConfig) -> list[dict[str, Any]]:
    """One balanced pair per row: the ``PD_POS_{i}``/``PD_NEG_{i}`` ports of §2."""
    return [
        {
            "lane": i,
            "ports": [f"PD_POS_{i}", f"PD_NEG_{i}"],
            "block_ports": [
                f"HOMODYNE_HYBRID_L{i}.PD_POS",
                f"HOMODYNE_HYBRID_L{i}.PD_NEG",
            ],
            "detection": "on-die balanced pair (§2.1.2); no return optical path is modelled",
        }
        for i in range(cfg.N)
    ]


def thermal_budget(cfg: AcceleratorConfig) -> dict[str, Any]:
    """Mux trim reach in kelvin at the configured operating point.

    The chain is ``variation``'s, not a second derivation: ``dn_eff/dT`` moves a resonance
    by ``lambda*dn/n_g``, ``tuning_power_mw`` prices one nanometre of that at the model's pi
    per 2.5 mW, and the trim budget divides out into kelvin. Nothing is restated, so the
    figure moves when the config, the process card or the budget does.

    ``reach_k`` is a ceiling, not a margin: it is only as good as the assumed heater
    efficiency, and no heater has been measured. ``reach_k_derated`` is the same ceiling
    divided by ``heater_mw_per_pi_design`` over that nominal, and it is the figure to quote.
    """
    process = variation_module.default_process()
    fwhm_nm = float(np.mean(variation_module.fwhm_nm(cfg)))
    linewidths_per_k = float(variation_module.shift_per_unit_nm(cfg, process)["temperature_k"])
    pm_per_k = linewidths_per_k * fwhm_nm * 1e3

    centre = len(cfg.wavelengths_um) // 2
    mw_per_nm = float(variation_module.tuning_power_mw(cfg, np.ones(len(cfg.wavelengths_um)))[centre])
    reach_nm = float(cfg.trim_budget_mw) / mw_per_nm
    ring_fsr_nm = float(variation_module.fsr_nm(cfg))

    nominal_c = float(cfg.temperature_k) - 273.15
    rise_k = float(cfg.optics_temperature_c) - nominal_c
    model_mw_per_pi = float(variation_module.HEATER_MW_PER_PI)
    design_mw_per_pi = float(cfg.heater_mw_per_pi_design)
    divisor = design_mw_per_pi / model_mw_per_pi
    reach_k = reach_nm * 1e3 / pm_per_k
    return {
        "operating_temperature_c": float(cfg.optics_temperature_c),
        "nominal_temperature_c": nominal_c,
        "rise_over_nominal_k": rise_k,
        "fwhm_pm": fwhm_nm * 1e3,
        # The reach is only single-valued while it stays inside one FSR, and the config's
        # comment used to state that FSR as a plausible guess; it is computed here instead.
        "ring_fsr_nm": ring_fsr_nm,
        "reach_fraction_of_fsr": reach_nm / ring_fsr_nm,
        "shift_pm_per_k": pm_per_k,
        "linewidths_per_k": linewidths_per_k,
        "shift_at_operating_nm": rise_k * pm_per_k / 1e3,
        "linewidths_at_operating": rise_k * linewidths_per_k,
        "mw_per_nm": mw_per_nm,
        # A negative rise would need cooling, which a heater cannot supply: null plus a
        # reason, rather than a negative number that reads as a real power.
        "trim_mw_at_operating": (
            None if rise_k <= 0.0 else rise_k * pm_per_k / 1e3 * mw_per_nm
        ),
        "trim_mw_at_operating_reason": (
            None
            if rise_k > 0.0
            else f"the operating point is {abs(rise_k):.1f} K below the model's nominal, so "
            "the rings would need cooling and a heater cannot supply it; stated as null "
            "rather than a negative power"
        ),
        "reach_nm": reach_nm,
        "reach_k": reach_k,
        # Nothing to cover is infinite headroom, which JSON must not carry: null says it.
        "headroom": None if rise_k <= 0.0 else reach_k / rise_k,
        "budget_mw": float(cfg.trim_budget_mw),
        "heater_mw_per_pi_model": model_mw_per_pi,
        "heater_mw_per_pi_design": design_mw_per_pi,
        # A weaker heater divides the reach one-for-one, so the divisor is the whole derating.
        "heater_efficiency_divisor": divisor,
        "reach_k_derated": reach_k / divisor,
        "headroom_derated": None if rise_k <= 0.0 else reach_k / divisor / rise_k,
        "note": "reach_k is a ceiling at the model's pi per 2.5 mW; reach_k_derated divides "
        "it by heater_mw_per_pi_design over that nominal and is the figure to quote",
    }


def build(
    cfg: AcceleratorConfig,
    manifest: dict[str, Any] | None = None,
    manifest_path: Path | str | None = None,
) -> dict[str, Any]:
    """Assemble the link plan from the configuration and, optionally, the layout manifest.

    ``manifest`` is only a check on the port names: when it is given, every port the plan
    names has to exist in it, and a missing one raises ``CpoLinkError`` rather than emitting
    a lane map that points at a port the build does not have.
    """
    loss_db = cfg.cpo_one_way_loss_db
    if loss_db < 0.0:
        raise CpoLinkError("the co-packaged path loss cannot be negative")
    if cfg.laser_mw_per_line <= 0.0:
        raise CpoLinkError("laser_mw_per_line must be positive to state a launch power")

    tx = signal_ports(cfg)
    lo = lo_ports(cfg)
    rx = detector_ports(cfg)

    if manifest is not None:
        ports = manifest.get("ports") or {}
        if not ports:
            raise CpoLinkError(
                "the layout manifest carries no ports; rebuild with `pta layout` or pass "
                "the plan without a manifest"
            )
        named = [lane["port"] for lane in tx + lo]
        named += [name for pair in rx for name in pair["ports"]]
        missing = sorted(name for name in named if name not in ports)
        if missing:
            raise CpoLinkError(
                f"{len(missing)} contract port(s) are not in the layout manifest, "
                f"starting with {missing[0]}"
            )

    link = metrics_module.link_parameters(cfg)
    # The golden metrics describe the on-chip path alone; `link_parameters` leaves the package
    # at zero so `pta all` does not acquire a package it does not have.
    on_chip = metrics_module.evaluate(cfg, link=link, variation=False)
    packaged = metrics_module.evaluate(
        cfg, link=replace(link, cpo_link_loss_db=loss_db), variation=False
    )

    # One option for the loss: more laser. The receiver is shot-limited by the LO, so SNR
    # follows the signal power and 10^(L/10) more per line buys L dB back — at wall-plug cost.
    boost_db = loss_db
    boost = 10.0 ** (boost_db / 10.0)
    boosted_cfg = cfg.with_overrides(laser_mw_per_line=cfg.laser_mw_per_line * boost)
    boosted = metrics_module.evaluate(
        boosted_cfg,
        link=replace(metrics_module.link_parameters(boosted_cfg), cpo_link_loss_db=loss_db),
        variation=False,
    )

    package_transmission = 10.0 ** (-loss_db / 10.0)
    launch_mw = float(cfg.laser_mw_per_line)
    lo_launch_mw = float(cfg.K) * launch_mw * 10.0 ** (cfg.lo_boost_db / 10.0)
    for lane in tx:
        lane["launch_mw"] = launch_mw
        lane["power_at_port_dbm"] = _dbm(launch_mw * package_transmission)
    for lane in lo:
        lane["launch_mw"] = lo_launch_mw
        lane["power_at_port_dbm"] = _dbm(lo_launch_mw * package_transmission)

    on_chip_loss_db = float(
        cfg.mux_loss_db + cfg.mod_insertion_db + cfg.taper_loss_db + cfg.hybrid_excess_db
    )
    snr_cost_db = on_chip["snr_db"] - packaged["snr_db"]

    return {
        "schema": SCHEMA,
        "status": {
            "kind": "model",
            "measured": False,
            "notes": [
                "every loss is read from configs/pta.yaml and each segment carries "
                "source:assumption: no connector, fibre array or chiplet has been built",
                "the port names are the §2 contract; they are checked against "
                "layout_manifest.json only when a manifest is supplied",
                "the detector partition is §2.1.2's: balanced pairs on the chip, so the "
                "8 PD ports are electrical afterwards and the plan has no return path",
                "the SNR cost is conditional: below the path's dB while the received LO "
                "sets the noise (signal and LO fall together), above it once the TIA's "
                "fixed floor dominates, where it tends to twice the path loss",
            ],
        },
        "partition": {
            "carries": "light only. COMB_SIG_IN_{i}_{k} feeds MZM_L{i}_C{k}.OPT_IN, the "
            "modulator's own optical input, so the comb arrives unmodulated; the operand "
            "crosses on the twelve differential pairs of §2.1.1 and no data is modulated "
            "in this path",
            "signal": "package light source -> COMB_SIG_IN_{i}_{k}, CW, one path per "
            "(lane, line)",
            "lo": "package light source -> COMB_LO_IN_{i}, CW, one path per row",
            "detection": "on-die balanced pairs at PD_POS_{i}/PD_NEG_{i} (§2.1.2): light "
            "out, photocurrent in, so there is no return optical path",
            "return_path": None,
        },
        "counts": {
            "N": cfg.N,
            "K": cfg.K,
            "tx_lanes": len(tx),
            "lo_lanes": len(lo),
            "rx_pairs": len(rx),
            "optical_ports": len(tx) + len(lo) + 2 * len(rx),
            "signal_bitrate_gb_s": float(cfg.N * cfg.K * cfg.baud_ghz),
        },
        "budget": {
            "segments": [
                {
                    "name": name,
                    "config_key": key,
                    "description": description,
                    "loss_db": float(getattr(cfg, key)),
                    "source": "assumption",
                }
                for name, key, description in _SEGMENTS
            ],
            "one_way_loss_db": float(loss_db),
            "on_chip_loss_db": on_chip_loss_db,
            "on_chip_transmission": float(on_chip["receiver"]["link_transmission"]),
            "package_transmission": package_transmission,
            "launch_mw_per_line": launch_mw,
            "launch_mw_per_lo_port": lo_launch_mw,
            "power_at_signal_port_dbm": _dbm(launch_mw * package_transmission),
            "power_at_lo_port_dbm": _dbm(lo_launch_mw * package_transmission),
            "note": "one one-way path per signal port and per LO port; back-reflection, "
            "connector repeatability and polarisation are not modelled",
        },
        "receiver": {
            "snr_db_on_chip": float(on_chip["snr_db"]),
            "enob_on_chip_bits": float(on_chip["enob_bits"]),
            "snr_db_with_link": float(packaged["snr_db"]),
            "enob_with_link_bits": float(packaged["enob_bits"]),
            "snr_cost_db": float(snr_cost_db),
            "enob_cost_bits": float(on_chip["enob_bits"] - packaged["enob_bits"]),
            "note": "at this launch power. While the received LO sets the noise the cost "
            "stays below the path's dB, because signal and LO fall together; once the "
            "TIA's fixed floor dominates it rises toward twice the path loss, so neither "
            "number is a bound on the other",
        },
        "recovery": {
            "laser_boost_db": float(boost_db),
            "laser_mw_per_line": float(boosted_cfg.laser_mw_per_line),
            "enob_bits": float(boosted["enob_bits"]),
            "power_w_total": float(boosted["power_w"]["total"]),
            "power_w_on_chip": float(on_chip["power_w"]["total"]),
            "tops_per_w": float(boosted["tops_per_w"]),
            "note": "the loss can be paid in laser power instead of ENOB: restoring the "
            "signal power restores SNR, so 10^(L/10) more per line recovers the on-chip "
            "receiver point and is charged into wall-plug power",
        },
        "thermal": thermal_budget(cfg),
        "lanes": {"tx": tx, "lo": lo, "rx": rx},
        "tbd": [
            {
                "parameter": "detector_location",
                "section": "2.2",
                "value": None,
                "reason": "this plan assumes §2.1.2's on-die pairs; if the GPU chiplet "
                "carries the photodiodes the 8 PD ports become an optical link that pays "
                "the same one-way loss again and the return path is not in this budget",
            },
            {
                "parameter": "host_light_source",
                "section": "2.2",
                "value": None,
                "reason": "no light source is specified: the laser, its per-line power and "
                "its WDM grid are the host's to state. No data crosses this path, so a "
                "transmitter chiplet is not part of this budget",
            },
            {
                "parameter": "heater_efficiency",
                "section": "2.2",
                "value": None,
                "reason": "the trim reach is the model's pi per 2.5 mW; no heater has been "
                "measured (or sized from a measured pi-per-mW), so the kelvin figure is a "
                "ceiling and divides down one-for-one with a weaker heater",
            },
            {
                "parameter": "connector",
                "section": "2.2",
                "value": None,
                "reason": "no edge coupler, fibre array or connector model exists, so the "
                "coupling segments are placeholders rather than a chosen part",
            },
            {
                "parameter": "package_thermal",
                "section": "2.2",
                "value": None,
                "reason": "no in-package thermal model (§7), so the 36 trimmers' effect on "
                "the host chiplet and the connector is unbounded here",
            },
        ],
        "provenance": {
            "manifest": None if manifest_path is None else str(manifest_path),
            "ports_verified": manifest is not None,
            "config": cfg.to_dict(),
        },
    }


def export(
    cfg: AcceleratorConfig,
    manifest_path: Path | str | None = None,
    out_path: Path | str | None = None,
) -> Path:
    """Write the link plan to ``artifacts/cpo_link.json``.

    A layout manifest beside the artifacts is used to check the port names when it exists.
    Its absence is not an error: the port table is §2's contract and does not depend on a
    build, so the plan is written with ``ports_verified: false`` instead.
    """
    source = Path(manifest_path) if manifest_path is not None else cfg.path("layout")
    manifest: dict[str, Any] | None = None
    if source.exists():
        try:
            manifest = json.loads(source.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise CpoLinkError(f"cannot read {source}: not valid JSON") from exc

    payload = build(cfg, manifest, manifest_path=source if manifest is not None else None)
    destination = Path(out_path) if out_path is not None else cfg.path("cpo_link")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return destination
