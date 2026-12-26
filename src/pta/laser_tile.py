"""Stage-3 in-package laser tile and fibre feedthrough plan.

Stage 1 (``docs/bench-system.md``) measures the chip on a bench. Stage 2
(``docs/module-card.md``) plans the electrical card around it and keeps the light
sources external. Stage 3 puts the light source on the package: an in-package laser tile
and a fibre feedthrough that carries the tile's outputs to the chip's edge couplers.
Nothing here is a package, a tile, a feedthrough or a measurement; the card holds the
local planning choices and the report ties them to ``configs/pta.yaml``, the layout
manifest and the link budget from :mod:`pta.cpo`.

What the report states and checks:

* **ports** — the 24 optical ports of the contract: 16 light inputs (12 signal on the
  left edge and 4 LO on the right) plus 8 on-die detector planes. The feedthrough
  carries 16 fibres because the 8 ``PD`` ports are detector planes, not fibre ports. A
  manifest, when supplied, is checked for every contract port name, direction and count.
* **tile** — one CW seed laser per comb line (``K`` lasers on the golden build), the
  signal and LO launch powers from ``pta.cpo``, the tile's wall-plug power compared with
  the system model's ``power_w`` laser line, the waste heat and the monitor taps. The LO
  launch is ``K`` times the signal launch times ``10**(lo_boost_db/10)`` per lane; the
  tile combines those lines into one LO output per lane.
* **feedthrough** — the 16 single-mode fibres split 12 signal to the left edge and 4 LO
  to the right edge, the local ferrule and pitch compared with the chip's
  ``fiber_pitch``, and the detectors kept on die. Carrying detector fibres fails because
  the return optical path is not in the cpo budget.
* **thermal** — the model's ``optics_temperature_c`` against the card's local
  feedthrough face limit, and the tile's waste heat. Isothermal thermal resistance,
  fibre heating and CTE are still unmodelled, so those fields stay null with a reason.
* **link** — the one-way segment losses, per-port power, ENOB cost and recovery from
  ``pta.cpo`` and ``configs/pta.yaml``, so the tile plan and the package link cannot
  disagree.

The card and report carry ``status: local``: the tile partition, monitor taps, ferrule,
fibre pitch and temperature limit are ours, and the loss and launch figures are model
outputs, not measurements.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from . import cpo as cpo_module
from . import metrics as metrics_module
from .config import AcceleratorConfig

SCHEMA = "pta-laser-tile/1"

#: The shipped card. Resolved against the repository, not the working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
CARD_PATH = REPO_ROOT / "configs" / "laser_tile.yaml"

#: The one tile source the card currently supports: one CW seed laser per comb line.
_TILE_SOURCE = "cw_laser_per_line"

#: Port directions in the layout contract: signal enters left, LO enters right.
_SIGNAL_DIRECTION = 0.0
_LO_DIRECTION = 180.0

#: The detector planes are on die; their manifest ports point out of the hybrid.
_DETECTOR_DIRECTION = 180.0


class LaserTileError(ValueError):
    """The card, the configuration or the manifest cannot be read as this module needs."""


@dataclass(frozen=True)
class TileRule:
    source: str
    lasers_per_line: int
    monitor_taps_per_output: int


@dataclass(frozen=True)
class FeedthroughRule:
    fibre_type: str
    ferrule: str
    pitch_um: float
    max_temperature_c: float
    carry_detector_fibres: bool


@dataclass(frozen=True)
class LaserTileCard:
    name: str
    status: str
    source: str
    tile: TileRule
    feedthrough: FeedthroughRule


def _positive_int(value: Any, where: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise LaserTileError(
            f"{where} must be a whole number of at least {minimum}, got {value!r}"
        )
    return int(value)


def _positive_number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0.0:
        raise LaserTileError(f"{where} must be a positive number, got {value!r}")
    return float(value)


def _required_text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LaserTileError(f"{where} must be a non-empty string, got {value!r}")
    return value.strip()


def _required_bool(value: Any, where: str) -> bool:
    if not isinstance(value, bool):
        raise LaserTileError(f"{where} must be true or false, got {value!r}")
    return value


def load_card(path: str | Path | None = None) -> LaserTileCard:
    """Read and check the stage-3 card.

    A missing or half-filled card is an error, never a quiet default: every choice the
    report prints has to be a decision someone wrote down.
    """
    card_path = CARD_PATH if path is None else Path(path)
    if not card_path.is_file():
        raise LaserTileError(f"laser tile card not found: {card_path}")
    try:
        payload = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise LaserTileError(f"card {card_path} is not valid YAML: {exc}") from exc
    if not isinstance(payload, dict):
        raise LaserTileError(f"card {card_path} is not a mapping")

    try:
        tile_raw = payload["tile"]
        feedthrough_raw = payload["feedthrough"]
        parsed = LaserTileCard(
            name=str(payload["name"]),
            status=str(payload["status"]),
            source=str(payload.get("source", "")),
            tile=TileRule(
                source=_required_text(tile_raw["source"], "tile.source"),
                lasers_per_line=_positive_int(
                    tile_raw["lasers_per_line"], "tile.lasers_per_line"
                ),
                monitor_taps_per_output=_positive_int(
                    tile_raw["monitor_taps_per_output"],
                    "tile.monitor_taps_per_output",
                    0,
                ),
            ),
            feedthrough=FeedthroughRule(
                fibre_type=_required_text(
                    feedthrough_raw["fibre_type"], "feedthrough.fibre_type"
                ),
                ferrule=_required_text(feedthrough_raw["ferrule"], "feedthrough.ferrule"),
                pitch_um=_positive_number(
                    feedthrough_raw["pitch_um"], "feedthrough.pitch_um"
                ),
                max_temperature_c=_positive_number(
                    feedthrough_raw["max_temperature_c"],
                    "feedthrough.max_temperature_c",
                ),
                carry_detector_fibres=_required_bool(
                    feedthrough_raw["carry_detector_fibres"],
                    "feedthrough.carry_detector_fibres",
                ),
            ),
        )
    except KeyError as exc:
        raise LaserTileError(f"card {card_path} has no {exc.args[0]!r} entry") from exc

    if parsed.tile.source != _TILE_SOURCE:
        raise LaserTileError(
            f"tile.source must be {_TILE_SOURCE!r}, got {parsed.tile.source!r}"
        )
    return parsed


def _check(check: str, passes: bool, detail: str) -> dict[str, Any]:
    return {"check": check, "passes": bool(passes), "detail": detail}


def _angle_close(actual: float, expected: float, tolerance: float = 1e-6) -> bool:
    difference = (actual - expected + 180.0) % 360.0 - 180.0
    return abs(difference) <= tolerance


def build(
    cfg: AcceleratorConfig,
    card: LaserTileCard,
    manifest: dict[str, Any] | None = None,
    manifest_path: Path | str | None = None,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the stage-3 laser tile and fibre feedthrough plan and check it."""
    if cfg.laser_wpe <= 0.0:
        raise LaserTileError("laser_wpe must be positive to state tile wall-plug power")
    system = metrics if metrics is not None else metrics_module.evaluate(cfg, variation=False)
    cpo_payload = cpo_module.build(cfg)
    budget = cpo_payload["budget"]
    receiver = cpo_payload["receiver"]
    recovery = cpo_payload["recovery"]

    n, k = cfg.N, cfg.K
    signal_inputs = n * k
    lo_inputs = n
    detector_planes = 2 * n
    total_ports = signal_inputs + lo_inputs + detector_planes
    light_outputs = signal_inputs + lo_inputs

    signal_launch_mw = float(budget["launch_mw_per_line"])
    lo_launch_mw = float(budget["launch_mw_per_lo_port"])
    lo_launch_mw_per_line = lo_launch_mw / k if k else 0.0
    signal_optical_mw = signal_inputs * signal_launch_mw
    lo_optical_mw = lo_inputs * lo_launch_mw
    optical_total_mw = signal_optical_mw + lo_optical_mw

    laser_wpe = float(cfg.laser_wpe)
    wall_plug_w = (optical_total_mw / 1000.0) / laser_wpe
    waste_heat_w = wall_plug_w - optical_total_mw / 1000.0
    laser_count = k * card.tile.lasers_per_line
    per_laser_optical_mw = optical_total_mw / laser_count
    monitor_taps = light_outputs * card.tile.monitor_taps_per_output

    carry_detector_fibres = bool(card.feedthrough.carry_detector_fibres)
    detector_fibres = detector_planes if carry_detector_fibres else 0
    feedthrough_fibres = light_outputs + detector_fibres
    optics_temperature_c = float(cfg.optics_temperature_c)
    feedthrough_max_c = float(card.feedthrough.max_temperature_c)
    thermal_headroom_k = feedthrough_max_c - optics_temperature_c

    # -- ports: the contract table, held to the manifest when one is supplied -----------
    port_problems: list[str] = []
    manifest_note = "no layout manifest supplied, so the contract port table is not checked against a build"
    if manifest is not None:
        ports_map = manifest.get("ports")
        if not isinstance(ports_map, dict) or not ports_map:
            raise LaserTileError(
                "the layout manifest carries no ports; run `pta layout` or `pta all` first"
            )
        expected: list[tuple[str, float | None]] = []
        for i in range(n):
            for line in range(k):
                expected.append((f"COMB_SIG_IN_{i}_{line}", _SIGNAL_DIRECTION))
        for i in range(n):
            expected.append((f"COMB_LO_IN_{i}", _LO_DIRECTION))
        for i in range(n):
            for sign in ("POS", "NEG"):
                expected.append((f"PD_{sign}_{i}", _DETECTOR_DIRECTION))
        missing = [name for name, _direction in expected if name not in ports_map]
        if len(ports_map) != total_ports:
            port_problems.append(
                f"manifest has {len(ports_map)} optical port(s), expected {total_ports}"
            )
        if missing:
            port_problems.append(
                f"{len(missing)} contract port(s) are not in the layout manifest, "
                f"starting with {missing[0]}"
            )
        for name, expected_direction in expected:
            entry = ports_map.get(name)
            if not isinstance(entry, dict) or expected_direction is None:
                continue
            actual = entry.get("direction")
            if isinstance(actual, bool) or not isinstance(actual, (int, float)):
                port_problems.append(f"manifest port {name} has no numeric direction")
            elif not _angle_close(float(actual), expected_direction):
                port_problems.append(
                    f"manifest port {name} has direction {float(actual):g} deg, "
                    f"expected {expected_direction:g} deg"
                )
        if not port_problems:
            manifest_note = "manifest and contract agree"
    port_detail = (
        f"{total_ports} optical port(s): {light_outputs} light inputs "
        f"({signal_inputs} signal left, {lo_inputs} LO right) + {detector_planes} on-die "
        f"detector planes; feedthrough carries {feedthrough_fibres} fibre(s); "
        + (manifest_note if not port_problems else "; ".join(port_problems[:3]))
    )
    port_check = _check("ports", not port_problems, port_detail)

    # -- tile --------------------------------------------------------------------------
    tile_problems: list[str] = []
    system_laser_w = float(system["power_w"]["laser"])
    if abs(wall_plug_w - system_laser_w) > 1e-9:
        tile_problems.append(
            f"tile wall-plug power {wall_plug_w:.6f} W disagrees with the system model's "
            f"laser power {system_laser_w:.6f} W"
        )
    wavelengths_nm = [float(wavelength) * 1000.0 for wavelength in cfg.wavelengths_um]
    wavelength_text = "/".join(f"{value:.0f}" for value in wavelengths_nm)
    tile = {
        "source": card.tile.source,
        "lasers_per_line": card.tile.lasers_per_line,
        "lasers": laser_count,
        "wavelengths_nm": wavelengths_nm,
        "laser_wpe": laser_wpe,
        "lo_boost_db": float(cfg.lo_boost_db),
        "signal_outputs": signal_inputs,
        "lo_outputs": lo_inputs,
        "signal_launch_mw_per_port": signal_launch_mw,
        "lo_launch_mw_per_port": lo_launch_mw,
        "lo_launch_mw_per_line": lo_launch_mw_per_line,
        "signal_optical_mw_total": signal_optical_mw,
        "lo_optical_mw_total": lo_optical_mw,
        "optical_launch_mw_total": optical_total_mw,
        "per_laser_optical_mw": per_laser_optical_mw,
        "lo_combiners": lo_inputs,
        "monitor_taps_per_output": card.tile.monitor_taps_per_output,
        "monitor_taps": monitor_taps,
        "monitor_taps_note": "monitor tap loss and photodiode power are not modelled",
        "wall_plug_w": wall_plug_w,
        "waste_heat_w": waste_heat_w,
    }
    tile_detail = (
        f"{laser_count} CW seed laser(s) ({card.tile.lasers_per_line} per comb line) at "
        f"{wavelength_text} nm; optical launch {optical_total_mw:.2f} mW "
        f"({signal_optical_mw:.2f} signal + {lo_optical_mw:.2f} LO; "
        f"{signal_launch_mw:g} mW per signal port, {lo_launch_mw:.2f} mW per LO port); "
        f"{per_laser_optical_mw:.2f} mW per laser; {wall_plug_w:.3f} W wall-plug at "
        f"{laser_wpe * 100.0:.0f}% efficiency; {waste_heat_w:.3f} W waste heat; "
        f"{monitor_taps} monitor tap(s), loss not modelled"
    )
    tile_check = _check(
        "tile",
        not tile_problems,
        "; ".join(tile_problems[:3]) if tile_problems else tile_detail,
    )

    # -- feedthrough -------------------------------------------------------------------
    feedthrough_problems: list[str] = []
    if carry_detector_fibres:
        feedthrough_problems.append(
            "carry_detector_fibres is true, but the 8 detector ports are on-die in this "
            "plan and no return optical path is budgeted"
        )
    chip_pitch_um = float(cfg.fiber_pitch)
    if abs(card.feedthrough.pitch_um - chip_pitch_um) > 1e-9:
        feedthrough_problems.append(
            f"feedthrough pitch {card.feedthrough.pitch_um:g} um differs from the chip's "
            f"fibre pitch {chip_pitch_um:g} um"
        )
    feedthrough = {
        "fibres": feedthrough_fibres,
        "signal_fibres": signal_inputs,
        "lo_fibres": lo_inputs,
        "detector_fibres": detector_fibres,
        "detector_planes_on_die": detector_planes if not carry_detector_fibres else 0,
        "edges": {"signal": "left", "lo": "right"},
        "fibre_type": card.feedthrough.fibre_type,
        "ferrule": card.feedthrough.ferrule,
        "pitch_um": float(card.feedthrough.pitch_um),
        "chip_fibre_pitch_um": chip_pitch_um,
        "carry_detector_fibres": carry_detector_fibres,
    }
    feedthrough_detail = (
        f"{feedthrough_fibres} fibre(s): {signal_inputs} signal to the left edge and "
        f"{lo_inputs} LO to the right edge; {detector_planes - detector_fibres} detector "
        f"plane(s) stay on-die ({detector_fibres} detector fibre(s)); "
        f"{card.feedthrough.fibre_type} in {card.feedthrough.ferrule} at "
        f"{card.feedthrough.pitch_um:g} um pitch (chip pitch {chip_pitch_um:g} um)"
    )
    feedthrough_check = _check(
        "feedthrough",
        not feedthrough_problems,
        "; ".join(feedthrough_problems[:3]) if feedthrough_problems else feedthrough_detail,
    )

    # -- thermal -----------------------------------------------------------------------
    thermal_problems: list[str] = []
    if optics_temperature_c > feedthrough_max_c + 1e-9:
        thermal_problems.append(
            f"optics target {optics_temperature_c:g} C exceeds the feedthrough local face "
            f"limit {feedthrough_max_c:g} C"
        )
    thermal = {
        "optics_temperature_c": optics_temperature_c,
        "feedthrough_max_temperature_c": feedthrough_max_c,
        "headroom_k": thermal_headroom_k,
        "tile_waste_heat_w": waste_heat_w,
        "thermal_isolation": None,
        "thermal_isolation_reason": (
            "no thermal resistance, fibre heating, CTE or package thermal model exists"
        ),
    }
    thermal_detail = (
        f"optics target {optics_temperature_c:g} C against local feedthrough face limit "
        f"{feedthrough_max_c:g} C ({thermal_headroom_k:g} K headroom); tile waste heat "
        f"{waste_heat_w:.3f} W; no thermal resistance, isolation or fibre heating model exists"
    )
    thermal_check = _check(
        "thermal",
        not thermal_problems,
        "; ".join(thermal_problems[:3]) if thermal_problems else thermal_detail,
    )

    # -- link budget: reused from pta.cpo, never re-derived here -----------------------
    link_problems: list[str] = []
    one_way_loss_db = float(budget["one_way_loss_db"])
    if abs(one_way_loss_db - float(cfg.cpo_one_way_loss_db)) > 1e-9:
        link_problems.append(
            f"cpo one-way loss {one_way_loss_db:.6f} dB disagrees with the config segment "
            f"sum {cfg.cpo_one_way_loss_db:.6f} dB"
        )
    for segment in budget["segments"]:
        key = segment["config_key"]
        expected_loss = float(getattr(cfg, key))
        if abs(float(segment["loss_db"]) - expected_loss) > 1e-9:
            link_problems.append(
                f"segment {segment['name']} loss {segment['loss_db']} dB disagrees with "
                f"config {key} {expected_loss} dB"
            )
        if segment.get("source") != "assumption":
            link_problems.append(
                f"segment {segment['name']} source is {segment.get('source')!r}, "
                "expected 'assumption'"
            )
    if abs(signal_launch_mw - float(budget["launch_mw_per_line"])) > 1e-9:
        link_problems.append("signal launch disagrees with the cpo link budget")
    if abs(lo_launch_mw - float(budget["launch_mw_per_lo_port"])) > 1e-9:
        link_problems.append("LO launch disagrees with the cpo link budget")
    link_budget = {
        "one_way_loss_db": one_way_loss_db,
        "segments": budget["segments"],
        "power_at_signal_port_dbm": float(budget["power_at_signal_port_dbm"]),
        "power_at_lo_port_dbm": float(budget["power_at_lo_port_dbm"]),
        "enob_on_chip_bits": float(receiver["enob_on_chip_bits"]),
        "enob_with_link_bits": float(receiver["enob_with_link_bits"]),
        "snr_cost_db": float(receiver["snr_cost_db"]),
        "recovery_laser_mw_per_line": float(recovery["laser_mw_per_line"]),
        "recovery_power_w_total": float(recovery["power_w_total"]),
        "recovery_power_increase_w": float(
            recovery["power_w_total"] - recovery["power_w_on_chip"]
        ),
        "note": (
            "read from pta.cpo and configs/pta.yaml; back-reflection, connector "
            "repeatability and polarisation are not modelled"
        ),
    }
    segment_losses = " + ".join(f"{float(segment['loss_db']):g}" for segment in budget["segments"])
    link_detail = (
        f"{one_way_loss_db:.2f} dB one-way from pta.cpo ({segment_losses} dB); at the chip "
        f"{link_budget['power_at_signal_port_dbm']:.2f} dBm signal and "
        f"{link_budget['power_at_lo_port_dbm']:.2f} dBm LO; ENOB "
        f"{link_budget['enob_on_chip_bits']:.2f} -> "
        f"{link_budget['enob_with_link_bits']:.2f} bits, "
        f"{link_budget['recovery_laser_mw_per_line']:.2f} mW/line restores it "
        f"(+{link_budget['recovery_power_increase_w']:.2f} W wall-plug); "
        "back-reflection and polarisation are not modelled"
    )
    link_check = _check(
        "link",
        not link_problems,
        "; ".join(link_problems[:3]) if link_problems else link_detail,
    )

    checks = [port_check, tile_check, feedthrough_check, thermal_check, link_check]
    failures = [check for check in checks if not check["passes"]]
    return {
        "schema": SCHEMA,
        "name": card.name,
        "status": card.status,
        "source": card.source,
        "ports": {
            "optical_ports": total_ports,
            "light_inputs": light_outputs,
            "signal_inputs": signal_inputs,
            "lo_inputs": lo_inputs,
            "detector_planes": detector_planes,
            "detector_fibres": detector_fibres,
            "feedthrough_fibres": feedthrough_fibres,
            "by_edge": {
                "signal": {"edge": "left", "fibres": signal_inputs},
                "lo": {"edge": "right", "fibres": lo_inputs},
            },
            "manifest_ports_verified": manifest is not None,
        },
        "tile": tile,
        "feedthrough": feedthrough,
        "thermal": thermal,
        "link_budget": link_budget,
        "checks": checks,
        "failures": failures,
        "passes": not failures,
        "provenance": {
            "manifest": None if manifest_path is None else str(manifest_path),
            "metrics": "metrics.evaluate(cfg, variation=False)" if metrics is None else "supplied",
            "link_budget": "cpo.build(cfg)",
            "config": cfg.to_dict(),
        },
    }


@dataclass(frozen=True)
class LaserTileResult:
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
) -> LaserTileResult:
    """Write the stage-3 report to ``artifacts/laser_tile_report.json``.

    A layout manifest beside the artifacts is used to hold the port table when it exists.
    If a manifest path was given explicitly and is missing, that is an error; with no
    manifest the plan is still built from the configuration contract.
    """
    card = load_card(card_path)
    source = Path(manifest_path) if manifest_path is not None else cfg.path("layout")
    manifest: dict[str, Any] | None = None
    if source.is_file():
        try:
            manifest = json.loads(source.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise LaserTileError(f"cannot read {source}: not valid JSON") from exc
    elif manifest_path is not None:
        raise LaserTileError(f"layout manifest not found: {source}")
    payload = build(
        cfg,
        card,
        manifest=manifest,
        manifest_path=source if manifest is not None else None,
        metrics=metrics,
    )
    return LaserTileResult(report=payload, report_path=_write(payload, cfg.path("laser_tile")))


def summarize(payload: dict[str, Any]) -> str:
    """One line for the CLI: tile count, feedthrough fibres, package loss and checks."""
    tile = payload["tile"]
    feedthrough = payload["feedthrough"]
    link = payload["link_budget"]
    checks = payload["checks"]
    failed = sum(1 for check in checks if not check["passes"])
    return (
        f"laser tile: {tile['lasers']} CW laser(s), {feedthrough['fibres']} fibre(s) "
        f"({feedthrough['signal_fibres']} signal + {feedthrough['lo_fibres']} LO), "
        f"{link['one_way_loss_db']:.2f} dB package path, "
        f"{tile['wall_plug_w']:.3f} W wall-plug; "
        f"{len(checks) - failed}/{len(checks)} checks pass"
    )
