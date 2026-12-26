"""Stage-3 package assembly drawing for the laser tile and fibre feedthrough.

The stage-3 plan (``docs/laser-tile.md`` and :mod:`pta.laser_tile`) counts the tile and
the 16-fibre feedthrough. This module draws the local assembly around the chip so the
tile, the feedthrough and the fibre routes are concrete geometry that can be checked:

* **ports** — the manifest's 24 optical ports are held to the contract: 12 signal inputs
  at the left chip edge, 4 LO inputs at the right edge and 8 on-die detector planes. The
  feedthrough carries the 16 light inputs and no detector fibres.
* **tile** — a local tile block left of the chip holds the CW seed laser blocks, one LO
  combiner per lane and one monitor tap per light output from ``configs/laser_tile.yaml``.
* **feedthrough** — two local feedthrough blocks sit at the chip edges: 12 signal fibres
  cross the left block and 4 LO fibres cross the right block. The card pitch must match
  the chip fibre pitch, and the drawn fibre spacing must not be tighter than the pitch.
* **fibres** — each signal fibre runs straight from the tile right edge to its left-edge
  chip port at the same y. Each LO fibre runs above the chip, drops down the right side
  and enters its right-edge chip port. The drawing checks endpoints, chip clearance,
  crossings and route length.
* **outline** — the package border is closed and encloses the chip, tile, both feedthrough
  blocks, all components and all fibres.
* **layers** — the drawing uses its own six layers only, never a design layer and never
  the reserved 0/0 layer.

The card and report carry ``status: local``: the geometry is a placeholder assembly, not
a package vendor's drawing, and no tile, feedthrough, fibre attach, hermetic seal,
alignment tolerance or measurement exists. ``pta laser-package`` writes
``pta_laser_package.gds``, ``pta_laser_package.svg`` and ``laser_package_report.json``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import gdstk
import yaml

from . import laser_tile as laser_tile_module
from .config import DEFAULT_LAYERS, AcceleratorConfig

SCHEMA = "pta-laser-package/1"

#: The shipped local layout card. Resolved against the repository, not the working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
CARD_PATH = REPO_ROOT / "configs" / "laser_package.yaml"

#: The layer a shuttle reserves for its own frame, scribe lane and alignment marks.
RESERVED_LAYER = (0, 0)

#: Slack when comparing a drawn figure with the plan, um.
_UM_TOLERANCE = 2e-3

#: Port directions in the layout contract.
_SIGNAL_DIRECTION = 0.0
_LO_DIRECTION = 180.0
_DETECTOR_DIRECTION = 180.0


class LaserPackageError(ValueError):
    """The card, manifest or drawing cannot be read as this module needs."""


@dataclass(frozen=True)
class GeometryRule:
    """Local package geometry: every distance is a placeholder drawing rule, in um."""

    tile_width_um: float
    tile_gap_um: float
    tile_margin_um: float
    feedthrough_depth_um: float
    feedthrough_margin_um: float
    lo_track_clearance_um: float
    lo_track_pitch_um: float
    lo_drop_clearance_um: float
    lo_drop_pitch_um: float
    package_margin_um: float
    outline_um: float
    fibre_width_um: float
    component_width_um: float
    component_height_um: float
    component_gap_um: float
    monitor_tap_um: float


@dataclass(frozen=True)
class PackageCard:
    """The parsed local layout card."""

    name: str
    status: str
    source: str
    geometry: GeometryRule
    layers: dict[str, tuple[int, int]]


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0.0:
        raise LaserPackageError(f"{where} must be a positive number, got {value!r}")
    return float(value)


def _gds(value: Any, where: str) -> tuple[int, int]:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or not all(isinstance(item, int) and not isinstance(item, bool) for item in value)
    ):
        raise LaserPackageError(f"{where} must be [layer, datatype], got {value!r}")
    return (int(value[0]), int(value[1]))


def load_card(path: str | Path | None = None) -> PackageCard:
    """Read and check the local package layout card."""
    card_path = CARD_PATH if path is None else Path(path)
    if not card_path.is_file():
        raise LaserPackageError(f"laser package card not found: {card_path}")
    try:
        payload = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise LaserPackageError(f"card {card_path} is not valid YAML: {exc}") from exc
    if not isinstance(payload, dict):
        raise LaserPackageError(f"card {card_path} is not a mapping")

    try:
        geometry_raw = payload["geometry"]
        layers = {
            str(name): _gds(value, f"layers.{name}")
            for name, value in payload["layers"].items()
        }
        parsed = PackageCard(
            name=str(payload["name"]),
            status=str(payload["status"]),
            source=str(payload.get("source", "")),
            geometry=GeometryRule(
                tile_width_um=_number(geometry_raw["tile_width_um"], "geometry.tile_width_um"),
                tile_gap_um=_number(geometry_raw["tile_gap_um"], "geometry.tile_gap_um"),
                tile_margin_um=_number(geometry_raw["tile_margin_um"], "geometry.tile_margin_um"),
                feedthrough_depth_um=_number(
                    geometry_raw["feedthrough_depth_um"], "geometry.feedthrough_depth_um"
                ),
                feedthrough_margin_um=_number(
                    geometry_raw["feedthrough_margin_um"], "geometry.feedthrough_margin_um"
                ),
                lo_track_clearance_um=_number(
                    geometry_raw["lo_track_clearance_um"], "geometry.lo_track_clearance_um"
                ),
                lo_track_pitch_um=_number(
                    geometry_raw["lo_track_pitch_um"], "geometry.lo_track_pitch_um"
                ),
                lo_drop_clearance_um=_number(
                    geometry_raw["lo_drop_clearance_um"], "geometry.lo_drop_clearance_um"
                ),
                lo_drop_pitch_um=_number(
                    geometry_raw["lo_drop_pitch_um"], "geometry.lo_drop_pitch_um"
                ),
                package_margin_um=_number(
                    geometry_raw["package_margin_um"], "geometry.package_margin_um"
                ),
                outline_um=_number(geometry_raw["outline_um"], "geometry.outline_um"),
                fibre_width_um=_number(geometry_raw["fibre_width_um"], "geometry.fibre_width_um"),
                component_width_um=_number(
                    geometry_raw["component_width_um"], "geometry.component_width_um"
                ),
                component_height_um=_number(
                    geometry_raw["component_height_um"], "geometry.component_height_um"
                ),
                component_gap_um=_number(
                    geometry_raw["component_gap_um"], "geometry.component_gap_um"
                ),
                monitor_tap_um=_number(geometry_raw["monitor_tap_um"], "geometry.monitor_tap_um"),
            ),
            layers=layers,
        )
    except KeyError as exc:
        raise LaserPackageError(f"card {card_path} has no {exc.args[0]!r} entry") from exc

    for name in ("package", "chip", "tile", "feedthrough", "fibre", "component"):
        if name not in parsed.layers:
            raise LaserPackageError(f"card {card_path} declares no {name!r} layer")
    drawn = list(parsed.layers.values())
    if len(set(drawn)) != len(drawn):
        raise LaserPackageError(f"card {card_path} gives two parts one layer: {drawn}")
    design = set(DEFAULT_LAYERS.values())
    for name, gds in parsed.layers.items():
        if gds in design:
            raise LaserPackageError(
                f"card {card_path} puts the {name} on design layer {list(gds)}; the "
                "package drawing may not be drawn on a layer the circuit uses"
            )
        if gds == RESERVED_LAYER:
            raise LaserPackageError(
                f"card {card_path} puts the {name} on {list(RESERVED_LAYER)}, the layer a "
                "shuttle reserves for its own frame and alignment marks"
            )

    g = parsed.geometry
    if g.tile_gap_um <= g.feedthrough_depth_um:
        raise LaserPackageError(
            f"geometry.tile_gap_um ({g.tile_gap_um:g}) must be larger than "
            f"geometry.feedthrough_depth_um ({g.feedthrough_depth_um:g}) so the left "
            "feedthrough sits between the tile and the chip"
        )
    if g.lo_track_pitch_um <= g.fibre_width_um:
        raise LaserPackageError(
            f"geometry.lo_track_pitch_um ({g.lo_track_pitch_um:g}) must be larger than "
            f"geometry.fibre_width_um ({g.fibre_width_um:g}) so LO tracks do not touch"
        )
    if g.lo_drop_pitch_um <= g.fibre_width_um:
        raise LaserPackageError(
            f"geometry.lo_drop_pitch_um ({g.lo_drop_pitch_um:g}) must be larger than "
            f"geometry.fibre_width_um ({g.fibre_width_um:g}) so LO drops do not touch"
        )
    if g.lo_track_pitch_um <= g.component_height_um:
        raise LaserPackageError(
            f"geometry.lo_track_pitch_um ({g.lo_track_pitch_um:g}) must be larger than "
            f"geometry.component_height_um ({g.component_height_um:g}) so the LO "
            "combiners do not overlap"
        )
    if g.outline_um >= g.package_margin_um:
        raise LaserPackageError(
            f"geometry.outline_um ({g.outline_um:g}) must be smaller than "
            f"geometry.package_margin_um ({g.package_margin_um:g})"
        )
    if g.tile_width_um <= (
        2.0 * g.tile_margin_um
        + g.component_width_um
        + 2.0 * g.monitor_tap_um
    ):
        raise LaserPackageError(
            f"geometry.tile_width_um ({g.tile_width_um:g}) is too small for the tile "
            "margin, component and monitor-tap columns"
        )
    return parsed


def _angle_close(actual: float, expected: float, tolerance: float = 1e-6) -> bool:
    difference = (actual - expected + 180.0) % 360.0 - 180.0
    return abs(difference) <= tolerance


def load_manifest(path: str | Path) -> dict[str, Any]:
    """Read a layout manifest for the drawing."""
    source = Path(path)
    if not source.is_file():
        raise LaserPackageError(
            f"layout manifest not found: {source}; run `pta layout` or `pta all` first"
        )
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise LaserPackageError(f"cannot read {source}: not valid JSON") from exc
    if not isinstance(payload, dict):
        raise LaserPackageError(f"layout manifest {source} is not a mapping")
    return payload


def _parse_bounds(manifest: dict[str, Any]) -> tuple[float, float, float, float]:
    raw = manifest.get("bounds_um")
    if not isinstance(raw, dict):
        raise LaserPackageError("layout manifest carries no bounds_um")
    values: list[float] = []
    for key in ("x_min", "y_min", "x_max", "y_max"):
        value = raw.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise LaserPackageError(f"layout manifest bounds_um.{key} is not a number")
        values.append(float(value))
    x0, y0, x1, y1 = values
    if x1 <= x0 or y1 <= y0:
        raise LaserPackageError("layout manifest bounds_um has no positive area")
    return (x0, y0, x1, y1)


def _parse_center(entry: Any, name: str) -> tuple[float, float]:
    if not isinstance(entry, dict):
        raise LaserPackageError(f"layout manifest has no port {name}")
    center = entry.get("center")
    if (
        not isinstance(center, list)
        or len(center) != 2
        or any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in center)
    ):
        raise LaserPackageError(f"layout manifest port {name} has no numeric center")
    return (float(center[0]), float(center[1]))


def _box(cx: float, cy: float, width: float, height: float) -> list[float]:
    return [cx - 0.5 * width, cy - 0.5 * height, cx + 0.5 * width, cy + 0.5 * height]


def _path_length(points: list[list[float]]) -> float:
    return sum(
        math.hypot(end[0] - start[0], end[1] - start[1])
        for start, end in zip(points, points[1:])
    )


def _segments_intersect(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    def orient(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    def on_segment(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> bool:
        return (
            min(p[0], q[0]) - 1e-9 <= r[0] <= max(p[0], q[0]) + 1e-9
            and min(p[1], q[1]) - 1e-9 <= r[1] <= max(p[1], q[1]) + 1e-9
        )

    o1 = orient(a, b, c)
    o2 = orient(a, b, d)
    o3 = orient(c, d, a)
    o4 = orient(c, d, b)
    if o1 * o2 < -1e-9 and o3 * o4 < -1e-9:
        return True
    if abs(o1) <= 1e-9 and on_segment(a, b, c):
        return True
    if abs(o2) <= 1e-9 and on_segment(a, b, d):
        return True
    if abs(o3) <= 1e-9 and on_segment(c, d, a):
        return True
    if abs(o4) <= 1e-9 and on_segment(c, d, b):
        return True
    return False


def _segment_enters_box(
    a: tuple[float, float],
    b: tuple[float, float],
    box: tuple[float, float, float, float],
) -> bool:
    """True if an axis-aligned segment has positive length inside the open box."""
    x0, y0, x1, y1 = box
    if abs(a[1] - b[1]) <= 1e-9:
        y = a[1]
        if not (y0 + 1e-9 < y < y1 - 1e-9):
            return False
        lo, hi = sorted((a[0], b[0]))
        return min(hi, x1) - max(lo, x0) > 1e-6
    if abs(a[0] - b[0]) <= 1e-9:
        x = a[0]
        if not (x0 + 1e-9 < x < x1 - 1e-9):
            return False
        lo, hi = sorted((a[1], b[1]))
        return min(hi, y1) - max(lo, y0) > 1e-6
    # The drawing only makes orthogonal routes; keep a conservative fallback.
    return x0 < 0.5 * (a[0] + b[0]) < x1 and y0 < 0.5 * (a[1] + b[1]) < y1


def _path_crosses_box(points: list[list[float]], box: tuple[float, float, float, float]) -> bool:
    return any(
        _segment_enters_box((start[0], start[1]), (end[0], end[1]), box)
        for start, end in zip(points, points[1:])
    )


def _path_enters_chip(points: list[list[float]], chip_box: tuple[float, float, float, float]) -> bool:
    return _path_crosses_box(points, chip_box)


def _crossings(fibres: list[dict[str, Any]]) -> list[list[str]]:
    found: list[list[str]] = []
    for index, first in enumerate(fibres):
        first_segments = list(zip(first["path"], first["path"][1:]))
        for second in fibres[index + 1 :]:
            second_segments = list(zip(second["path"], second["path"][1:]))
            hit = any(
                _segments_intersect(
                    (a[0], a[1]), (b[0], b[1]), (c[0], c[1]), (d[0], d[1])
                )
                for a, b in first_segments
                for c, d in second_segments
            )
            if hit:
                found.append([first["name"], second["name"]])
    return found


def plan(
    cfg: AcceleratorConfig,
    card: PackageCard,
    manifest: dict[str, Any],
    tile_card: laser_tile_module.LaserTileCard | None = None,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build the package plan from the manifest and both stage-3 cards."""
    if tile_card is None:
        tile_card = laser_tile_module.load_card()
    x_min, y_min, x_max, y_max = _parse_bounds(manifest)
    ports = manifest.get("ports")
    if not isinstance(ports, dict) or not ports:
        raise LaserPackageError(
            "the layout manifest carries no ports; run `pta layout` or `pta all` first"
        )

    n, k = cfg.N, cfg.K
    signal_expected = [f"COMB_SIG_IN_{i}_{line}" for i in range(n) for line in range(k)]
    lo_expected = [f"COMB_LO_IN_{i}" for i in range(n)]
    detector_expected = [
        f"PD_{sign}_{i}" for i in range(n) for sign in ("POS", "NEG")
    ]
    total_ports = len(signal_expected) + len(lo_expected) + len(detector_expected)
    signal_ports: list[dict[str, Any]] = []
    lo_ports: list[dict[str, Any]] = []
    detector_ports: list[dict[str, Any]] = []
    port_problems: list[str] = []

    if len(ports) != total_ports:
        port_problems.append(
            f"manifest has {len(ports)} optical port(s), expected {total_ports}"
        )
    for name in signal_expected:
        entry = ports.get(name)
        x, y = _parse_center(entry, name)
        direction = entry.get("direction")  # type: ignore[union-attr]
        signal_ports.append({"name": name, "x": x, "y": y, "direction": direction})
    for name in lo_expected:
        entry = ports.get(name)
        x, y = _parse_center(entry, name)
        direction = entry.get("direction")  # type: ignore[union-attr]
        lo_ports.append({"name": name, "x": x, "y": y, "direction": direction})
    for name in detector_expected:
        entry = ports.get(name)
        x, y = _parse_center(entry, name)
        direction = entry.get("direction")  # type: ignore[union-attr]
        detector_ports.append({"name": name, "x": x, "y": y, "direction": direction})

    expected_directions = [
        *((port, _SIGNAL_DIRECTION, "left") for port in signal_ports),
        *((port, _LO_DIRECTION, "right") for port in lo_ports),
        *((port, _DETECTOR_DIRECTION, None) for port in detector_ports),
    ]
    for port, expected_direction, expected_edge in expected_directions:
        actual = port["direction"]
        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            port_problems.append(f"manifest port {port['name']} has no numeric direction")
        elif not _angle_close(float(actual), expected_direction):
            port_problems.append(
                f"manifest port {port['name']} has direction {float(actual):g} deg, "
                f"expected {expected_direction:g} deg"
            )
        if expected_edge == "left" and abs(port["x"] - x_min) > _UM_TOLERANCE:
            port_problems.append(
                f"signal port {port['name']} is at x={port['x']:g} um, not the left "
                f"chip edge x={x_min:g} um"
            )
        if expected_edge == "right" and abs(port["x"] - x_max) > _UM_TOLERANCE:
            port_problems.append(
                f"LO port {port['name']} is at x={port['x']:g} um, not the right "
                f"chip edge x={x_max:g} um"
            )

    g = card.geometry
    chip_box = [x_min, y_min, x_max, y_max]
    tile_x1 = x_min - g.tile_gap_um
    tile_x0 = tile_x1 - g.tile_width_um

    # -- LO tracks above the chip and drops to the right of the chip -------------------
    # Higher LO ports get the inner drop column and the lowest track so the vertical
    # drops and final horizontal segments cannot cross one another.
    lo_by_height = sorted(lo_ports, key=lambda port: -port["y"])
    for rank, port in enumerate(lo_by_height):
        port["track_y"] = y_max + g.lo_track_clearance_um + rank * g.lo_track_pitch_um
        port["drop_x"] = (
            x_max
            + g.feedthrough_depth_um
            + g.lo_drop_clearance_um
            + rank * g.lo_drop_pitch_um
        )
    signal_ys = [port["y"] for port in signal_ports]
    lo_ys = [port["y"] for port in lo_ports]
    lo_track_ys = [port["track_y"] for port in lo_ports]
    tile_y0 = min(signal_ys) - g.tile_margin_um
    tile_y1 = max(lo_track_ys) + g.tile_margin_um
    tile_box = [tile_x0, tile_y0, tile_x1, tile_y1]
    # -- components inside the tile ----------------------------------------------------
    components: list[dict[str, Any]] = []
    laser_count = k * tile_card.tile.lasers_per_line
    for index in range(laser_count):
        cx = tile_x0 + g.tile_margin_um + 0.5 * g.component_width_um
        cy = (
            tile_y0
            + g.tile_margin_um
            + 0.5 * g.component_height_um
            + index * (g.component_height_um + g.component_gap_um)
        )
        components.append(
            {
                "kind": "laser",
                "name": f"LASER_{index}",
                "center": [cx, cy],
                "size": [g.component_width_um, g.component_height_um],
                "box": _box(cx, cy, g.component_width_um, g.component_height_um),
            }
        )
    for index, port in enumerate(lo_ports):
        cx = tile_x1 - g.tile_margin_um - 0.5 * g.component_width_um
        cy = port["track_y"]
        components.append(
            {
                "kind": "lo_combiner",
                "name": f"LO_COMBINER_{index}",
                "center": [cx, cy],
                "size": [g.component_width_um, g.component_height_um],
                "box": _box(cx, cy, g.component_width_um, g.component_height_um),
            }
        )
    outputs = [
        {"name": port["name"], "kind": "signal", "y": port["y"]} for port in signal_ports
    ] + [
        {"name": port["name"], "kind": "lo", "y": port["track_y"]} for port in lo_ports
    ]
    tap_cx = tile_x1 - 0.5 * g.monitor_tap_um - 0.25 * g.tile_margin_um
    monitor_taps = 0
    for output in outputs:
        for tap_index in range(tile_card.tile.monitor_taps_per_output):
            offset = (
                tap_index - 0.5 * (tile_card.tile.monitor_taps_per_output - 1)
            ) * 1.5 * g.monitor_tap_um
            cy = output["y"] + offset
            components.append(
                {
                    "kind": "monitor_tap",
                    "name": f"TAP_{output['name']}_{tap_index}",
                    "center": [tap_cx, cy],
                    "size": [g.monitor_tap_um, g.monitor_tap_um],
                    "box": _box(tap_cx, cy, g.monitor_tap_um, g.monitor_tap_um),
                }
            )
            monitor_taps += 1

    # -- fibres: straight signal runs, routed LO runs ----------------------------------
    fibres: list[dict[str, Any]] = []
    for port in signal_ports:
        path = [[round(tile_x1, 9), round(port["y"], 9)], [round(port["x"], 9), round(port["y"], 9)]]
        fibres.append(
            {
                "name": port["name"],
                "kind": "signal",
                "edge": "left",
                "tile_output": path[0],
                "chip_port": [port["x"], port["y"]],
                "path": path,
                "bends": 0,
                "length_um": _path_length(path),
            }
        )
    for port in lo_ports:
        path = [
            [round(tile_x1, 9), round(port["track_y"], 9)],
            [round(port["drop_x"], 9), round(port["track_y"], 9)],
            [round(port["drop_x"], 9), round(port["y"], 9)],
            [round(port["x"], 9), round(port["y"], 9)],
        ]
        fibres.append(
            {
                "name": port["name"],
                "kind": "lo",
                "edge": "right",
                "tile_output": path[0],
                "chip_port": [port["x"], port["y"]],
                "path": path,
                "bends": 2,
                "length_um": _path_length(path),
            }
        )

    # -- feedthrough blocks at the chip edges ------------------------------------------
    left_block = {
        "edge": "left",
        "box": [
            x_min - g.feedthrough_depth_um,
            min(signal_ys) - g.feedthrough_margin_um,
            x_min,
            max(signal_ys) + g.feedthrough_margin_um,
        ],
        "fibres": len(signal_ports),
    }
    right_block = {
        "edge": "right",
        "box": [
            x_max,
            min(lo_ys) - g.feedthrough_margin_um,
            x_max + g.feedthrough_depth_um,
            max(lo_ys) + g.feedthrough_margin_um,
        ],
        "fibres": len(lo_ports),
    }
    blocks = [left_block, right_block]

    # -- package border around everything ---------------------------------------------
    xs: list[float] = [x_min, x_max, tile_x0, tile_x1]
    ys: list[float] = [y_min, y_max, tile_y0, tile_y1]
    for box in [left_block["box"], right_block["box"]] + [item["box"] for item in components]:
        xs += [box[0], box[2]]
        ys += [box[1], box[3]]
    for fibre in fibres:
        for point in fibre["path"]:
            xs.append(point[0])
            ys.append(point[1])
    package_box = [
        min(xs) - g.package_margin_um,
        min(ys) - g.package_margin_um,
        max(xs) + g.package_margin_um,
        max(ys) + g.package_margin_um,
    ]

    crossings = _crossings(fibres)
    chip_interior = [fibre["name"] for fibre in fibres if _path_enters_chip(fibre["path"], chip_box)]
    tile_components_inside = all(
        item["box"][0] >= tile_box[0] - _UM_TOLERANCE
        and item["box"][1] >= tile_box[1] - _UM_TOLERANCE
        and item["box"][2] <= tile_box[2] + _UM_TOLERANCE
        and item["box"][3] <= tile_box[3] + _UM_TOLERANCE
        for item in components
    )
    feedthrough_problems: list[str] = []
    if tile_card.feedthrough.carry_detector_fibres:
        feedthrough_problems.append(
            "carry_detector_fibres is true, but the 8 detector ports are on-die in this "
            "layout and the cpo budget has no return optical path"
        )
    if abs(tile_card.feedthrough.pitch_um - float(cfg.fiber_pitch)) > 1e-9:
        feedthrough_problems.append(
            f"feedthrough pitch {tile_card.feedthrough.pitch_um:g} um differs from the chip's "
            f"fibre pitch {float(cfg.fiber_pitch):g} um"
        )
    edge_pitches: dict[str, float | None] = {}
    for edge, points in (("left", signal_ys), ("right", lo_ys)):
        ordered = sorted(points)
        differences = [b - a for a, b in zip(ordered, ordered[1:])]
        edge_pitches[edge] = min(differences) if differences else None
        if differences and min(differences) < tile_card.feedthrough.pitch_um - _UM_TOLERANCE:
            feedthrough_problems.append(
                f"{edge} fibre spacing {min(differences):g} um is tighter than the "
                f"{tile_card.feedthrough.pitch_um:g} um feedthrough pitch"
            )

    return {
        "schema": SCHEMA,
        "name": card.name,
        "status": card.status,
        "source": card.source,
        "chip": {"box": chip_box},
        "tile": {
            "box": tile_box,
            "right_edge_x": tile_x1,
            "lasers": laser_count,
            "lo_combiners": len(lo_ports),
            "monitor_taps": monitor_taps,
            "monitor_taps_per_output": tile_card.tile.monitor_taps_per_output,
            "components_inside": tile_components_inside,
        },
        "components": components,
        "feedthrough": {
            "blocks": blocks,
            "fibres": len(fibres),
            "signal_fibres": len(signal_ports),
            "lo_fibres": len(lo_ports),
            "detector_fibres": len(detector_ports) if tile_card.feedthrough.carry_detector_fibres else 0,
            "detector_planes_on_die": 0 if tile_card.feedthrough.carry_detector_fibres else len(detector_ports),
            "fibre_type": tile_card.feedthrough.fibre_type,
            "ferrule": tile_card.feedthrough.ferrule,
            "pitch_um": float(tile_card.feedthrough.pitch_um),
            "chip_fibre_pitch_um": float(cfg.fiber_pitch),
            "edge_min_pitch_um": edge_pitches,
            "carry_detector_fibres": bool(tile_card.feedthrough.carry_detector_fibres),
            "problems": feedthrough_problems,
        },
        "ports": {
            "optical_ports": total_ports,
            "light_inputs": len(signal_ports) + len(lo_ports),
            "signal_inputs": len(signal_ports),
            "lo_inputs": len(lo_ports),
            "detector_planes": len(detector_ports),
            "problems": port_problems,
        },
        "fibres": fibres,
        "routing": {
            "total_length_um": sum(fibre["length_um"] for fibre in fibres),
            "max_length_um": max(fibre["length_um"] for fibre in fibres),
            "crossings": crossings,
            "chip_interior_entries": chip_interior,
            "note": (
                "drawn route lengths are local geometry; the optical loss stays the cpo "
                "0.60 dB package-path assumption and is not scaled by route length"
            ),
        },
        "package": {"box": package_box, "outline_um": g.outline_um},
        "provenance": {
            "manifest": None if manifest_path is None else str(manifest_path),
            "config": cfg.to_dict(),
        },
    }


def _rectangle(box: list[float], layer: tuple[int, int]) -> gdstk.Polygon:
    return gdstk.rectangle(
        (box[0], box[1]), (box[2], box[3]), layer=layer[0], datatype=layer[1]
    )


def _outline_bars(package_box: list[float], width: float) -> list[list[float]]:
    x0, y0, x1, y1 = package_box
    return [
        [x0, y0, x1, y0 + width],
        [x0, y1 - width, x1, y1],
        [x0, y0 + width, x0 + width, y1 - width],
        [x1 - width, y0 + width, x1, y1 - width],
    ]


def build(card: PackageCard, planned: dict[str, Any], gds_path: str | Path) -> Path:
    """Write ``pta_laser_package.gds``: chip, tile, components, feedthrough, fibres and border."""
    cell = gdstk.Cell("LASER_PACKAGE")
    cell.add(_rectangle(planned["chip"]["box"], card.layers["chip"]))
    cell.add(_rectangle(planned["tile"]["box"], card.layers["tile"]))
    for block in planned["feedthrough"]["blocks"]:
        cell.add(_rectangle(block["box"], card.layers["feedthrough"]))
    for component in planned["components"]:
        cell.add(_rectangle(component["box"], card.layers["component"]))

    fibre_layer = card.layers["fibre"]
    for fibre in planned["fibres"]:
        path = gdstk.FlexPath(
            [(point[0], point[1]) for point in fibre["path"]],
            card.geometry.fibre_width_um,
            layer=fibre_layer[0],
            datatype=fibre_layer[1],
            joins="miter",
            ends="flush",
        )
        for polygon in path.to_polygons():
            cell.add(polygon)

    for bar in _outline_bars(planned["package"]["box"], card.geometry.outline_um):
        cell.add(_rectangle(bar, card.layers["package"]))

    library = gdstk.Library()
    library.add(cell)
    target = Path(gds_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    library.write_gds(str(target))
    return target


def preview(card: PackageCard, planned: dict[str, Any], svg_path: str | Path) -> Path:
    """Write ``pta_laser_package.svg``: a simple labelled preview of the same drawing."""
    x0, y0, x1, y1 = planned["package"]["box"]
    pad = 100.0
    scale = 0.12
    width_px = (x1 - x0 + 2.0 * pad) * scale
    height_px = (y1 - y0 + 2.0 * pad) * scale

    def sx(x: float) -> float:
        return (x - x0 + pad) * scale

    def sy(y: float) -> float:
        return (y1 + pad - y) * scale

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_px:.0f}" '
            f'height="{height_px:.0f}" viewBox="0 0 {width_px:.1f} {height_px:.1f}">'
        ),
        f'  <rect width="{width_px:.1f}" height="{height_px:.1f}" fill="#ffffff"/>',
    ]

    def rect(box: list[float], fill: str, stroke: str, stroke_width: float = 1.0) -> None:
        lines.append(
            f'  <rect x="{sx(box[0]):.2f}" y="{sy(box[3]):.2f}" '
            f'width="{(box[2] - box[0]) * scale:.2f}" '
            f'height="{(box[3] - box[1]) * scale:.2f}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{stroke_width:.2f}"/>'
        )

    rect(planned["package"]["box"], "none", "#111827", 2.0)
    rect(planned["chip"]["box"], "#dbeafe", "#1d4ed8", 1.2)
    rect(planned["tile"]["box"], "#fef3c7", "#b45309", 1.2)
    for block in planned["feedthrough"]["blocks"]:
        rect(block["box"], "#e5e7eb", "#4b5563", 1.0)
    for component in planned["components"]:
        fill = {
            "laser": "#fca5a5",
            "lo_combiner": "#c4b5fd",
            "monitor_tap": "#86efac",
        }[component["kind"]]
        rect(component["box"], fill, "#374151", 0.6)

    fibre_width = max(1.5, card.geometry.fibre_width_um * scale)
    for fibre in planned["fibres"]:
        colour = "#2563eb" if fibre["kind"] == "signal" else "#dc2626"
        points = " ".join(
            f"{sx(point[0]):.2f},{sy(point[1]):.2f}" for point in fibre["path"]
        )
        lines.append(
            f'  <polyline points="{points}" fill="none" stroke="{colour}" '
            f'stroke-width="{fibre_width:.2f}"/>'
        )

    chip_box = planned["chip"]["box"]
    tile_box = planned["tile"]["box"]
    lines.append(
        f'  <text x="{sx(0.5 * (chip_box[0] + chip_box[2])):.2f}" '
        f'y="{sy(0.5 * (chip_box[1] + chip_box[3])):.2f}" font-family="sans-serif" '
        'font-size="12" font-weight="bold" text-anchor="middle" fill="#1e3a8a">CHIP</text>'
    )
    lines.append(
        f'  <text x="{sx(0.5 * (tile_box[0] + tile_box[2])):.2f}" '
        f'y="{sy(0.5 * (tile_box[1] + tile_box[3])):.2f}" font-family="sans-serif" '
        'font-size="12" font-weight="bold" text-anchor="middle" fill="#92400e">LASER_TILE</text>'
    )
    for block in planned["feedthrough"]["blocks"]:
        box = block["box"]
        label = "LEFT FEEDTHROUGH" if block["edge"] == "left" else "RIGHT FEEDTHROUGH"
        lines.append(
            f'  <text x="{sx(0.5 * (box[0] + box[2])):.2f}" '
            f'y="{sy(box[3]) - 4:.2f}" font-family="sans-serif" font-size="9" '
            f'font-weight="bold" text-anchor="middle" fill="#374151">{label}</text>'
        )
    for fibre in planned["fibres"]:
        end = fibre["chip_port"]
        anchor = "start" if fibre["kind"] == "signal" else "end"
        dx = -7.0 if fibre["kind"] == "signal" else 7.0
        lines.append(
            f'  <text x="{sx(end[0]) + dx:.2f}" y="{sy(end[1]) - 3:.2f}" '
            f'font-family="sans-serif" font-size="7" text-anchor="{anchor}" '
            f'fill="#111827">{escape(fibre["name"])}</text>'
        )
    lines += ["</svg>", ""]
    target = Path(svg_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return target


def _top_cell(gds_path: str | Path) -> gdstk.Cell:
    library = gdstk.read_gds(str(gds_path))
    top_level = library.top_level()
    if not top_level:
        raise LaserPackageError(f"{gds_path} contains no top-level cell")
    return top_level[0]


def _bbox(polygon: gdstk.Polygon) -> list[float]:
    box = polygon.bounding_box()
    return [float(box[0][0]), float(box[0][1]), float(box[1][0]), float(box[1][1])]


def _matches_box(polygon: gdstk.Polygon, box: list[float], tol: float = _UM_TOLERANCE) -> bool:
    got = _bbox(polygon)
    return all(abs(got[index] - box[index]) <= tol for index in range(4))


def _check(check: str, passes: bool, detail: str) -> dict[str, Any]:
    return {"check": check, "passes": bool(passes), "detail": detail}


def _fibre_bbox(fibre: dict[str, Any], width: float) -> list[float]:
    xs = [point[0] for point in fibre["path"]]
    ys = [point[1] for point in fibre["path"]]
    half = 0.5 * width
    return [
        min(xs),
        min(ys) - half,
        max(xs) + (half if fibre["bends"] else 0.0),
        max(ys) + half,
    ]


def _polygon_covers_fibre(
    polygon: gdstk.Polygon, fibre: dict[str, Any], width: float
) -> bool:
    got = _bbox(polygon)
    expected = _fibre_bbox(fibre, width)
    half = 0.5 * width + _UM_TOLERANCE
    start = fibre["path"][0]
    end = fibre["path"][-1]
    return (
        got[0] <= min(start[0], end[0]) + _UM_TOLERANCE
        and got[2] >= max(start[0], end[0]) - _UM_TOLERANCE
        and got[1] <= min(start[1], end[1]) + _UM_TOLERANCE
        and got[3] >= max(start[1], end[1]) - _UM_TOLERANCE
        and got[0] >= expected[0] - half
        and got[1] >= expected[1] - half
        and got[2] <= expected[2] + half
        and got[3] <= expected[3] + half
    )


def report(
    card: PackageCard,
    planned: dict[str, Any],
    gds_path: str | Path,
    preview_svg: str | Path | None = None,
) -> dict[str, Any]:
    """Read the GDS back and check the ports, tile, feedthrough, fibres, outline and layers."""
    top = _top_cell(gds_path)
    shapes = list(top.get_polygons(depth=None))
    drawn_by_layer: dict[tuple[int, int], list[gdstk.Polygon]] = {}
    for polygon in shapes:
        key = (int(polygon.layer), int(polygon.datatype))
        drawn_by_layer.setdefault(key, []).append(polygon)
    g = card.geometry

    # -- ports -------------------------------------------------------------------------
    ports_plan = planned["ports"]
    port_problems = list(ports_plan["problems"])
    port_detail = (
        f"{ports_plan['optical_ports']} optical port(s): {ports_plan['light_inputs']} light "
        f"inputs ({ports_plan['signal_inputs']} signal left, {ports_plan['lo_inputs']} LO "
        f"right) + {ports_plan['detector_planes']} on-die detector planes; "
        + (
            "manifest port names, centers and directions agree"
            if not port_problems
            else "; ".join(port_problems[:3])
        )
    )
    port_check = _check("ports", not port_problems, port_detail)

    # -- tile and its components -------------------------------------------------------
    tile_problems: list[str] = []
    tile_shapes = drawn_by_layer.get(card.layers["tile"], [])
    tile_ok = any(_matches_box(polygon, planned["tile"]["box"]) for polygon in tile_shapes)
    if not tile_ok:
        tile_problems.append("tile layer does not draw the planned tile rectangle")
    components = planned["components"]
    component_shapes = drawn_by_layer.get(card.layers["component"], [])
    if len(component_shapes) != len(components):
        tile_problems.append(
            f"component layer draws {len(component_shapes)} rectangle(s), expected "
            f"{len(components)} ({planned['tile']['lasers']} laser, "
            f"{planned['tile']['lo_combiners']} LO combiner, "
            f"{planned['tile']['monitor_taps']} monitor tap)"
        )
    missing_components = [
        component["name"]
        for component in components
        if not any(_matches_box(polygon, component["box"]) for polygon in component_shapes)
    ]
    if missing_components:
        tile_problems.append(
            f"{len(missing_components)} planned component rectangle(s) are missing, "
            f"starting with {missing_components[0]}"
        )
    if not planned["tile"]["components_inside"]:
        tile_problems.append("one or more tile components lie outside the tile box")
    if planned["tile"]["box"][2] >= planned["chip"]["box"][0] - _UM_TOLERANCE:
        tile_problems.append("tile does not sit left of the chip")
    tile_detail = (
        f"tile {planned['tile']['box'][2] - planned['tile']['box'][0]:g} x "
        f"{planned['tile']['box'][3] - planned['tile']['box'][1]:g} um left of the chip; "
        f"{planned['tile']['lasers']} laser block(s), "
        f"{planned['tile']['lo_combiners']} LO combiner(s), "
        f"{planned['tile']['monitor_taps']} monitor tap(s); "
        + ("all drawn inside the tile" if not tile_problems else "; ".join(tile_problems[:3]))
    )
    tile_check = _check("tile", not tile_problems, tile_detail)

    # -- feedthrough -------------------------------------------------------------------
    feedthrough = planned["feedthrough"]
    feedthrough_problems = list(feedthrough["problems"])
    block_shapes = drawn_by_layer.get(card.layers["feedthrough"], [])
    missing_blocks = [
        block["edge"]
        for block in feedthrough["blocks"]
        if not any(_matches_box(polygon, block["box"]) for polygon in block_shapes)
    ]
    if missing_blocks:
        feedthrough_problems.append(
            f"feedthrough layer does not draw the {', '.join(missing_blocks)} block"
        )
    if len(block_shapes) != len(feedthrough["blocks"]):
        feedthrough_problems.append(
            f"feedthrough layer draws {len(block_shapes)} block(s), expected "
            f"{len(feedthrough['blocks'])}"
        )
    blocks_by_edge = {block["edge"]: block for block in feedthrough["blocks"]}
    not_crossing = [
        fibre["name"]
        for fibre in planned["fibres"]
        if not _path_crosses_box(fibre["path"], blocks_by_edge[fibre["edge"]]["box"])
    ]
    if not_crossing:
        feedthrough_problems.append(
            f"{len(not_crossing)} fibre(s) do not cross their feedthrough block, "
            f"starting with {not_crossing[0]}"
        )
    if len(planned["fibres"]) != feedthrough["fibres"]:
        feedthrough_problems.append("planned fibre count disagrees with the feedthrough count")
    edge_text = ", ".join(
        f"{edge} min spacing "
        + ("n/a" if distance is None else f"{distance:g} um")
        for edge, distance in feedthrough["edge_min_pitch_um"].items()
    )
    feedthrough_detail = (
        f"{feedthrough['fibres']} fibre(s): {feedthrough['signal_fibres']} signal left and "
        f"{feedthrough['lo_fibres']} LO right; {len(feedthrough['blocks'])} feedthrough "
        f"block(s) drawn; all fibres cross their block; feedthrough pitch "
        f"{feedthrough['pitch_um']:g} um matches chip pitch "
        f"{feedthrough['chip_fibre_pitch_um']:g} um ({edge_text}); "
        f"{feedthrough['detector_fibres']} detector fibre(s); "
        + ("ok" if not feedthrough_problems else "; ".join(feedthrough_problems[:3]))
    )
    feedthrough_check = _check(
        "feedthrough", not feedthrough_problems, feedthrough_detail
    )

    # -- fibres ------------------------------------------------------------------------
    fibre_problems: list[str] = []
    fibre_shapes = drawn_by_layer.get(card.layers["fibre"], [])
    if len(fibre_shapes) != len(planned["fibres"]):
        fibre_problems.append(
            f"fibre layer draws {len(fibre_shapes)} polygon(s), expected "
            f"{len(planned['fibres'])}"
        )
    used: set[int] = set()
    unmatched: list[str] = []
    for fibre in planned["fibres"]:
        match = next(
            (
                index
                for index, polygon in enumerate(fibre_shapes)
                if index not in used
                and _polygon_covers_fibre(polygon, fibre, g.fibre_width_um)
            ),
            None,
        )
        if match is None:
            unmatched.append(fibre["name"])
        else:
            used.add(match)
    if unmatched:
        fibre_problems.append(
            f"{len(unmatched)} planned fibre route(s) are not drawn, starting with "
            f"{unmatched[0]}"
        )
    routing = planned["routing"]
    if routing["crossings"]:
        pair = routing["crossings"][0]
        fibre_problems.append(
            f"{len(routing['crossings'])} fibre crossing(s), starting with "
            f"{pair[0]} and {pair[1]}"
        )
    if routing["chip_interior_entries"]:
        fibre_problems.append(
            f"{len(routing['chip_interior_entries'])} fibre route(s) enter the chip interior, "
            f"starting with {routing['chip_interior_entries'][0]}"
        )
    neighbours = []
    package_box = planned["package"]["box"]
    for fibre in planned["fibres"]:
        start = fibre["path"][0]
        end = fibre["path"][-1]
        if abs(start[0] - planned["tile"]["right_edge_x"]) > _UM_TOLERANCE:
            fibre_problems.append(f"fibre {fibre['name']} does not start at the tile right edge")
        if abs(end[0] - fibre["chip_port"][0]) > _UM_TOLERANCE or abs(
            end[1] - fibre["chip_port"][1]
        ) > _UM_TOLERANCE:
            fibre_problems.append(f"fibre {fibre['name']} does not end at its chip port")
        if not all(
            package_box[0] - _UM_TOLERANCE <= point[0] <= package_box[2] + _UM_TOLERANCE
            and package_box[1] - _UM_TOLERANCE <= point[1] <= package_box[3] + _UM_TOLERANCE
            for point in fibre["path"]
        ):
            neighbours.append(fibre["name"])
    if neighbours:
        fibre_problems.append(
            f"{len(neighbours)} fibre route(s) leave the package, starting with {neighbours[0]}"
        )
    fibre_detail = (
        f"{len(planned['fibres'])} fibre(s) drawn: {planned['feedthrough']['signal_fibres']} "
        f"signal straight to the left edge and {planned['feedthrough']['lo_fibres']} LO with "
        f"two bends to the right edge; endpoints match the manifest ports; "
        f"{len(routing['crossings'])} crossing(s); chip interior entries "
        f"{len(routing['chip_interior_entries'])}; total route "
        f"{routing['total_length_um'] / 1000.0:.3f} mm, longest "
        f"{routing['max_length_um'] / 1000.0:.3f} mm; "
        + ("ok" if not fibre_problems else "; ".join(fibre_problems[:3]))
    )
    fibre_check = _check("fibres", not fibre_problems, fibre_detail)

    # -- package outline ---------------------------------------------------------------
    outline_problems: list[str] = []
    package_shapes = drawn_by_layer.get(card.layers["package"], [])
    expected_bars = _outline_bars(package_box, g.outline_um)
    if len(package_shapes) != len(expected_bars):
        outline_problems.append(
            f"package layer draws {len(package_shapes)} border polygon(s), expected "
            f"{len(expected_bars)}"
        )
    missing_bars = [
        index
        for index, bar in enumerate(expected_bars)
        if not any(_matches_box(polygon, bar) for polygon in package_shapes)
    ]
    if missing_bars:
        outline_problems.append(
            f"{len(missing_bars)} package border bar(s) are missing, starting with bar "
            f"{missing_bars[0] + 1}"
        )
    outside = [
        (int(polygon.layer), int(polygon.datatype))
        for polygon in shapes
        if not (
            _bbox(polygon)[0] >= package_box[0] - _UM_TOLERANCE
            and _bbox(polygon)[1] >= package_box[1] - _UM_TOLERANCE
            and _bbox(polygon)[2] <= package_box[2] + _UM_TOLERANCE
            and _bbox(polygon)[3] <= package_box[3] + _UM_TOLERANCE
        )
    ]
    if outside:
        outline_problems.append(
            f"{len(outside)} drawn shape(s) lie outside the package border, starting on layer "
            f"{outside[0][0]}/{outside[0][1]}"
        )
    outline_detail = (
        f"closed package border "
        f"{package_box[2] - package_box[0]:g} x {package_box[3] - package_box[1]:g} um, "
        f"{g.outline_um:g} um bar width; chip, tile, feedthrough, components and fibres "
        + ("inside" if not outline_problems else "; " + "; ".join(outline_problems[:3]))
    )
    outline_check = _check("outline", not outline_problems, outline_detail)

    # -- layers ------------------------------------------------------------------------
    own = set(card.layers.values())
    used_layers = set(drawn_by_layer)
    stray = sorted(used_layers - own)
    missing = sorted(own - used_layers)
    design = set(DEFAULT_LAYERS.values())
    forbidden = sorted(layer for layer in used_layers if layer in design or layer == RESERVED_LAYER)
    if forbidden:
        layer_problems = [
            "drawing uses forbidden layer(s): "
            + ", ".join(f"{layer[0]}/{layer[1]}" for layer in forbidden)
        ]
    elif stray or missing:
        pieces = []
        if stray:
            pieces.append(
                "stray layer(s) " + ", ".join(f"{layer[0]}/{layer[1]}" for layer in stray)
            )
        if missing:
            pieces.append(
                "missing layer(s) " + ", ".join(f"{layer[0]}/{layer[1]}" for layer in missing)
            )
        layer_problems = ["; ".join(pieces)]
    else:
        layer_problems = []
    layer_detail = (
        f"{len(own)} package layer(s), none a design layer and none reserved 0/0"
        if not layer_problems
        else layer_problems[0]
    )
    layer_check = _check("layers", not layer_problems, layer_detail)

    checks = [
        port_check,
        tile_check,
        feedthrough_check,
        fibre_check,
        outline_check,
        layer_check,
    ]
    failures = [check for check in checks if not check["passes"]]
    payload = {
        "schema": SCHEMA,
        "name": card.name,
        "status": card.status,
        "source": card.source,
        "chip": planned["chip"],
        "tile": planned["tile"],
        "components": components,
        "feedthrough": {
            key: value
            for key, value in feedthrough.items()
            if key != "problems"
        },
        "ports": {
            key: value for key, value in ports_plan.items() if key != "problems"
        },
        "fibres": planned["fibres"],
        "routing": planned["routing"],
        "package": planned["package"],
        "geometry": {
            "tile_width_um": g.tile_width_um,
            "tile_gap_um": g.tile_gap_um,
            "tile_margin_um": g.tile_margin_um,
            "feedthrough_depth_um": g.feedthrough_depth_um,
            "feedthrough_margin_um": g.feedthrough_margin_um,
            "lo_track_clearance_um": g.lo_track_clearance_um,
            "lo_track_pitch_um": g.lo_track_pitch_um,
            "lo_drop_clearance_um": g.lo_drop_clearance_um,
            "lo_drop_pitch_um": g.lo_drop_pitch_um,
            "package_margin_um": g.package_margin_um,
            "outline_um": g.outline_um,
            "fibre_width_um": g.fibre_width_um,
            "component_width_um": g.component_width_um,
            "component_height_um": g.component_height_um,
            "component_gap_um": g.component_gap_um,
            "monitor_tap_um": g.monitor_tap_um,
        },
        "layers": {name: list(gds) for name, gds in sorted(card.layers.items())},
        "checks": checks,
        "failures": failures,
        "passes": not failures,
        "provenance": {
            **planned.get("provenance", {}),
            "gds": str(gds_path),
            "preview_svg": None if preview_svg is None else str(preview_svg),
        },
    }
    return payload


@dataclass(frozen=True)
class LaserPackageResult:
    """The report and the files it was written to."""

    report: dict[str, Any]
    report_path: Path
    gds_path: Path
    svg_path: Path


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
    manifest_path: str | Path | None = None,
    tile_card_path: str | Path | None = None,
) -> LaserPackageResult:
    """Write the stage-3 package GDS, SVG preview and checked report."""
    card = load_card(card_path)
    tile_card = laser_tile_module.load_card(tile_card_path)
    source = Path(manifest_path) if manifest_path is not None else cfg.path("layout")
    manifest = load_manifest(source)
    planned = plan(
        cfg,
        card,
        manifest,
        tile_card=tile_card,
        manifest_path=source,
    )
    gds_path = build(card, planned, cfg.path("laser_package_gds"))
    svg_path = preview(card, planned, cfg.path("laser_package_svg"))
    payload = report(card, planned, gds_path, preview_svg=svg_path)
    report_path = _write(payload, cfg.path("laser_package"))
    return LaserPackageResult(
        report=payload,
        report_path=report_path,
        gds_path=gds_path,
        svg_path=svg_path,
    )


def summarize(payload: dict[str, Any]) -> str:
    """One line for the CLI: fibres, package geometry and checks."""
    routing = payload["routing"]
    checks = payload["checks"]
    failed = sum(1 for check in checks if not check["passes"])
    return (
        f"laser package: {payload['feedthrough']['fibres']} fibre(s) "
        f"({payload['feedthrough']['signal_fibres']} signal + "
        f"{payload['feedthrough']['lo_fibres']} LO), "
        f"{payload['tile']['lasers']} laser block(s), "
        f"{len(payload['feedthrough']['blocks'])} feedthrough block(s), "
        f"{len(routing['crossings'])} crossing(s), "
        f"{routing['max_length_um'] / 1000.0:.2f} mm longest route; "
        f"{len(checks) - failed}/{len(checks)} checks pass"
    )
