"""Larger-accelerator bank layout: 16 placed lanes and the on-chip 1x16 LO fan-out.

The larger-accelerator plan (``docs/larger-accelerator.md`` and
:mod:`pta.larger_accelerator`) selects 16 lanes, 8 comb lines and 40 GBd, and says the
on-chip 1x16 LO splitter column faces the hybrid column. This module draws that local
placement and checks it against the plan:

* **bank** — the 16 lanes are placed at the floorplan's lane pitch: 8 TFLN MZM cells and
  one ring mux per lane, one homodyne hybrid per lane, all at the columns from
  :func:`pta.layout.floorplan_um`. A placeholder slab marks the unsolved freeform core
  site on the grown 18 × 124 um region; no 16-lane core scatterer or full-chip routing is
  drawn.
* **splitter** — one 1x16 MMI star splitter from ``pta.blocks.lo_splitter`` sits in the
  gap between the core site and the hybrid column, with its output ports facing the
  hybrids. One LO feedthrough route enters from the top die edge and lands on its
  ``LO_IN`` port.
* **fanout** — 16 monotonic S-bend routes connect splitter output ``i`` to hybrid
  ``LO_IN`` port ``i``. The routes share one horizontal run, so lane order is preserved
  and the paths cannot cross. The report checks endpoints, crossings, clearance, bend
  radius and intrusion into the core site or hybrid bodies from the drawn geometry.
* **plan** — lane, line and port counts, envelope and feedthrough counts are held to
  ``larger_accelerator_report.json``: 128 signal inputs, 1 LO feedthrough and 32 on-die
  detector planes = 161 optical ports; 129 feedthrough fibres and no off-chip LO fibres.
* **layers** — the GDS uses only design layers from the config and never the reserved
  0/0 layer.

The card and report carry ``status: local``. The cells are the project's model blocks,
not a solved 16-lane core, foundry DRC/LVS sign-off, package or measurement.
``pta larger-layout`` writes ``pta_larger_bank.gds``, ``pta_larger_bank.svg`` and
``larger_layout_report.json``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import gdstk
import numpy as np
import photonforge as pf
import yaml

from . import blocks
from . import layout as layout_module
from . import larger_accelerator
from . import pdk
from . import smodels
from .config import AcceleratorConfig
from .larger_layout_gds import inspect_gds

SCHEMA = "pta-larger-layout/1"

#: The shipped local layout card. Resolved against the repository.
REPO_ROOT = Path(__file__).resolve().parents[2]
CARD_PATH = REPO_ROOT / "configs" / "larger_layout.yaml"

#: Top GDS cell name and the layer a shuttle reserves for its frame and alignment marks.
TOP_CELL = "PTA_LARGER_BANK"
RESERVED_LAYER = (0, 0)

#: Design length of the larger bank's placeholder core site, um. The 16-lane bank spans
#: 60 um at the 4 um port pitch and needs 64 um with edge margin, so the placeholder sits
#: on the grown 124 um region used by `configs/pta_31lane.yaml`, not the golden 20 um one.
LARGER_CORE_SITE_LY_UM = 124.0

#: Slack when comparing a drawn figure with the plan, um.
_UM_TOLERANCE = 1e-3

#: Slack when matching a drawn route endpoint to a placed port, um.
_DRAWN_ENDPOINT_TOLERANCE_UM = 0.05

#: Number of straight/curve samples used for crossing and clearance checks.
_ROUTE_SAMPLES = 65
_ARC_SAMPLES = 17

#: Bezier constant for a quarter-circle cubic.
_BEZIER_QUARTER = 0.5522847498307936


class LargerLayoutError(ValueError):
    """The card, plan or drawing cannot be read as this module needs."""


@dataclass(frozen=True)
class GeometryRule:
    """Local placement offsets for the bank and LO fan-out, in um."""

    splitter_gap_um: float
    feed_offset_um: float
    feed_bend_radius_um: float


@dataclass(frozen=True)
class LayoutCard:
    """The parsed local bank-layout card."""

    name: str
    status: str
    source: str
    geometry: GeometryRule


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0.0:
        raise LargerLayoutError(f"{where} must be a positive number, got {value!r}")
    return float(value)


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LargerLayoutError(f"{where} must be a non-empty string, got {value!r}")
    return value.strip()


def load_card(path: str | Path | None = None) -> LayoutCard:
    """Read and check the local bank-layout card."""
    card_path = CARD_PATH if path is None else Path(path)
    if not card_path.is_file():
        raise LargerLayoutError(f"larger layout card not found: {card_path}")
    try:
        payload = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise LargerLayoutError(f"card {card_path} is not valid YAML: {exc}") from exc
    if not isinstance(payload, dict):
        raise LargerLayoutError(f"card {card_path} is not a mapping")

    try:
        raw = payload["geometry"]
        geometry = GeometryRule(
            splitter_gap_um=_number(raw["splitter_gap_um"], "geometry.splitter_gap_um"),
            feed_offset_um=_number(raw["feed_offset_um"], "geometry.feed_offset_um"),
            feed_bend_radius_um=_number(
                raw["feed_bend_radius_um"], "geometry.feed_bend_radius_um"
            ),
        )
        parsed = LayoutCard(
            name=_text(payload["name"], "name"),
            status=_text(payload["status"], "status"),
            source=str(payload.get("source", "")).strip(),
            geometry=geometry,
        )
    except KeyError as exc:
        raise LargerLayoutError(f"card {card_path} has no {exc.args[0]!r} entry") from exc

    if geometry.feed_offset_um >= geometry.splitter_gap_um:
        raise LargerLayoutError(
            f"geometry.feed_offset_um ({geometry.feed_offset_um:g}) must be smaller than "
            f"geometry.splitter_gap_um ({geometry.splitter_gap_um:g}) so the LO "
            "feedthrough drop column stays right of the core output"
        )
    if geometry.feed_offset_um <= geometry.feed_bend_radius_um:
        raise LargerLayoutError(
            f"geometry.feed_offset_um ({geometry.feed_offset_um:g}) must be larger than "
            f"geometry.feed_bend_radius_um ({geometry.feed_bend_radius_um:g}) so a "
            "straight section remains between the bend and the splitter input"
        )
    return parsed


# -- geometry helpers ----------------------------------------------------------------


def _fanout_points(dx: float, dy: float, samples: int = _ROUTE_SAMPLES) -> list[list[float]]:
    """Centreline of the monotonic S-bend from ``(0, 0)`` to ``(dx, dy)``.

    It repeats the spine of ``blocks.s_connector``: a straight lead-in, then a cubic
    Bezier with horizontal tangents at both ends. Every lane uses the same ``dx``, so
    the same parameter ``t`` maps to the same ``x`` and the lane order is preserved.
    """
    lead = blocks.route_lead_in(dx)
    length = dx - lead
    t = np.linspace(0.0, 1.0, samples)
    x = lead + length * (1.5 * t - 1.5 * t**2 + t**3)
    y = dy * (3.0 * t**2 - 2.0 * t**3)
    points = [[0.0, 0.0]]
    points.extend([float(xi), float(yi)] for xi, yi in zip(x, y))
    return points


def _min_bend_radius(dx: float, dy: float, samples: int = 4001) -> float:
    """Minimum radius of curvature of the S-bend centreline away from straight runs."""
    lead = blocks.route_lead_in(dx)
    length = dx - lead
    if abs(dy) < 1e-9 or length <= 0.0:
        return math.inf
    t = np.linspace(0.0, 1.0, samples)
    dxdt = length * (1.5 - 3.0 * t + 3.0 * t**2)
    dydt = dy * (6.0 * t - 6.0 * t**2)
    d2xdt = length * (-3.0 + 6.0 * t)
    d2ydt = dy * (6.0 - 12.0 * t)
    speed = np.hypot(dxdt, dydt)
    curvature = np.abs(dxdt * d2ydt - dydt * d2xdt) / np.maximum(speed**3, 1e-30)
    peak = float(np.max(curvature))
    return math.inf if peak <= 0.0 else 1.0 / peak


def _path_length(points: list[list[float]]) -> float:
    return sum(
        math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:])
    )


def _orient(a: list[float], b: list[float], c: list[float]) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a: list[float], b: list[float], c: list[float], eps: float = 1e-9) -> bool:
    return (
        min(a[0], b[0]) - eps <= c[0] <= max(a[0], b[0]) + eps
        and min(a[1], b[1]) - eps <= c[1] <= max(a[1], b[1]) + eps
    )


def _segments_intersect(
    a: list[float], b: list[float], c: list[float], d: list[float]
) -> bool:
    """True when closed segments ``ab`` and ``cd`` touch or cross."""
    if (
        max(a[0], b[0]) < min(c[0], d[0]) - 1e-9
        or max(c[0], d[0]) < min(a[0], b[0]) - 1e-9
        or max(a[1], b[1]) < min(c[1], d[1]) - 1e-9
        or max(c[1], d[1]) < min(a[1], b[1]) - 1e-9
    ):
        return False
    o1 = _orient(a, b, c)
    o2 = _orient(a, b, d)
    o3 = _orient(c, d, a)
    o4 = _orient(c, d, b)
    eps = 1e-9
    if ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and (
        (o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)
    ):
        return True
    if abs(o1) <= eps and _on_segment(a, b, c):
        return True
    if abs(o2) <= eps and _on_segment(a, b, d):
        return True
    if abs(o3) <= eps and _on_segment(c, d, a):
        return True
    if abs(o4) <= eps and _on_segment(c, d, b):
        return True
    return False


def _polyline_crossings(
    routes: list[dict[str, Any]]
) -> list[list[str]]:
    """Names of route pairs whose centreline polylines touch or cross."""
    crossings: list[list[str]] = []
    for first_index in range(len(routes)):
        first = routes[first_index]
        first_points = first["points_um"]
        for second_index in range(first_index + 1, len(routes)):
            second = routes[second_index]
            second_points = second["points_um"]
            found = False
            for a, b in zip(first_points, first_points[1:]):
                for c, d in zip(second_points, second_points[1:]):
                    if _segments_intersect(a, b, c, d):
                        crossings.append([first["name"], second["name"]])
                        found = True
                        break
                if found:
                    break
    return crossings


def _point_segment_distance(
    point: list[float], a: list[float], b: list[float]
) -> float:
    px, py = point
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    if denom <= 0.0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / denom))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _segment_distance(
    a: list[float], b: list[float], c: list[float], d: list[float]
) -> float:
    if _segments_intersect(a, b, c, d):
        return 0.0
    return min(
        _point_segment_distance(a, c, d),
        _point_segment_distance(b, c, d),
        _point_segment_distance(c, a, b),
        _point_segment_distance(d, a, b),
    )


def _min_route_spacing(routes: list[dict[str, Any]]) -> float:
    """Minimum centreline distance between adjacent fan-out routes."""
    best = math.inf
    for first, second in zip(routes, routes[1:]):
        first_points = first["points_um"]
        second_points = second["points_um"]
        for a, b in zip(first_points, first_points[1:]):
            for c, d in zip(second_points, second_points[1:]):
                if (
                    max(a[0], b[0]) < min(c[0], d[0]) - 200.0
                    or max(c[0], d[0]) < min(a[0], b[0]) - 200.0
                    or max(a[1], b[1]) < min(c[1], d[1]) - 200.0
                    or max(c[1], d[1]) < min(a[1], b[1]) - 200.0
                ):
                    continue
                distance = _segment_distance(a, b, c, d)
                if distance < best:
                    best = distance
    return float(best)


def _segment_enters_box(
    a: list[float], b: list[float], box: list[float], eps: float = 1e-6
) -> bool:
    """True when segment ``ab`` passes through the open interior of ``box``."""
    x0, y0, x1, y1 = box[0] + eps, box[1] + eps, box[2] - eps, box[3] - eps
    if x0 >= x1 or y0 >= y1:
        return False
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, a[0] - x0),
        (dx, x1 - a[0]),
        (-dy, a[1] - y0),
        (dy, y1 - a[1]),
    ):
        if abs(p) < 1e-15:
            if q < 0.0:
                return False
            continue
        t = q / p
        if p < 0.0:
            if t > t1:
                return False
            t0 = max(t0, t)
        else:
            if t < t0:
                return False
            t1 = min(t1, t)
    return t1 - t0 > 1e-12


def _route_intrusions(
    routes: list[dict[str, Any]], boxes: list[tuple[str, list[float]]]
) -> list[str]:
    problems: list[str] = []
    for route in routes:
        points = route["points_um"]
        for label, box in boxes:
            for a, b in zip(points, points[1:]):
                if _segment_enters_box(a, b, box):
                    problems.append(f"{route['name']} enters {label}")
                    break
    return problems


def _route_outside_envelope(
    routes: list[dict[str, Any]], envelope: list[float], tolerance: float = 1e-6
) -> list[str]:
    x0, y0, x1, y1 = envelope
    problems: list[str] = []
    for route in routes:
        for point in route["points_um"]:
            if (
                point[0] < x0 - tolerance
                or point[0] > x1 + tolerance
                or point[1] < y0 - tolerance
                or point[1] > y1 + tolerance
            ):
                problems.append(f"{route['name']} leaves the die envelope")
                break
    return problems


def _feed_route_points(
    x_feed: float,
    y_top: float,
    splitter_x: float,
    bend: float,
) -> list[list[float]]:
    """Centreline of the LO feedthrough: top edge down, quarter bend, into LO_IN."""
    points: list[list[float]] = []
    vertical_end_y = bend
    for y in np.linspace(y_top, vertical_end_y, 33):
        points.append([x_feed, float(y)])
    # Quarter arc from (x_feed, bend) heading down to (x_feed + bend, 0) heading right.
    for angle in np.linspace(math.pi, 1.5 * math.pi, _ARC_SAMPLES)[1:]:
        points.append(
            [x_feed + bend + bend * math.cos(angle), bend + bend * math.sin(angle)]
        )
    for x in np.linspace(x_feed + bend, splitter_x, 9)[1:]:
        points.append([float(x), 0.0])
    return points


# -- placement plan ------------------------------------------------------------------


def _scaled_from_plan(cfg: AcceleratorConfig, planned: dict[str, Any]) -> AcceleratorConfig:
    scale = planned["scale"]
    return cfg.with_overrides(
        N=scale["lanes"],
        wavelengths_um=tuple(scale["wavelengths_um"]),
        baud_ghz=scale["baud_ghz"],
        design_ly=max(float(cfg.design_ly), LARGER_CORE_SITE_LY_UM),
    )


def plan(
    cfg: AcceleratorConfig,
    card: LayoutCard,
    accelerator_card: larger_accelerator.LargerAcceleratorCard | None = None,
    accelerator_plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Lay out the lane bank, splitter and fan-out and check the geometry against the plan."""
    accel_card = accelerator_card if accelerator_card is not None else larger_accelerator.load_card()
    plan_report = (
        accelerator_plan
        if accelerator_plan is not None
        else larger_accelerator.build(cfg, accel_card)
    )
    scaled_cfg = larger_accelerator.scaled_config(cfg, accel_card)
    n, k = scaled_cfg.N, scaled_cfg.K
    baud = float(scaled_cfg.baud_ghz)
    fp = layout_module.floorplan_um(scaled_cfg)
    envelope = layout_module.die_envelope_um(scaled_cfg)
    width_um = float(envelope["width_um"])
    height_um = float(envelope["height_um"])
    y_top = 0.5 * height_um
    lane_y = [
        (index - (n - 1) / 2.0) * float(scaled_cfg.lane_pitch) for index in range(n)
    ]
    line_pitch = float(scaled_cfg.fiber_pitch)

    geometry = card.geometry
    splitter_x = fp["core_out_x"] + geometry.splitter_gap_um
    feed_x = splitter_x - geometry.feed_offset_um
    site_ly = max(float(scaled_cfg.design_ly), LARGER_CORE_SITE_LY_UM)
    core_site = [
        fp["core_center_x"] - 0.5 * scaled_cfg.design_lx,
        -0.5 * site_ly,
        fp["core_center_x"] + 0.5 * scaled_cfg.design_lx,
        0.5 * site_ly,
    ]
    splitter_slab_half = (
        (n - 1) * blocks.LO_SPLITTER_PITCH_UM + blocks.LO_SPLITTER_SLAB_MARGIN_UM
    ) / 2.0
    splitter_box = [
        splitter_x,
        -splitter_slab_half,
        splitter_x + blocks.LO_SPLITTER_LENGTH_UM,
        splitter_slab_half,
    ]
    hybrid_lo_x = fp["hybrid_x"] - blocks.HYBRID_HALF_LENGTH
    hybrid_lo_y = [
        lane_y[i] - 0.5 * blocks.HYBRID_PORT_PITCH for i in range(n)
    ]
    splitter_out_x = splitter_x + blocks.LO_SPLITTER_LENGTH_UM
    splitter_out_y = [
        (index - (n - 1) / 2.0) * blocks.LO_SPLITTER_PITCH_UM for index in range(n)
    ]

    routes: list[dict[str, Any]] = []
    dx = hybrid_lo_x - splitter_out_x
    for index in range(n):
        start = [splitter_out_x, splitter_out_y[index]]
        target = [hybrid_lo_x, hybrid_lo_y[index]]
        dy = target[1] - start[1]
        local_points = _fanout_points(dx, dy)
        points = [[start[0] + px, start[1] + py] for px, py in local_points]
        routes.append(
            {
                "name": f"ROUTE_LO_FANOUT_L{index}",
                "lane": index,
                "start_um": start,
                "end_um": target,
                "dx_um": dx,
                "dy_um": dy,
                "length_um": _path_length(points),
                "min_bend_radius_um": _min_bend_radius(dx, dy),
                "points_um": points,
            }
        )

    feed_points = _feed_route_points(feed_x, y_top, splitter_x, geometry.feed_bend_radius_um)
    feed_route = {
        "name": "ROUTE_LO_FEED",
        "start_um": [feed_x, y_top],
        "end_um": [splitter_x, 0.0],
        "dx_um": splitter_x - feed_x,
        "dy_um": -y_top,
        "bend_radius_um": geometry.feed_bend_radius_um,
        "length_um": _path_length(feed_points),
        "points_um": feed_points,
    }

    plan_summary = {
        "schema": plan_report["schema"],
        "passes": bool(plan_report["passes"]),
        "lanes": int(plan_report["scale"]["lanes"]),
        "lines": int(plan_report["scale"]["lines"]),
        "baud_ghz": float(plan_report["scale"]["baud_ghz"]),
        "die_width_mm": float(plan_report["scale"]["die_width_mm"]),
        "die_height_mm": float(plan_report["scale"]["die_height_mm"]),
        "die_area_mm2": float(plan_report["scale"]["die_area_mm2"]),
        "topology": plan_report["lo_distribution"]["topology"],
        "placement": plan_report["lo_distribution"]["placement"],
        "splitter_outputs": int(plan_report["lo_distribution"]["outputs"]),
        "lo_input_fibres": int(plan_report["lo_distribution"]["input_fibres"]),
        "signal_inputs": int(plan_report["lo_distribution"]["signal_inputs"]),
        "detector_planes": int(plan_report["lo_distribution"]["detector_planes"]),
        "feedthrough_fibres": int(plan_report["lo_distribution"]["feedthrough_fibres"]),
        "optical_ports": int(plan_report["lo_distribution"]["optical_ports"]),
        "off_chip_lo_fibres_replaced": int(
            plan_report["lo_distribution"]["off_chip_lo_fibres_replaced"]
        ),
        "source_card": str(larger_accelerator.CARD_PATH),
    }

    return {
        "schema": SCHEMA,
        "name": card.name,
        "status": card.status,
        "source": card.source,
        "scale": {
            "lanes": n,
            "lines": k,
            "baud_ghz": baud,
            "wavelengths_um": [float(w) for w in scaled_cfg.wavelengths_um],
        },
        "floorplan": fp,
        "envelope": {
            "x_min": 0.0,
            "y_min": -y_top,
            "x_max": width_um,
            "y_max": y_top,
            "width_um": width_um,
            "height_um": height_um,
            "area_mm2": (width_um / 1000.0) * (height_um / 1000.0),
        },
        "lane_y_um": lane_y,
        "line_pitch_um": line_pitch,
        "core_site": {
            "box_um": core_site,
            "note": (
                "placeholder slab only: the freeform core scatterer is not solved or "
                "placed for the 16-lane bank"
            ),
        },
        "splitter": {
            "name": f"LO_SPLITTER_1x{n}",
            "count": n,
            "x_um": splitter_x,
            "y_um": 0.0,
            "input_um": [splitter_x, 0.0],
            "outputs_um": [
                [splitter_out_x, splitter_out_y[i]] for i in range(n)
            ],
            "box_um": splitter_box,
            "gap_from_core_out_um": geometry.splitter_gap_um,
            "hybrid_face_x_um": hybrid_lo_x,
            "feed_route": feed_route,
            "feed_x_um": feed_x,
            "feed_bend_radius_um": geometry.feed_bend_radius_um,
            "input_fibres": 1,
            "placement": plan_summary["placement"],
        },
        "fanout": {
            "routes": routes,
            "dx_um": dx,
            "route_count": n,
            "output_order_matches_lane_order": all(
                routes[i]["start_um"][1] < routes[j]["start_um"][1]
                and routes[i]["end_um"][1] < routes[j]["end_um"][1]
                for i in range(n)
                for j in range(i + 1, n)
            ),
            "crossings": _polyline_crossings(routes),
            "min_centerline_spacing_um": _min_route_spacing(routes),
            "min_bend_radius_um": min(
                float(route["min_bend_radius_um"]) for route in routes
            )
            if routes
            else math.inf,
            "total_length_um": sum(float(route["length_um"]) for route in routes),
            "max_length_um": max((float(route["length_um"]) for route in routes), default=0.0),
            "intrusions": _route_intrusions(
                routes,
                [
                    ("the core site", core_site),
                    *(
                        (
                            f"HYBRID_L{i}",
                            [
                                fp["hybrid_x"] - blocks.HYBRID_HALF_LENGTH,
                                lane_y[i] - 0.5 * blocks.HYBRID_PORT_PITCH,
                                fp["hybrid_x"] + blocks.HYBRID_HALF_LENGTH,
                                lane_y[i] + 0.5 * blocks.HYBRID_PORT_PITCH,
                            ],
                        )
                        for i in range(n)
                    ),
                ],
            ),
            "outside_envelope": _route_outside_envelope(
                routes,
                [0.0, -y_top, width_um, y_top],
            ),
        },
        "expected_ports": {
            "signal": n * k,
            "lo": 1,
            "detector": 2 * n,
            "total": n * k + 1 + 2 * n,
            "feedthrough_fibres": n * k + 1,
        },
        "plan": plan_summary,
        "provenance": {
            "config": cfg.to_dict(),
            "layout_card": str(CARD_PATH),
            "accelerator_card": str(larger_accelerator.CARD_PATH),
        },
    }


# -- actual block placement and drawing ----------------------------------------------


def _assemble(
    scaled_cfg: AcceleratorConfig,
    card: LayoutCard,
    planned: dict[str, Any],
) -> pf.Component:
    """Place the model blocks and routes into one translucent GDS component."""
    pdk.install(scaled_cfg)
    tech = pdk.require_installed(scaled_cfg)
    freqs = scaled_cfg.freqs_hz
    n, k = scaled_cfg.N, scaled_cfg.K
    fp = planned["floorplan"]
    lane_y = planned["lane_y_um"]
    splitter_plan = planned["splitter"]
    splitter_x = float(splitter_plan["x_um"])

    top = pf.Component(TOP_CELL, technology=tech)

    core = pf.Component("CORE_SITE_PLACEHOLDER", technology=tech)
    site = planned["core_site"]["box_um"]
    core.add(
        scaled_cfg.layer("tfln_slab"),
        pf.Rectangle(
            center=(0.0, 0.0),
            size=(site[2] - site[0], site[3] - site[1]),
        ),
    )
    top.add_reference(core).translate((fp["core_center_x"], 0.0))

    transfer = smodels.mzm_transfer(
        scaled_cfg, np.full(k, scaled_cfg.v_pi), freqs
    )
    mzm_components: dict[tuple[int, int], pf.Component] = {}
    mux_components: dict[int, pf.Component] = {}
    hybrid_components: dict[int, pf.Component] = {}
    for lane in range(n):
        lane_y_value = float(lane_y[lane])
        mux = blocks.wdm_mux(scaled_cfg, f"WDM_MUX_L{lane}", freqs)
        mux_components[lane] = mux
        mux_ref = top.add_reference(mux).translate((fp["mux_x"], lane_y_value))
        hybrid = blocks.homodyne_hybrid(
            scaled_cfg, f"HOMODYNE_HYBRID_L{lane}", freqs
        )
        hybrid_components[lane] = hybrid
        hybrid_ref = top.add_reference(hybrid).translate((fp["hybrid_x"], lane_y_value))
        top.add_port(hybrid_ref["PD_POS"], port_name=f"PD_POS_{lane}")
        top.add_port(hybrid_ref["PD_NEG"], port_name=f"PD_NEG_{lane}")

        for line in range(k):
            mzm_y = lane_y_value - (line - (k - 1) / 2.0) * planned["line_pitch_um"]
            mzm = blocks.tfln_mzm(
                scaled_cfg, f"MZM_L{lane}_C{line}", transfer, freqs
            )
            mzm_components[(lane, line)] = mzm
            mzm_ref = top.add_reference(mzm).translate((fp["mzm_x"], mzm_y))
            top.add_port(
                mzm_ref["OPT_IN"], port_name=f"COMB_SIG_IN_{lane}_{line}"
            )
            mux_port = mux.ports[f"CH_IN_{line}"]
            mux_in = [
                float(fp["mux_x"]) + float(mux_port.center[0]),
                lane_y_value + float(mux_port.center[1]),
            ]
            mzm_out = [float(fp["mzm_x"]) + float(scaled_cfg.mod_length_um), mzm_y]
            route_dx = mux_in[0] - mzm_out[0]
            route_dy = mux_in[1] - mzm_out[1]
            route = blocks.s_connector(
                scaled_cfg,
                f"ROUTE_MZM_L{lane}_C{line}",
                route_dx,
                route_dy,
                freqs,
            )
            top.add_reference(route).translate(mzm_out)

    splitter = blocks.lo_splitter(
        scaled_cfg, str(splitter_plan["name"]), n, freqs
    )
    splitter_ref = top.add_reference(splitter).translate((splitter_x, 0.0))

    for lane in range(n):
        route_plan = planned["fanout"]["routes"][lane]
        route = blocks.s_connector(
            scaled_cfg, str(route_plan["name"]), float(route_plan["dx_um"]),
            float(route_plan["dy_um"]), freqs,
        )
        top.add_reference(route).translate(tuple(route_plan["start_um"]))

    feed_plan = splitter_plan["feed_route"]
    feed_component = _lo_feed_route(
        scaled_cfg,
        str(feed_plan["name"]),
        float(planned["splitter"]["feed_x_um"]),
        float(feed_plan["start_um"][1]),
        splitter_x,
        float(planned["splitter"]["feed_bend_radius_um"]),
        freqs,
    )
    feed_ref = top.add_reference(feed_component).translate(
        (float(planned["splitter"]["feed_x_um"]), float(feed_plan["start_um"][1]))
    )
    top.add_port(feed_ref["EDGE"], port_name="LO_FEED_IN")
    return top


def _lo_feed_route(
    cfg: AcceleratorConfig,
    name: str,
    x_feed: float,
    y_top: float,
    splitter_x: float,
    bend: float,
    freqs_hz: np.ndarray,
) -> pf.Component:
    """LO feedthrough route from the top chip edge down and into the splitter input.

    Local coordinates put the top-edge ``EDGE`` port at the origin. The path drops
    straight down, turns through a quarter-circle bend to the right and runs straight
    into ``LO`` at the splitter's ``LO_IN`` port.
    """
    comp = pf.Component(name, technology=pdk.require_installed(cfg))
    layer = cfg.layer("sin_core")
    width = cfg.wg_width
    y_end = -y_top
    x_end = splitter_x - x_feed
    path = pf.Path(origin=(0.0, 0.0), width=width)
    path.segment(endpoint=(0.0, y_end + bend))
    kappa = _BEZIER_QUARTER
    path.bezier(
        [
            (0.0, y_end + bend * (1.0 - kappa)),
            (bend * (1.0 - kappa), y_end),
            (bend, y_end),
        ],
        min_evals=blocks.PATH_EVALS,
    )
    path.segment(endpoint=(x_end, y_end))
    comp.add(layer, path)
    comp.add_port(pdk.port(cfg, (0.0, 0.0), 270.0), port_name="EDGE")
    comp.add_port(pdk.port(cfg, (x_end, y_end), 180.0), port_name="LO")
    length = float(path.length())
    comp.add_model(
        smodels.route_model(cfg, length, freqs_hz, ports=("EDGE", "LO")),
        model_name="route",
    )
    return comp


def build(
    cfg: AcceleratorConfig,
    card: LayoutCard,
    planned: dict[str, Any],
    gds_path: str | Path,
) -> Path:
    """Write ``pta_larger_bank.gds`` with the placed bank and splitter fan-out."""
    scaled_cfg = _scaled_from_plan(cfg, planned)
    top = _assemble(scaled_cfg, card, planned)
    target = Path(gds_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    top.write_gds(str(target))
    return target


def preview(planned: dict[str, Any], svg_path: str | Path) -> Path:
    """Write ``pta_larger_bank.svg``: a labelled preview of the bank and LO fan-out."""
    env = planned["envelope"]
    x0, y0, x1, y1 = env["x_min"], env["y_min"], env["x_max"], env["y_max"]
    pad = 300.0
    scale = 0.045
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
        f'  <rect x="{sx(x0):.2f}" y="{sy(y1):.2f}" width="{(x1 - x0) * scale:.2f}" '
        f'height="{(y1 - y0) * scale:.2f}" fill="#f8fafc" stroke="#111827" '
        'stroke-width="1.2" stroke-dasharray="6 4"/>',
    ]

    def rect(box: list[float], fill: str, stroke: str, stroke_width: float = 0.5) -> None:
        lines.append(
            f'  <rect x="{sx(box[0]):.2f}" y="{sy(box[3]):.2f}" '
            f'width="{(box[2] - box[0]) * scale:.2f}" '
            f'height="{(box[3] - box[1]) * scale:.2f}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{stroke_width:.2f}"/>'
        )

    fp = planned["floorplan"]
    lane_y = planned["lane_y_um"]
    n = len(lane_y)
    k = int(planned["scale"]["lines"])
    line_pitch = float(planned["line_pitch_um"])
    lane_pitch = float(fp["lane_pitch"])
    mzm_len = float(fp["mzm_length"])
    site = planned["core_site"]["box_um"]
    rect(site, "#fde68a", "#b45309", 0.8)
    lines.append(
        f'  <text x="{sx(0.5 * (site[0] + site[2])):.2f}" '
        f'y="{sy(0.0) - 4:.2f}" font-family="sans-serif" font-size="8" '
        'text-anchor="middle" fill="#92400e">CORE SITE</text>'
    )

    for lane in range(n):
        y = float(lane_y[lane])
        lane_box = [
            float(fp["mzm_x"]) - 20.0,
            y - 0.5 * lane_pitch,
            float(fp["hybrid_x"]) + blocks.HYBRID_HALF_LENGTH,
            y + 0.5 * lane_pitch,
        ]
        rect(lane_box, "none", "#cbd5e1", 0.4)
        for line in range(k):
            mzm_y = y - (line - (k - 1) / 2.0) * line_pitch
            rect(
                [
                    float(fp["mzm_x"]),
                    mzm_y - 10.0,
                    float(fp["mzm_x"]) + mzm_len,
                    mzm_y + 10.0,
                ],
                "#bfdbfe",
                "#2563eb",
                0.2,
            )
        rect(
            [
                float(fp["mux_x"]) - 40.0,
                y - 60.0,
                float(fp["mux_x"]) + 80.0,
                y + 60.0,
            ],
            "#ddd6fe",
            "#6d28d9",
            0.3,
        )
        rect(
            [
                float(fp["hybrid_x"]) - blocks.HYBRID_HALF_LENGTH,
                y - 30.0,
                float(fp["hybrid_x"]) + blocks.HYBRID_HALF_LENGTH,
                y + 30.0,
            ],
            "#bbf7d0",
            "#15803d",
            0.4,
        )
        if lane in (0, 7, 8, 15) or n <= 4:
            lines.append(
                f'  <text x="{sx(float(fp["mzm_x"]) + 80.0):.2f}" '
                f'y="{sy(y) - 3:.2f}" font-family="sans-serif" font-size="7" '
                f'fill="#1e3a8a">L{lane}</text>'
            )

    splitter = planned["splitter"]
    rect(splitter["box_um"], "#fecaca", "#b91c1c", 0.6)
    lines.append(
        f'  <text x="{sx(splitter["x_um"] + blocks.LO_SPLITTER_LENGTH_UM):.2f}" '
        f'y="{sy(0.0) - 8:.2f}" font-family="sans-serif" font-size="8" '
        'text-anchor="middle" fill="#991b1b">LO_SPLITTER_1x16</text>'
    )

    feed = splitter["feed_route"]
    feed_points = " ".join(
        f"{sx(point[0]):.2f},{sy(point[1]):.2f}" for point in feed["points_um"]
    )
    lines.append(
        f'  <polyline points="{feed_points}" fill="none" stroke="#dc2626" '
        'stroke-width="2.0"/>'
    )
    lines.append(
        f'  <text x="{sx(float(splitter["feed_x_um"])):.2f}" '
        f'y="{sy(y1) - 6:.2f}" font-family="sans-serif" font-size="8" '
        'text-anchor="middle" fill="#991b1b">LO FEEDTHROUGH</text>'
    )

    width_px_line = max(0.8, float(planned["scale"].get("wg_width", 0.8)) * scale)
    for route in planned["fanout"]["routes"]:
        points = " ".join(
            f"{sx(point[0]):.2f},{sy(point[1]):.2f}" for point in route["points_um"]
        )
        lines.append(
            f'  <polyline points="{points}" fill="none" stroke="#7c3aed" '
            f'stroke-width="{max(1.0, width_px_line):.2f}"/>'
        )
    lines.append(
        f'  <text x="{sx(0.5 * (x0 + x1)):.2f}" y="16" font-family="sans-serif" '
        'font-size="12" font-weight="bold" text-anchor="middle" fill="#111827">'
        f'PTA larger bank: {n} lanes x {k} lines, on-chip 1x{n} LO fan-out</text>'
    )
    lines.append("</svg>")
    target = Path(svg_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return target


# -- geometry checks against the plan -------------------------------------------------


def _check(check: str, passes: bool, detail: str) -> dict[str, Any]:
    return {"check": check, "passes": bool(passes), "detail": detail}


def report(
    cfg: AcceleratorConfig,
    card: LayoutCard,
    planned: dict[str, Any],
    gds_path: str | Path,
    preview_svg: str | Path | None = None,
) -> dict[str, Any]:
    """Measure the GDS bank, splitter, fan-out, ports and layers against the plan."""
    scaled_cfg = _scaled_from_plan(cfg, planned)
    try:
        gds = inspect_gds(gds_path, scaled_cfg, planned, card)
    except ValueError as exc:
        raise LargerLayoutError(str(exc)) from exc
    cell_names = set(gds["cell_names"])
    n, k = scaled_cfg.N, scaled_cfg.K
    fp = planned["floorplan"]
    env = planned["envelope"]
    plan_summary = planned["plan"]
    splitter_plan = planned["splitter"]
    envelope_box = [env["x_min"], env["y_min"], env["x_max"], env["y_max"]]

    # -- bank placements --------------------------------------------------------------
    bank_problems: list[str] = list(gds["bank_problems"])
    missing_cells = gds["bank"]["missing_cells"]
    empty_bank_cells = gds["bank"]["empty_cells"]
    envelope_expected = layout_module.die_envelope_um(scaled_cfg)
    if abs(env["width_um"] - float(envelope_expected["width_um"])) > _UM_TOLERANCE:
        bank_problems.append(
            f"bank envelope width {env['width_um']:g} um differs from the floorplan "
            f"{float(envelope_expected['width_um']):g} um"
        )
    if abs(env["height_um"] - float(envelope_expected["height_um"])) > _UM_TOLERANCE:
        bank_problems.append(
            f"bank envelope height {env['height_um']:g} um differs from the floorplan "
            f"{float(envelope_expected['height_um']):g} um"
        )
    if abs(plan_summary["die_width_mm"] * 1000.0 - env["width_um"]) > 1e-2:
        bank_problems.append(
            f"plan die width {plan_summary['die_width_mm']:g} mm differs from the drawn "
            f"envelope {env['width_um'] / 1000.0:g} mm"
        )
    if abs(plan_summary["die_height_mm"] * 1000.0 - env["height_um"]) > 1e-2:
        bank_problems.append(
            f"plan die height {plan_summary['die_height_mm']:g} mm differs from the drawn "
            f"envelope {env['height_um'] / 1000.0:g} mm"
        )
    expected_lane_y = [
        (index - (n - 1) / 2.0) * float(scaled_cfg.lane_pitch) for index in range(n)
    ]
    measured_lane_y = gds["bank"]["gds_lane_y_um"]
    if any(
        abs(float(planned["lane_y_um"][i]) - yi) > _UM_TOLERANCE
        for i, yi in enumerate(expected_lane_y)
    ):
        bank_problems.append("lane centres do not match the lane-pitch formula")
    if all(value is not None for value in measured_lane_y) and any(
        abs(float(measured_lane_y[i]) - yi) > _UM_TOLERANCE
        for i, yi in enumerate(expected_lane_y)
    ):
        bank_problems.append(
            "GDS hybrid lane centres do not match the lane-pitch formula"
        )
    if abs(float(fp["lane_pitch"]) - float(scaled_cfg.lane_pitch)) > _UM_TOLERANCE:
        bank_problems.append("floorplan lane pitch disagrees with the configuration")
    if abs(float(planned["line_pitch_um"]) - float(scaled_cfg.fiber_pitch)) > _UM_TOLERANCE:
        bank_problems.append("line pitch disagrees with the configuration fibre pitch")
    bounds = gds["bounds_um"]
    if bounds is not None:
        if (
            bounds[0] < envelope_box[0] - _UM_TOLERANCE
            or bounds[1] < envelope_box[1] - _UM_TOLERANCE
            or bounds[2] > envelope_box[2] + _UM_TOLERANCE
            or bounds[3] > envelope_box[3] + _UM_TOLERANCE
        ):
            bank_problems.append(
                f"drawn bank bounds {bounds} leave the plan envelope {envelope_box}"
            )
    else:
        bank_problems.append("GDS has no drawn polygons")
    lane_span = (
        f"{float(measured_lane_y[0]):.1f}..{float(measured_lane_y[-1]):.1f} um"
        if measured_lane_y and measured_lane_y[0] is not None and measured_lane_y[-1] is not None
        else "incomplete"
    )
    bank_detail = (
        f"{n} lanes x {k} lines placed at {float(fp['lane_pitch']):g} um lane pitch and "
        f"{float(planned['line_pitch_um']):g} um line pitch: {n * k} MZM, {n} mux, "
        f"{n} hybrid and 1 core-site placeholder cell; {gds['references_count']} GDS "
        f"cell references checked against planned origins and transforms, with hybrid "
        f"lane centres {lane_span}; GDS bounds "
        + (
            "none"
            if bounds is None
            else "[" + ", ".join(f"{value:.1f}" for value in bounds) + "] um"
        )
        + f" inside plan envelope {env['width_um'] / 1000.0:.3f} x "
        f"{env['height_um'] / 1000.0:.3f} mm = {env['area_mm2']:.2f} mm2; "
        + ("envelope matches the plan" if not bank_problems else "; ".join(bank_problems[:3]))
    )
    bank_check = _check("bank", not bank_problems, bank_detail)

    # -- splitter placements ----------------------------------------------------------
    splitter_problems: list[str] = list(gds["splitter_problems"])
    splitter_cell = str(splitter_plan["name"])
    feed_cell = str(splitter_plan["feed_route"]["name"])
    expected_inputs = int(splitter_plan["count"])
    if int(splitter_plan["count"]) != n:
        splitter_problems.append(
            f"splitter is 1x{splitter_plan['count']}, expected 1x{n} from the plan"
        )
    if splitter_plan["input_fibres"] != 1:
        splitter_problems.append("on-chip splitter must have one LO feedthrough fibre")
    if abs(float(splitter_plan["x_um"]) - (float(fp["core_out_x"]) + card.geometry.splitter_gap_um)) > _UM_TOLERANCE:
        splitter_problems.append("splitter x does not match the card gap from the core output")
    splitter_origin = gds["splitter"]["gds_origin_um"]
    splitter_box = gds["splitter"]["actual_box_um"] or splitter_plan["box_um"]
    core_site = gds["splitter"]["actual_core_box_um"]
    hybrid_face_x = gds["splitter"]["actual_hybrid_face_x_um"]
    if hybrid_face_x is None:
        hybrid_face_x = float(splitter_plan["hybrid_face_x_um"])
    if splitter_box[0] <= fp["core_out_x"]:
        splitter_problems.append("splitter overlaps the core output side")
    if splitter_box[2] >= hybrid_face_x:
        splitter_problems.append("splitter outputs do not face the hybrid column")
    if (
        splitter_box[0] < envelope_box[0] - _UM_TOLERANCE
        or splitter_box[1] < envelope_box[1] - _UM_TOLERANCE
        or splitter_box[2] > envelope_box[2] + _UM_TOLERANCE
        or splitter_box[3] > envelope_box[3] + _UM_TOLERANCE
    ):
        splitter_problems.append("splitter footprint leaves the die envelope")
    if _segment_enters_box(splitter_box[:2], splitter_box[2:], core_site):
        splitter_problems.append("splitter footprint enters the core site")
    outputs = splitter_plan["outputs_um"]
    if len(outputs) != expected_inputs:
        splitter_problems.append(
            f"splitter lists {len(outputs)} outputs, expected {expected_inputs}"
        )
    elif any(
        abs(float(outputs[i][1]) - (i - (expected_inputs - 1) / 2.0) * blocks.LO_SPLITTER_PITCH_UM)
        > _UM_TOLERANCE
        for i in range(expected_inputs)
    ):
        splitter_problems.append("splitter outputs are not in lane order")
    if splitter_plan["placement"] != plan_summary["placement"]:
        splitter_problems.append(
            f"splitter placement {splitter_plan['placement']!r} differs from the plan "
            f"{plan_summary['placement']!r}"
        )
    if splitter_plan["placement"] != "hybrid_column_faces_splitter":
        splitter_problems.append("splitter does not face the hybrid column")
    feed_plan = splitter_plan["feed_route"]
    measured_feed = gds["splitter"]["feed_route"]
    feed_problems: list[str] = list(gds["splitter"]["feed_extraction_problems"])
    feed_detail: dict[str, Any] | None = None
    if measured_feed is not None:
        feed_detail = {
            key: value
            for key, value in measured_feed.items()
            if key != "points_um"
        }
        feed_detail["core_clearance_um"] = gds["splitter"]["feed_core_clearance_um"]
        feed_detail["splitter_input_clearance_um"] = gds["splitter"][
            "feed_splitter_input_clearance_um"
        ]
        feed_detail["core_overlap"] = gds["splitter"]["feed_core_overlap"]
        feed_detail["splitter_overlap"] = gds["splitter"]["feed_splitter_overlap"]
        feed_start = [float(v) for v in feed_detail["start_um"]]
        feed_end = [float(v) for v in feed_detail["end_um"]]
        endpoint_tol = _DRAWN_ENDPOINT_TOLERANCE_UM
        if abs(feed_start[1] - float(env["y_max"])) > endpoint_tol:
            feed_problems.append("LO feedthrough does not start at the top die edge")
        feed_origin = gds["splitter"]["feed_origin_um"]
        expected_start = (
            [float(v) for v in feed_origin]
            if feed_origin is not None
            else [float(feed_plan["start_um"][0]), float(feed_plan["start_um"][1])]
        )
        if any(
            abs(feed_start[axis] - expected_start[axis]) > endpoint_tol
            for axis in range(2)
        ):
            feed_problems.append(
                "LO feedthrough start does not match the placed feedthrough port"
            )
        splitter_input = gds["splitter"]["splitter_input_um"]
        if any(
            abs(feed_end[axis] - float(splitter_input[axis])) > endpoint_tol
            for axis in range(2)
        ):
            feed_problems.append("LO feedthrough does not end at the splitter LO_IN port")
        measured_radius = feed_detail.get("bend_radius_um")
        minimum_radius = float(scaled_cfg.drc_min_radius)
        if measured_radius is None:
            feed_problems.append("LO feedthrough bend radius could not be measured")
        elif float(measured_radius) + 1e-9 < minimum_radius:
            feed_problems.append(
                f"LO feedthrough bend radius {float(measured_radius):g} um is "
                f"below the {minimum_radius:g} um minimum"
            )
    feed_problems.extend(gds["splitter"]["feed_polygon_clearance_problems"])
    feed_problems.extend(gds["splitter"]["feed_intrusions"])
    feed_problems.extend(gds["splitter"]["feed_outside"])
    splitter_problems.extend(feed_problems)
    measured_splitter_x = (
        float(splitter_origin[0]) if splitter_origin is not None else float(splitter_plan["x_um"])
    )
    measured_feed_radius = None if feed_detail is None else feed_detail.get("bend_radius_um")
    if feed_detail is not None and measured_feed_radius is not None:
        core_clearance = gds["splitter"]["feed_core_clearance_um"]
        input_clearance = gds["splitter"]["feed_splitter_input_clearance_um"]
        core_clearance_text = (
            "n/a" if core_clearance is None else f"{float(core_clearance):.2f} um"
        )
        input_clearance_text = (
            "n/a"
            if input_clearance is None
            else f"{float(input_clearance):.2f} um"
        )
        feed_text = (
            f"1 LO feedthrough fibre measured from the GDS route polygon from the top "
            f"edge at x={float(feed_detail['start_um'][0]):.1f} um with a "
            f"{float(measured_feed_radius):g} um bend and "
            f"{float(feed_detail['length_um']):.1f} um length; polygon clearance "
            f"{core_clearance_text} to the core site and {input_clearance_text} "
            f"to the splitter input; "
        )
    else:
        feed_text = "1 LO feedthrough fibre route polygon could not be measured; "
    splitter_detail = (
        f"one 1x{n} MMI star splitter measured at x={measured_splitter_x:.1f} um "
        f"({card.geometry.splitter_gap_um:g} um from the core output) with 1 input and "
        f"{expected_inputs} outputs facing the measured hybrid column at x="
        f"{float(hybrid_face_x):.1f} um; {feed_text}"
        + ("ok" if not splitter_problems else "; ".join(splitter_problems[:3]))
    )
    splitter_check = _check("splitter", not splitter_problems, splitter_detail)

    # -- fan-out measured from GDS route polygons -------------------------------------
    measured_fanout = gds["fanout"]
    fanout_problems: list[str] = list(measured_fanout["problems"])
    routes = measured_fanout["routes"]
    missing_routes = measured_fanout["missing_routes"]
    empty_routes = measured_fanout["empty_routes"]
    raw_spacing = measured_fanout["min_centerline_spacing_um"]
    min_spacing = (
        float(raw_spacing)
        if raw_spacing is not None and math.isfinite(float(raw_spacing))
        else None
    )
    min_edge_gap = measured_fanout["min_edge_gap_um"]
    required_gap = float(scaled_cfg.drc_min_gap)
    min_radius = measured_fanout["min_bend_radius_um"]
    spacing_text = "n/a" if min_spacing is None else f"{min_spacing:.2f} um"
    gap_text = "n/a" if min_edge_gap is None else f"{float(min_edge_gap):.2f} um"
    radius_text = "n/a" if min_radius is None else f"{float(min_radius):.2f} um"
    fanout_detail = (
        f"{measured_fanout['route_count']} GDS-measured fan-out routes over "
        f"dx={float(measured_fanout['dx_um']):g} um from placed splitter outputs to "
        f"placed hybrid LO_IN ports; {measured_fanout['crossing_count']} crossing pair(s); "
        f"minimum adjacent centreline spacing {spacing_text} ({gap_text} polygon edge gap, "
        f"minimum {required_gap:g} um); minimum centreline bend radius {radius_text} "
        f"(minimum {float(scaled_cfg.drc_min_radius):g} um); total route "
        f"{float(measured_fanout['total_length_um']) / 1000.0:.3f} mm, longest "
        f"{float(measured_fanout['max_length_um']) / 1000.0:.3f} mm; "
        + (
            "all routes inside the envelope and outside the core site and hybrid bodies"
            if not fanout_problems
            else "; ".join(fanout_problems[:3])
        )
    )
    fanout_check = _check("fanout", not fanout_problems, fanout_detail)

    # -- plan and ports measured from placed references -------------------------------
    plan_problems: list[str] = []
    if not plan_summary["passes"]:
        plan_problems.append("the larger-accelerator plan report does not pass")
    if plan_summary["lanes"] != n or plan_summary["lines"] != k:
        plan_problems.append(
            f"plan is {plan_summary['lanes']} lanes x {plan_summary['lines']} lines, "
            f"drawn layout is {n} x {k}"
        )
    if abs(plan_summary["baud_ghz"] - float(scaled_cfg.baud_ghz)) > 1e-9:
        plan_problems.append(
            f"plan baud rate {plan_summary['baud_ghz']:g} GBd differs from the build "
            f"{float(scaled_cfg.baud_ghz):g} GBd"
        )
    port_data = gds["ports"]
    plan_problems.extend(port_data["problems"])
    port_counts = {
        "optical_ports": int(port_data["optical_ports"]),
        "signal_inputs": int(port_data["signal_inputs"]),
        "lo_inputs": int(port_data["lo_inputs"]),
        "detector_planes": int(port_data["detector_planes"]),
        "feedthrough_fibres": int(port_data["feedthrough_fibres"]),
        "off_chip_lo_fibres": int(port_data["off_chip_lo_fibres"]),
    }
    expected_counts = {
        "optical_ports": plan_summary["optical_ports"],
        "signal_inputs": plan_summary["signal_inputs"],
        "lo_inputs": plan_summary["lo_input_fibres"],
        "detector_planes": plan_summary["detector_planes"],
        "feedthrough_fibres": plan_summary["feedthrough_fibres"],
    }
    for key, expected_value in expected_counts.items():
        if port_counts[key] != expected_value:
            plan_problems.append(
                f"{key} is {port_counts[key]}, plan expects {expected_value}"
            )
    if port_counts["optical_ports"] != n * k + 1 + 2 * n:
        plan_problems.append(
            f"optical port count {port_counts['optical_ports']} is not {n}*{k} + 1 + {2 * n}"
        )
    plan_detail = (
        f"{port_counts['optical_ports']} optical ports measured from placed GDS references = "
        f"{port_counts['signal_inputs']} signal inputs + {port_counts['lo_inputs']} LO "
        f"feedthrough + {port_counts['detector_planes']} on-die detector planes; "
        f"{port_counts['feedthrough_fibres']} feedthrough fibres; "
        f"{port_counts['off_chip_lo_fibres']} off-chip LO fibres "
        f"({plan_summary['off_chip_lo_fibres_replaced']} removed); placement "
        f"{plan_summary['placement']}; topology {plan_summary['topology']}; counts, "
        f"scale and envelope match larger_accelerator_report.json "
        f"({n} lanes x {k} lines at {float(scaled_cfg.baud_ghz):g} GBd); "
        + ("ok" if not plan_problems else "; ".join(plan_problems[:3]))
    )
    plan_check = _check("plan", not plan_problems, plan_detail)

    # -- layers -----------------------------------------------------------------------
    design_layers = {tuple(int(v) for v in layer) for layer in scaled_cfg.layers.values()}
    used_layers = {tuple(layer) for layer in gds["used_layers"]}
    layer_problems: list[str] = []
    if RESERVED_LAYER in used_layers:
        layer_problems.append("drawing uses the reserved 0/0 layer")
    stray = sorted(used_layers - design_layers)
    if stray:
        layer_problems.append(
            "drawing uses layer(s) outside the design map: "
            + ", ".join(f"{layer[0]}/{layer[1]}" for layer in stray)
        )
    if not used_layers:
        layer_problems.append("drawing has no layers")
    if (1, 0) not in used_layers:
        layer_problems.append("drawing has no sin_core layer 1/0")
    layer_detail = (
        f"{len(used_layers)} design layer(s) used ("
        + ", ".join(f"{layer[0]}/{layer[1]}" for layer in sorted(used_layers))
        + "), none reserved 0/0; "
        + (f"{gds['polygon_count']} polygon(s) drawn" if not layer_problems else layer_problems[0])
    )
    layer_check = _check("layers", not layer_problems, layer_detail)

    checks = [bank_check, splitter_check, fanout_check, plan_check, layer_check]
    failures = [check for check in checks if not check["passes"]]
    routes_detail = routes
    payload = {
        "schema": SCHEMA,
        "name": card.name,
        "status": card.status,
        "source": card.source,
        "plan": plan_summary,
        "floorplan": fp,
        "envelope": env,
        "bank": {
            "lanes": n,
            "lines": k,
            "lane_pitch_um": float(fp["lane_pitch"]),
            "line_pitch_um": float(planned["line_pitch_um"]),
            "lane_y_um": planned["lane_y_um"],
            "gds_lane_y_um": measured_lane_y,
            "mzm_cells": n * k,
            "mux_cells": n,
            "hybrid_cells": n,
            "core_site": planned["core_site"],
            "gds_bounds_um": gds["bounds_um"],
            "plan_envelope_um": envelope_box,
            "cell_count": len(gds["cell_names"]),
            "library_cell_count": gds["library_cell_count"],
            "references_checked": gds["references_count"],
            "missing_cells": missing_cells,
            "empty_cells": empty_bank_cells,
            "placement_problems": gds["bank"]["placement_problems"],
        },
        "splitter": {
            "name": splitter_cell,
            "count": n,
            "x_um": float(measured_splitter_x),
            "box_um": splitter_box,
            "gds_origin_um": splitter_origin,
            "gds_feed_origin_um": gds["splitter"]["feed_origin_um"],
            "splitter_input_um": gds["splitter"]["splitter_input_um"],
            "outputs_um": outputs,
            "hybrid_face_x_um": float(hybrid_face_x),
            "input_fibres": int(splitter_plan["input_fibres"]),
            "placement": splitter_plan["placement"],
            "feed_route": feed_detail,
            "feed_route_measured_from_gds": measured_feed is not None,
            "feed_extraction_problems": gds["splitter"]["feed_extraction_problems"],
            "feed_intrusions": gds["splitter"]["feed_intrusions"],
            "feed_outside": gds["splitter"]["feed_outside"],
            "feed_core_clearance_um": gds["splitter"]["feed_core_clearance_um"],
            "feed_splitter_input_clearance_um": gds["splitter"][
                "feed_splitter_input_clearance_um"
            ],
            "feed_core_overlap": gds["splitter"]["feed_core_overlap"],
            "feed_splitter_overlap": gds["splitter"]["feed_splitter_overlap"],
            "feed_polygon_clearance_problems": gds["splitter"][
                "feed_polygon_clearance_problems"
            ],
            "feed_core_min_gap_um": gds["splitter"]["feed_core_min_gap_um"],
            "measured_feed_bend_radius_um": measured_feed_radius,
            "feed_x_um": float(splitter_plan["feed_x_um"]),
            "feed_bend_radius_um": float(splitter_plan["feed_bend_radius_um"]),
            "placement_problems": gds["splitter"]["placement_problems"],
        },
        "fanout": {
            "routes": routes_detail,
            "route_count": int(measured_fanout["route_count"]),
            "dx_um": float(measured_fanout["dx_um"]),
            "output_order_matches_lane_order": bool(
                measured_fanout["output_order_matches_lane_order"]
            ),
            "crossings": measured_fanout["crossings"],
            "crossing_count": int(measured_fanout["crossing_count"]),
            "polygon_overlaps": measured_fanout["polygon_overlaps"],
            "overlap_count": int(measured_fanout["overlap_count"]),
            "min_centerline_spacing_um": min_spacing,
            "min_edge_gap_um": None if min_edge_gap is None else float(min_edge_gap),
            "clearance_pair": measured_fanout["clearance_pair"],
            "drc_min_gap_um": required_gap,
            "min_bend_radius_um": None if min_radius is None else float(min_radius),
            "drc_min_radius_um": float(scaled_cfg.drc_min_radius),
            "total_length_um": float(measured_fanout["total_length_um"]),
            "max_length_um": float(measured_fanout["max_length_um"]),
            "drawn_width_range_um": measured_fanout["drawn_width_range_um"],
            "intrusions": measured_fanout["intrusions"],
            "outside_envelope": measured_fanout["outside_envelope"],
            "missing_routes": missing_routes,
            "empty_routes": empty_routes,
            "endpoint_problems": measured_fanout["endpoint_problems"],
            "extraction_problems": measured_fanout["extraction_problems"],
            "placement_problems": measured_fanout["placement_problems"],
            "note": (
                "endpoints, lane order, crossings, bend radius and clearance are "
                "measured from the placed GDS route polygons and cell references; "
                "drawn route lengths and bend radii are local geometry; optical loss "
                "stays the pta.larger_accelerator plan model"
            ),
        },
        "ports": {
            **port_counts,
            "expected": plan_summary["optical_ports"],
            "problems": plan_problems,
        },
        "layers": {
            "used": [list(layer) for layer in sorted(used_layers)],
            "design_map": [list(layer) for layer in sorted(design_layers)],
            "reserved_0_0_used": RESERVED_LAYER in used_layers,
            "polygon_count": gds["polygon_count"],
        },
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
class LargerLayoutResult:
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
    accelerator_card_path: str | Path | None = None,
) -> LargerLayoutResult:
    """Write the larger bank GDS, SVG preview and checked report."""
    card = load_card(card_path)
    accel_card = larger_accelerator.load_card(accelerator_card_path)
    planned = plan(cfg, card, accelerator_card=accel_card)
    gds_path = build(cfg, card, planned, cfg.path("larger_layout_gds"))
    svg_path = preview(planned, cfg.path("larger_layout_svg"))
    payload = report(cfg, card, planned, gds_path, preview_svg=svg_path)
    report_path = _write(payload, cfg.path("larger_layout"))
    return LargerLayoutResult(
        report=payload,
        report_path=report_path,
        gds_path=gds_path,
        svg_path=svg_path,
    )


def summarize(payload: dict[str, Any]) -> str:
    """One line for the CLI: lanes, splitter, crossings and checks."""
    bank = payload["bank"]
    fanout = payload["fanout"]
    checks = payload["checks"]
    failed = sum(1 for check in checks if not check["passes"])
    radius = fanout.get("min_bend_radius_um")
    radius_text = "n/a" if radius is None else f"{float(radius):.1f} um"
    return (
        f"larger layout: {bank['lanes']} lanes x {bank['lines']} lines at "
        f"{bank['lane_pitch_um']:g} um pitch; 1x{bank['lanes']} LO splitter; "
        f"{fanout['route_count']} fan-out routes, {fanout['crossing_count']} crossing(s), "
        f"min bend radius {radius_text}; "
        f"{len(checks) - failed}/{len(checks)} checks pass"
    )
