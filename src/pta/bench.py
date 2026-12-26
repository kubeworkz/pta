"""Bench carrier / probe-card fan-out drawing for the chip's 40 um pads.

The chip carries 80 pads at 40 um pitch: 72 drive and heater pads plus 8 detector pads. A
wafer probe station, a probe card or a wire-bonded carrier cannot land on a 40 um pad
without a fan-out, so ``pta bench-carrier`` reads the pad centres from the layout manifest,
draws one test point per pad outside the die, and writes ``pta_bench_carrier.gds`` and
``bench_carrier_report.json``:

* **pads** — every manifest terminal has one 40 um die-side footprint on the reference
  layer, at the manifest centre.
* **test_points** — every pad maps to one 300 um test-point pad on the routing layer, in
  two rows at 500 um pitch outside the die, numbered TP01 to TP80.
* **leaders** — one line per pad from the die-side footprint to its test point. The
  drawing is a probe-card needle map: each line stands for one needle or one bond-wire
  target, so lines that cross in plan view are counted and reported, not hidden.
* **layers** — the drawing uses its own three layers only, none a design layer and none
  the reserved 0/0 layer.
* **outline** — the carrier border is closed, the die sits inside it, and every pad, test
  point and leader stays inside it.

``status: local`` travels with the report, as it does for the frame and the test
structures: the card's pad size, pitch and rows are the numbers this build draws to, not a
probe-card vendor's rules. The drawing maps the pads; the probe card or carrier PCB is
still a bench build item.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from xml.sax.saxutils import escape
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gdstk
import yaml

from .config import DEFAULT_LAYERS, AcceleratorConfig
from .submission import SubmissionError, load_map

#: The shipped card. Resolved against the repository, not the working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
CARD_PATH = REPO_ROOT / "configs" / "bench_carrier.yaml"

#: The layer a shuttle reserves for its own frame, scribe lane and alignment marks.
RESERVED_LAYER = (0, 0)

#: Slack when comparing a drawn figure with the plan, um: both come from the same
#: arithmetic, so this only absorbs the GDS grid rounding.
_UM_TOLERANCE = 2e-3


class BenchCarrierError(ValueError):
    """The card, the manifest or the drawings cannot be read as this module needs them."""


@dataclass(frozen=True)
class FanoutRule:
    """The fan-out geometry: pad sizes, pitch, rows, gap, margin and line width."""

    test_pad_um: float
    pitch_um: float
    die_pad_um: float
    trace_um: float
    row_gap_um: float
    margin_um: float
    outline_um: float
    rows: int


@dataclass(frozen=True)
class BenchCard:
    """The parsed card: the numbers a probe-card vendor's rules would replace."""

    name: str
    status: str
    source: str
    fanout: FanoutRule
    layers: dict[str, tuple[int, int]]


def _number(value: Any, where: str) -> float:
    """A positive number from the card, or a failure that names the entry."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0.0:
        raise BenchCarrierError(f"{where} must be a positive number, got {value!r}")
    return float(value)


def _positive_int(value: Any, where: str) -> int:
    """A positive integer from the card, or a failure that names the entry."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise BenchCarrierError(f"{where} must be a positive integer, got {value!r}")
    return int(value)


def _gds(value: Any, where: str) -> tuple[int, int]:
    """A ``[layer, datatype]`` pair from the card, or a failure naming the entry."""
    if (
        not isinstance(value, list)
        or len(value) != 2
        or not all(isinstance(item, int) and not isinstance(item, bool) for item in value)
    ):
        raise BenchCarrierError(f"{where} must be [layer, datatype], got {value!r}")
    return (int(value[0]), int(value[1]))


def load_card(path: str | Path | None = None) -> BenchCard:
    """Read and check the card.

    A frame card that is missing or half-filled is an error, never a quiet default. The
    card's layers are checked here rather than left to the report: a bench drawing on a
    design layer would confuse a reader who overlays it on the chip, and the shuttle's
    reserved 0/0 layer belongs to the shuttle.
    """
    card = CARD_PATH if path is None else Path(path)
    if not card.is_file():
        raise BenchCarrierError(f"bench carrier card not found: {card}")
    try:
        payload = yaml.safe_load(card.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise BenchCarrierError(f"card {card} is not valid YAML: {exc}") from exc
    if not isinstance(payload, dict):
        raise BenchCarrierError(f"card {card} is not a mapping")

    try:
        fanout_raw = payload["fanout"]
        layers = {
            str(name): _gds(value, f"layers.{name}") for name, value in payload["layers"].items()
        }
        parsed = BenchCard(
            name=str(payload["name"]),
            status=str(payload["status"]),
            source=str(payload.get("source", "")),
            fanout=FanoutRule(
                test_pad_um=_number(fanout_raw["test_pad_um"], "fanout.test_pad_um"),
                pitch_um=_number(fanout_raw["pitch_um"], "fanout.pitch_um"),
                die_pad_um=_number(fanout_raw["die_pad_um"], "fanout.die_pad_um"),
                trace_um=_number(fanout_raw["trace_um"], "fanout.trace_um"),
                row_gap_um=_number(fanout_raw["row_gap_um"], "fanout.row_gap_um"),
                margin_um=_number(fanout_raw["margin_um"], "fanout.margin_um"),
                outline_um=_number(fanout_raw["outline_um"], "fanout.outline_um"),
                rows=_positive_int(fanout_raw["rows"], "fanout.rows"),
            ),
            layers=layers,
        )
    except KeyError as exc:
        raise BenchCarrierError(f"card {card} has no {exc.args[0]!r} entry") from exc

    for name in ("die_pad", "metal", "outline"):
        if name not in parsed.layers:
            raise BenchCarrierError(f"card {card} declares no {name!r} layer")
    drawn = list(parsed.layers.values())
    if len(set(drawn)) != len(drawn):
        raise BenchCarrierError(f"card {card} gives two parts of the drawing one layer: {drawn}")
    design = set(DEFAULT_LAYERS.values())
    for name, gds in parsed.layers.items():
        if gds in design:
            raise BenchCarrierError(
                f"card {card} puts the {name} on design layer {list(gds)}; the bench drawing "
                "may not be drawn on a layer the circuit uses"
            )
        if gds == RESERVED_LAYER:
            raise BenchCarrierError(
                f"card {card} puts the {name} on {list(RESERVED_LAYER)}, the layer a shuttle "
                "reserves for its own frame and alignment marks"
            )
    rule = parsed.fanout
    if rule.pitch_um <= rule.test_pad_um:
        raise BenchCarrierError(
            f"fanout.pitch_um ({rule.pitch_um:g}) must be larger than fanout.test_pad_um "
            f"({rule.test_pad_um:g}) so neighbouring test points do not touch"
        )
    if rule.trace_um >= rule.test_pad_um:
        raise BenchCarrierError(
            f"fanout.trace_um ({rule.trace_um:g}) must be smaller than fanout.test_pad_um "
            f"({rule.test_pad_um:g})"
        )
    if rule.outline_um >= rule.margin_um:
        raise BenchCarrierError(
            f"fanout.outline_um ({rule.outline_um:g}) must be smaller than fanout.margin_um "
            f"({rule.margin_um:g})"
        )
    if rule.rows > 2:
        raise BenchCarrierError(
            f"fanout.rows ({rule.rows}) must be 1 or 2: the fan-out keeps one row above and "
            "one below the die"
        )
    return parsed


def load_manifest(
    path: str | Path,
) -> tuple[tuple[float, float, float, float], list[dict[str, Any]]]:
    """Read the die box and the drawn terminals from a layout manifest."""
    manifest = Path(path)
    if not manifest.is_file():
        raise BenchCarrierError(
            f"layout manifest not found: {manifest}; run `pta layout` first"
        )
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BenchCarrierError(f"{manifest} is not valid JSON: {exc}") from exc
    bounds = payload.get("bounds_um")
    terminals = payload.get("terminals") or []
    if not isinstance(bounds, dict) or not all(
        key in bounds for key in ("x_min", "y_min", "x_max", "y_max")
    ):
        raise BenchCarrierError(f"{manifest} has no complete bounds_um box")
    if not isinstance(terminals, list) or not terminals:
        raise BenchCarrierError(f"{manifest} has no drawn terminals to fan out")
    seen: set[str] = set()
    for terminal in terminals:
        for key in ("name", "net", "kind", "role", "center_um", "pad_size_um"):
            if key not in terminal:
                raise BenchCarrierError(
                    f"{manifest} has a terminal with no {key!r}: {terminal.get('name')!r}"
                )
        name = str(terminal["name"])
        if name in seen:
            raise BenchCarrierError(f"{manifest} names two terminals {name!r}")
        seen.add(name)
    die = (
        float(bounds["x_min"]),
        float(bounds["y_min"]),
        float(bounds["x_max"]),
        float(bounds["y_max"]),
    )
    return die, terminals


def _spatial_key(label: str):
    """Order pads left to right, and pads at the same x closest to the row first.

    With the top row above the die and the bottom row below it, this order keeps the leader
    lines nearly parallel and leaves the fewest crossings in plan view. Pads in one vertical
    column are stacked from the row outward, so a lower pad fans past the pad above it.
    """
    inward = -1.0 if label == "top" else 1.0

    def key(terminal: dict[str, Any]) -> tuple:
        x, y = (float(value) for value in terminal["center_um"])
        return (round(x, 6), inward * y, str(terminal["name"]))

    return key


def plan(
    card: BenchCard,
    die_um: tuple[float, float, float, float],
    terminals: list[dict[str, Any]],
) -> dict[str, Any]:
    """Place the die footprints, the test-point rows and the carrier box."""
    rule = card.fanout
    x_min, y_min, x_max, y_max = die_um
    centre_x = 0.5 * (x_min + x_max)
    centre_y = 0.5 * (y_min + y_max)
    row_centres: list[float] = [y_max + rule.row_gap_um + 0.5 * rule.test_pad_um]
    if rule.rows == 2:
        row_centres.append(y_min - rule.row_gap_um - 0.5 * rule.test_pad_um)
    row_names = ["top", "bottom"] if rule.rows == 2 else ["top"]

    if rule.rows == 1:
        groups = [sorted(terminals, key=_spatial_key("top"))]
    else:
        top = [t for t in terminals if float(t["center_um"][1]) >= centre_y]
        bottom = [t for t in terminals if float(t["center_um"][1]) < centre_y]
        groups = [
            sorted(top, key=_spatial_key("top")),
            sorted(bottom, key=_spatial_key("bottom")),
        ]
    ordered = [terminal for group in groups for terminal in group]
    count = len(ordered)
    row_counts = [len(group) for group in groups]

    pads: list[dict[str, Any]] = []
    index = 0
    for row, (row_centre, row_name, group) in enumerate(
        zip(row_centres, row_names, groups), start=1
    ):
        row_count = len(group)
        for column, terminal in enumerate(group):
            x = centre_x + (column - 0.5 * (row_count - 1)) * rule.pitch_um
            y = row_centre
            pads.append(
                {
                    "test_point": f"TP{index + 1:02d}",
                    "row": row,
                    "row_name": row_name,
                    "column": column + 1,
                    "test_point_um": [round(x, 6), round(y, 6)],
                    "pad": str(terminal["name"]),
                    "net": str(terminal["net"]),
                    "kind": str(terminal["kind"]),
                    "role": str(terminal["role"]),
                    "layer": str(terminal.get("layer", "")),
                    "die_pad_um": [round(float(v), 6) for v in terminal["center_um"]],
                    "pad_size_um": [round(float(v), 6) for v in terminal["pad_size_um"]],
                }
            )
            index += 1

    left = min([x_min] + [pad["test_point_um"][0] - 0.5 * rule.test_pad_um for pad in pads])
    right = max([x_max] + [pad["test_point_um"][0] + 0.5 * rule.test_pad_um for pad in pads])
    bottom = min([y_min] + [pad["test_point_um"][1] - 0.5 * rule.test_pad_um for pad in pads])
    top = max([y_max] + [pad["test_point_um"][1] + 0.5 * rule.test_pad_um for pad in pads])
    carrier = (
        left - rule.margin_um,
        bottom - rule.margin_um,
        right + rule.margin_um,
        top + rule.margin_um,
    )
    return {
        "die_um": [float(v) for v in die_um],
        "carrier_um": [round(v, 6) for v in carrier],
        "pads": pads,
        "row_counts": row_counts,
        "rows": rule.rows,
    }


def _stroke(
    start: tuple[float, float], end: tuple[float, float], width: float
) -> gdstk.Polygon:
    """One straight leader drawn as a thin rectangle from start to end."""
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = math.hypot(dx, dy)
    if length <= 0.0:
        raise BenchCarrierError(f"leader from {start} to {end} has zero length")
    nx = -dy / length * 0.5 * width
    ny = dx / length * 0.5 * width
    return gdstk.Polygon(
        [
            (start[0] + nx, start[1] + ny),
            (end[0] + nx, end[1] + ny),
            (end[0] - nx, end[1] - ny),
            (start[0] - nx, start[1] - ny),
        ]
    )


def build(card: BenchCard, planned: dict[str, Any], gds_path: str | Path) -> Path:
    """Write the fan-out GDS: die footprints, test points, leaders and carrier border."""
    rule = card.fanout
    die_layer = card.layers["die_pad"]
    metal_layer = card.layers["metal"]
    outline_layer = card.layers["outline"]
    cell = gdstk.Cell("BENCH_CARRIER")
    for pad in planned["pads"]:
        dx, dy = pad["die_pad_um"]
        cell.add(
            gdstk.rectangle(
                (dx - 0.5 * rule.die_pad_um, dy - 0.5 * rule.die_pad_um),
                (dx + 0.5 * rule.die_pad_um, dy + 0.5 * rule.die_pad_um),
                layer=die_layer[0],
                datatype=die_layer[1],
            )
        )
        tx, ty = pad["test_point_um"]
        cell.add(
            gdstk.rectangle(
                (tx - 0.5 * rule.test_pad_um, ty - 0.5 * rule.test_pad_um),
                (tx + 0.5 * rule.test_pad_um, ty + 0.5 * rule.test_pad_um),
                layer=metal_layer[0],
                datatype=metal_layer[1],
            )
        )
        leader = _stroke((dx, dy), (tx, ty), rule.trace_um)
        leader.layer = metal_layer[0]
        leader.datatype = metal_layer[1]
        cell.add(leader)

    x0, y0, x1, y1 = planned["carrier_um"]
    border = rule.outline_um
    for rectangle in (
        ((x0, y0), (x1, y0 + border)),
        ((x0, y1 - border), (x1, y1)),
        ((x0, y0 + border), (x0 + border, y1 - border)),
        ((x1 - border, y0 + border), (x1, y1 - border)),
    ):
        cell.add(
            gdstk.rectangle(
                *rectangle,
                layer=outline_layer[0],
                datatype=outline_layer[1],
            )
        )
    library = gdstk.Library()
    library.add(cell)
    target = Path(gds_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    library.write_gds(str(target))
    return target


def preview(card: BenchCard, planned: dict[str, Any], svg_path: str | Path) -> Path:
    """Write a simple SVG preview of the fan-out so it can be read without a GDS viewer.

    The preview draws the carrier border, the die box, the leaders, the 40 um die-side
    footprints and the 300 um test points with their TP numbers, at the drawing's own
    coordinates. It is a view only; the GDS and the report are the checked artifacts.
    """
    rule = card.fanout
    x0, y0, x1, y1 = planned["carrier_um"]
    width = x1 - x0
    height = y1 - y0
    margin = 200.0
    header = 700.0
    view_w = width + 2.0 * margin
    view_h = height + header + margin
    target_w = 1600.0
    target_h = target_w * view_h / view_w

    def at(x: float, y: float) -> tuple[float, float]:
        return (x - x0, y1 - y)

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{target_w:.0f}" '
        f'height="{target_h:.0f}" viewBox="0 0 {view_w:.3f} {view_h:.3f}">',
        "  <title>PTA bench carrier fan-out</title>",
        f'  <rect x="0" y="0" width="{view_w:.3f}" height="{view_h:.3f}" fill="#ffffff"/>',
        (
            f'  <text x="{margin:.1f}" y="310" font-family="sans-serif" font-size="300" '
            'font-weight="bold" fill="#0f172a">PTA bench carrier fan-out</text>'
        ),
        (
            f'  <text x="{margin:.1f}" y="570" font-family="sans-serif" font-size="150" '
            f'fill="#334155">{escape(card.name)}: {len(planned["pads"])} test points '
            f"TP01-{len(planned['pads']):02d}, {rule.test_pad_um:g} x {rule.test_pad_um:g} um "
            f"at {rule.pitch_um:g} um pitch; carrier {width / 1000:.3f} x {height / 1000:.3f} mm"
            "</text>"
        ),
        f'  <g transform="translate({margin:.3f},{header:.3f})">',
        (
            f'    <rect x="0" y="0" width="{width:.3f}" height="{height:.3f}" '
            f'fill="#f8fafc" stroke="#334155" stroke-width="{rule.outline_um:g}"/>'
        ),
    ]
    die = planned["die_um"]
    dx0, dy0 = at(die[0], die[3])
    die_w = die[2] - die[0]
    die_h = die[3] - die[1]
    lines.append(
        f'    <rect x="{dx0:.3f}" y="{dy0:.3f}" width="{die_w:.3f}" height="{die_h:.3f}" '
        'fill="#f1f5f9" stroke="#94a3b8" stroke-width="20" stroke-dasharray="80 60"/>'
    )
    for pad in planned["pads"]:
        px, py = at(pad["die_pad_um"][0], pad["die_pad_um"][1])
        tx, ty = at(pad["test_point_um"][0], pad["test_point_um"][1])
        lines.append(
            f'    <line x1="{px:.3f}" y1="{py:.3f}" x2="{tx:.3f}" y2="{ty:.3f}" '
            f'stroke="#3b82f6" stroke-width="{rule.trace_um:g}" stroke-opacity="0.55" '
            'stroke-linecap="round"/>'
        )
    for pad in planned["pads"]:
        px, py = at(pad["die_pad_um"][0], pad["die_pad_um"][1])
        half = 0.5 * rule.die_pad_um
        lines.append(
            f'    <rect x="{px - half:.3f}" y="{py - half:.3f}" width="{rule.die_pad_um:g}" '
            f'height="{rule.die_pad_um:g}" fill="#0f172a"><title>{escape(pad["pad"])} '
            f'({escape(pad["net"])})</title></rect>'
        )
    for pad in planned["pads"]:
        tx, ty = at(pad["test_point_um"][0], pad["test_point_um"][1])
        half = 0.5 * rule.test_pad_um
        lines.append(
            f'    <rect x="{tx - half:.3f}" y="{ty - half:.3f}" width="{rule.test_pad_um:g}" '
            f'height="{rule.test_pad_um:g}" rx="20" fill="#dbeafe" stroke="#1d4ed8" '
            'stroke-width="12"><title>'
            f'{escape(pad["test_point"])}: {escape(pad["pad"])} ({escape(pad["role"])})'
            '</title></rect>'
        )
        lines.append(
            f'    <text x="{tx:.3f}" y="{ty + 42:.3f}" font-family="sans-serif" '
            'font-size="110" font-weight="bold" text-anchor="middle" fill="#1e3a8a">'
            f'{escape(pad["test_point"])}</text>'
        )
    lines += ["  </g>", "</svg>", ""]
    target = Path(svg_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def _top_cell(gds_path: str | Path) -> gdstk.Cell:
    library = gdstk.read_gds(str(gds_path))
    top_level = library.top_level()
    if not top_level:
        raise BenchCarrierError(f"{gds_path} contains no top-level cell")
    return top_level[0]


def _is_rectangle(polygon: gdstk.Polygon, width: float, height: float, tol: float) -> bool:
    box = polygon.bounding_box()
    return abs((box[1][0] - box[0][0]) - width) <= tol and abs(
        (box[1][1] - box[0][1]) - height
    ) <= tol


def _at_centre(polygon: gdstk.Polygon, centre: tuple[float, float], tol: float) -> bool:
    box = polygon.bounding_box()
    return (
        abs(0.5 * (box[0][0] + box[1][0]) - centre[0]) <= tol
        and abs(0.5 * (box[0][1] + box[1][1]) - centre[1]) <= tol
    )


def _segments_cross(
    first: tuple[tuple[float, float], tuple[float, float]],
    second: tuple[tuple[float, float], tuple[float, float]],
) -> bool:
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    a, b = first
    c, d = second
    return (
        orient(a, b, c) * orient(a, b, d) < 0.0
        and orient(c, d, a) * orient(c, d, b) < 0.0
    )


def _check(check: str, passes: bool, detail: str) -> dict[str, Any]:
    return {"check": check, "passes": bool(passes), "detail": detail}


def report(
    card: BenchCard,
    planned: dict[str, Any],
    gds_path: str | Path,
    layer_map=None,
    preview_svg: str | Path | None = None,
) -> dict[str, Any]:
    """Read the drawing back and check the pads, test points, leaders, layers and border."""
    rule = card.fanout
    top = _top_cell(gds_path)
    shapes = list(top.get_polygons(depth=None))
    die_layer = card.layers["die_pad"]
    metal_layer = card.layers["metal"]
    outline_layer = card.layers["outline"]
    drawn_by_layer: dict[tuple[int, int], list[gdstk.Polygon]] = {}
    for polygon in shapes:
        key = (int(polygon.layer), int(polygon.datatype))
        drawn_by_layer.setdefault(key, []).append(polygon)
    pads = planned["pads"]
    count = len(pads)

    # -- pads: one 40 um die-side footprint per manifest pad, at its centre ------------
    pad_problems: list[str] = []
    die_shapes = drawn_by_layer.get(die_layer, [])
    for pad in pads:
        wanted = pad["pad_size_um"]
        if abs(wanted[0] - rule.die_pad_um) > _UM_TOLERANCE or abs(
            wanted[1] - rule.die_pad_um
        ) > _UM_TOLERANCE:
            pad_problems.append(
                f"{pad['pad']}: manifest pad {wanted[0]:g} x {wanted[1]:g} um, the card "
                f"draws {rule.die_pad_um:g} x {rule.die_pad_um:g} um"
            )
            continue
        centre = (pad["die_pad_um"][0], pad["die_pad_um"][1])
        matches = [
            polygon
            for polygon in die_shapes
            if _is_rectangle(polygon, rule.die_pad_um, rule.die_pad_um, _UM_TOLERANCE)
            and _at_centre(polygon, centre, _UM_TOLERANCE)
        ]
        if len(matches) != 1:
            pad_problems.append(
                f"{pad['pad']}: {len(matches)} die-side 40 um footprint(s) at "
                f"{pad['die_pad_um']} um, expected one"
            )
    if len(die_shapes) != count:
        pad_problems.append(
            f"{len(die_shapes)} die-side footprint(s) drawn for {count} pad(s)"
        )
    counts = Counter(pad["kind"] for pad in pads)
    pad_detail = (
        f"{count} pad(s): {counts.get('rf', 0)} RF, {counts.get('thermal', 0)} heater, "
        f"{counts.get('detector', 0)} detector; every die-side footprint "
        f"{rule.die_pad_um:g} x {rule.die_pad_um:g} um at its manifest centre"
    )
    pad_check = _check("pads", not pad_problems, "; ".join(pad_problems[:3]) if pad_problems else pad_detail)

    # -- test points: one 300 um pad per chip pad, two rows at 500 um pitch -------------
    tp_problems: list[str] = []
    metal_shapes = drawn_by_layer.get(metal_layer, [])
    tp_rectangles = [
        polygon
        for polygon in metal_shapes
        if _is_rectangle(polygon, rule.test_pad_um, rule.test_pad_um, _UM_TOLERANCE)
    ]
    if len(tp_rectangles) != count:
        tp_problems.append(f"{len(tp_rectangles)} test-point pad(s) drawn for {count} pad(s)")
    for pad in pads:
        centre = (pad["test_point_um"][0], pad["test_point_um"][1])
        matches = [
            polygon
            for polygon in tp_rectangles
            if _is_rectangle(polygon, rule.test_pad_um, rule.test_pad_um, _UM_TOLERANCE)
            and _at_centre(polygon, centre, _UM_TOLERANCE)
        ]
        if len(matches) != 1:
            tp_problems.append(
                f"{pad['test_point']} ({pad['pad']}): {len(matches)} test-point pad(s) at "
                f"{pad['test_point_um']} um, expected one"
            )
    names = [pad["test_point"] for pad in pads]
    if len(set(names)) != len(names):
        tp_problems.append("two pads share one test-point number")
    min_spacing = min(
        (
            math.hypot(
                pads[i]["test_point_um"][0] - pads[j]["test_point_um"][0],
                pads[i]["test_point_um"][1] - pads[j]["test_point_um"][1],
            )
            for i in range(count)
            for j in range(i + 1, count)
        ),
        default=float("inf"),
    )
    if min_spacing < rule.pitch_um - _UM_TOLERANCE:
        tp_problems.append(
            f"closest two test points are {min_spacing:.1f} um apart, tighter than the "
            f"{rule.pitch_um:g} um pitch"
        )
    carrier_box = planned["carrier_um"]
    inner = (
        carrier_box[0] + rule.outline_um,
        carrier_box[1] + rule.outline_um,
        carrier_box[2] - rule.outline_um,
        carrier_box[3] - rule.outline_um,
    )
    for pad in pads:
        x, y = pad["test_point_um"]
        half = 0.5 * rule.test_pad_um
        if not (
            x - half >= inner[0] - _UM_TOLERANCE
            and x + half <= inner[2] + _UM_TOLERANCE
            and y - half >= inner[1] - _UM_TOLERANCE
            and y + half <= inner[3] + _UM_TOLERANCE
        ):
            tp_problems.append(f"{pad['test_point']} leaves the carrier outline")
            break
    row_counts = planned["row_counts"]
    tp_detail = (
        f"{count} test point(s) in {len(row_counts)} row(s) "
        f"({', '.join(f'{value}' for value in row_counts)}) at {rule.pitch_um:g} um pitch: "
        f"{rule.test_pad_um:g} x {rule.test_pad_um:g} um pads, "
        f"{rule.pitch_um - rule.test_pad_um:g} um gap, all inside the "
        f"{(carrier_box[2] - carrier_box[0]) / 1000:.3f} x "
        f"{(carrier_box[3] - carrier_box[1]) / 1000:.3f} mm carrier"
    )
    tp_check = _check("test_points", not tp_problems, "; ".join(tp_problems[:3]) if tp_problems else tp_detail)

    # -- leaders: one line per pad, from die footprint centre to its test point --------
    leader_shapes = [polygon for polygon in metal_shapes if polygon not in tp_rectangles]
    leader_problems: list[str] = []
    if len(leader_shapes) != count:
        leader_problems.append(
            f"{len(leader_shapes)} leader(s) drawn for {count} pad(s)"
        )
    drawn_keys = [
        tuple(sorted((round(x, 3), round(y, 3)) for x, y in polygon.points))
        for polygon in leader_shapes
    ]
    for pad in pads:
        start = (pad["die_pad_um"][0], pad["die_pad_um"][1])
        end = (pad["test_point_um"][0], pad["test_point_um"][1])
        expected = _stroke(start, end, rule.trace_um)
        wanted = tuple(sorted((round(x, 3), round(y, 3)) for x, y in expected.points))
        if wanted not in drawn_keys:
            leader_problems.append(
                f"{pad['pad']} ({pad['test_point']}): no drawn leader from its die pad to "
                "its test point"
            )
    crossings = 0
    for i in range(count):
        first = (
            (pads[i]["die_pad_um"][0], pads[i]["die_pad_um"][1]),
            (pads[i]["test_point_um"][0], pads[i]["test_point_um"][1]),
        )
        for j in range(i + 1, count):
            second = (
                (pads[j]["die_pad_um"][0], pads[j]["die_pad_um"][1]),
                (pads[j]["test_point_um"][0], pads[j]["test_point_um"][1]),
            )
            if _segments_cross(first, second):
                crossings += 1
    leader_detail = (
        f"{count} leader(s), one per pad, each from its die pad centre to its test point; "
        f"{crossings} crossing(s) in plan view (needle map: a crossing is a line over a "
        "line, not a short)"
    )
    leader_check = _check("leaders", not leader_problems, "; ".join(leader_problems[:3]) if leader_problems else leader_detail)

    # -- layers: own layers only, none a design layer, none the reserved layer --------
    if layer_map is None:
        try:
            layer_map = load_map()
        except SubmissionError as exc:
            raise BenchCarrierError(f"layer map unreadable: {exc}") from exc
    own = set(card.layers.values())
    drawn = set(drawn_by_layer)
    stray = sorted(drawn - own)
    missing = sorted(own - drawn)
    design_layers = set(layer_map.layers)
    reserved_used = sorted(drawn & {RESERVED_LAYER})
    design_used = sorted(drawn & design_layers)
    if reserved_used:
        layer_detail = f"the drawing uses the reserved layer(s) {reserved_used}"
    elif design_used:
        layer_detail = f"the drawing uses design layer(s) {design_used}"
    elif stray:
        layer_detail = f"the drawing uses layer(s) that are not the card's: {stray}"
    elif missing:
        layer_detail = f"the drawing draws nothing on layer(s) {missing}"
    else:
        layer_detail = (
            ", ".join(
                f"{name} {layer}/{datatype}" for name, (layer, datatype) in card.layers.items()
            )
            + "; none is a design layer or the reserved 0/0"
        )
    layers_check = _check(
        "layers",
        not stray and not missing and not reserved_used and not design_used,
        layer_detail,
    )

    # -- outline: closed border, die inside it, every shape inside it ------------------
    outline_problems: list[str] = []
    outline_shapes = drawn_by_layer.get(outline_layer, [])
    if len(outline_shapes) != 4:
        outline_problems.append(
            f"{len(outline_shapes)} outline shape(s) drawn, a closed border is four rectangles"
        )
    if outline_shapes:
        boxes = [polygon.bounding_box() for polygon in outline_shapes]
        outer = (
            min(box[0][0] for box in boxes),
            min(box[0][1] for box in boxes),
            max(box[1][0] for box in boxes),
            max(box[1][1] for box in boxes),
        )
        for got, wanted in zip(outer, carrier_box):
            if abs(got - wanted) > _UM_TOLERANCE:
                outline_problems.append(
                    f"outline box {[round(v, 3) for v in outer]} is not the planned "
                    f"{[round(v, 3) for v in carrier_box]}"
                )
                break
        border_area = sum(polygon.area() for polygon in outline_shapes)
        wanted_area = (carrier_box[2] - carrier_box[0]) * (carrier_box[3] - carrier_box[1]) - (
            inner[2] - inner[0]
        ) * (inner[3] - inner[1])
        if abs(border_area - wanted_area) > 1.0:
            outline_problems.append(
                f"outline area {border_area:.1f} um^2, a closed {rule.outline_um:g} um border "
                f"is {wanted_area:.1f} um^2"
            )
    die = planned["die_um"]
    if not (
        die[0] >= inner[0] - _UM_TOLERANCE
        and die[1] >= inner[1] - _UM_TOLERANCE
        and die[2] <= inner[2] + _UM_TOLERANCE
        and die[3] <= inner[3] + _UM_TOLERANCE
    ):
        outline_problems.append("the die leaves the carrier outline")
    for polygon in shapes:
        if (int(polygon.layer), int(polygon.datatype)) == outline_layer:
            continue
        box = polygon.bounding_box()
        if not (
            box[0][0] >= inner[0] - _UM_TOLERANCE
            and box[0][1] >= inner[1] - _UM_TOLERANCE
            and box[1][0] <= inner[2] + _UM_TOLERANCE
            and box[1][1] <= inner[3] + _UM_TOLERANCE
        ):
            outline_problems.append("a drawn shape leaves the carrier outline")
            break
    for pad in pads:
        x, y = pad["test_point_um"]
        half = 0.5 * rule.test_pad_um
        if not (
            x + half <= die[0]
            or x - half >= die[2]
            or y + half <= die[1]
            or y - half >= die[3]
        ):
            outline_problems.append(f"{pad['test_point']} sits over the die")
            break
    die_w = (die[2] - die[0]) / 1000.0
    die_h = (die[3] - die[1]) / 1000.0
    car_w = (carrier_box[2] - carrier_box[0]) / 1000.0
    car_h = (carrier_box[3] - carrier_box[1]) / 1000.0
    outline_detail = (
        f"closed {rule.outline_um:g} um border around the {car_w:.3f} x {car_h:.3f} mm "
        f"carrier; die {die_w:.3f} x {die_h:.3f} mm inside it, {rule.margin_um / 1000:.3f} mm "
        "margin; all pads, test points and leaders inside the border"
    )
    outline_check = _check(
        "outline", not outline_problems, "; ".join(outline_problems[:3]) if outline_problems else outline_detail
    )

    checks = [pad_check, tp_check, leader_check, layers_check, outline_check]
    failures = [check for check in checks if not check["passes"]]
    return {
        "bench_gds": str(gds_path),
        "preview_svg": str(preview_svg) if preview_svg is not None else None,
        "card": card.name,
        "status": card.status,
        "source": card.source,
        "die_um": planned["die_um"],
        "carrier_um": planned["carrier_um"],
        "fanout": {
            "test_pad_um": rule.test_pad_um,
            "pitch_um": rule.pitch_um,
            "die_pad_um": rule.die_pad_um,
            "trace_um": rule.trace_um,
            "row_gap_um": rule.row_gap_um,
            "margin_um": rule.margin_um,
            "outline_um": rule.outline_um,
            "rows": rule.rows,
        },
        "counts": {
            "terminals": count,
            "rf": counts.get("rf", 0),
            "thermal": counts.get("thermal", 0),
            "detector": counts.get("detector", 0),
            "test_points": count,
            "rows": len(row_counts),
            "row_counts": row_counts,
            "leader_crossings": crossings,
        },
        "pad_map": pads,
        "test_points": [
            {
                "name": pad["test_point"],
                "centre_um": pad["test_point_um"],
                "row": pad["row"],
                "row_name": pad["row_name"],
                "column": pad["column"],
                "pad": pad["pad"],
                "net": pad["net"],
            }
            for pad in pads
        ],
        "layers": {name: list(gds) for name, gds in card.layers.items()},
        "checks": checks,
        "failures": failures,
        "passes": not failures,
    }


@dataclass(frozen=True)
class BenchCarrierResult:
    """The report and the two files it was written from and to."""

    report: dict[str, Any]
    gds_path: Path
    report_path: Path


def _write(payload: dict[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    return target


def run(
    cfg: AcceleratorConfig,
    card_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
    map_path: str | Path | None = None,
) -> BenchCarrierResult:
    """Draw the fan-out for this build's manifest and check it, writing both files."""
    card = load_card(card_path)
    manifest = Path(manifest_path) if manifest_path is not None else cfg.path("layout")
    die, terminals = load_manifest(manifest)
    try:
        layer_map = load_map(map_path)
    except SubmissionError as exc:
        raise BenchCarrierError(f"layer map unreadable: {exc}") from exc
    planned = plan(card, die, terminals)
    gds = build(card, planned, cfg.path("bench_gds"))
    svg = preview(card, planned, cfg.path("bench_svg"))
    payload = report(card, planned, gds, layer_map, preview_svg=svg)
    return BenchCarrierResult(
        report=payload,
        gds_path=gds,
        report_path=_write(payload, cfg.path("bench_carrier")),
    )


def summarize(payload: dict[str, Any]) -> str:
    """One line for the CLI: what the drawing holds and what the checks said."""
    counts = payload["counts"]
    verdict = "PASS" if payload["passes"] else "FAIL"
    return (
        f"{verdict} bench carrier ({payload['status']}): {counts['test_points']} test point(s) "
        f"for {counts['terminals']} pad(s) ({counts['rf']} RF, {counts['thermal']} heater, "
        f"{counts['detector']} detector), {len(payload['failures'])} failed check(s)"
    )
