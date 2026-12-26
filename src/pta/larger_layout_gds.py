"""Read the larger-bank GDS back and measure the placed cells and LO fan-out routes.

The drawing report must describe the file on disk, not the placement table used to write
it. This module reads the GDS with ``gdstk``, checks each top-level cell reference against
its planned origin and transform, extracts each fan-out route centreline from its drawn
``sin_core`` polygon, and measures endpoints, lane order, crossings, bend radius and
clearance from those drawn shapes. It also measures the LO feedthrough route polygon
for endpoints, bend radius, length and envelope clearance. Port counts and positions come
from the placed MZM, hybrid and feedthrough references in the same GDS.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import gdstk
import numpy as np
from scipy.interpolate import UnivariateSpline
from scipy.spatial import cKDTree

from . import blocks, drc
from .config import AcceleratorConfig

TOP_CELL = "PTA_LARGER_BANK"
_UM_TOLERANCE = 1e-3
_ENDPOINT_TOLERANCE_UM = 0.05
_SLICE_SAMPLES = 401
_ROUTE_SAMPLES = 65
_SPLINE_SIGMA_UM = 0.05


def _angle_close(actual: float, expected: float, tolerance: float = 1e-6) -> bool:
    delta = (actual - expected + 180.0) % 360.0 - 180.0
    return abs(delta) <= tolerance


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


def _polyline_crossings(routes: list[dict[str, Any]]) -> list[list[str]]:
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
    """Minimum centreline distance between routes next to each other in lane order."""
    best = math.inf
    for first, second in zip(routes, routes[1:]):
        first_points = first.get("dense_um", first["points_um"])
        second_points = second.get("dense_um", second["points_um"])
        a = np.asarray(first_points, dtype=float)
        b = np.asarray(second_points, dtype=float)
        if len(a) < 2 or len(b) < 2:
            continue
        tree = cKDTree(b)
        distances, nearest = tree.query(a, k=1)
        candidates = np.argsort(np.asarray(distances))[:32]
        for first_index in candidates:
            second_index = int(nearest[first_index])
            for first_segment in range(
                max(0, int(first_index) - 1), min(len(a) - 2, int(first_index)) + 1
            ):
                for second_segment in range(
                    max(0, second_index - 1), min(len(b) - 2, second_index) + 1
                ):
                    distance = _segment_distance(
                        list(a[first_segment]),
                        list(a[first_segment + 1]),
                        list(b[second_segment]),
                        list(b[second_segment + 1]),
                    )
                    if distance < best:
                        best = distance
    return float(best)


def _segment_enters_box(
    a: list[float], b: list[float], box: list[float], eps: float = 1e-6
) -> bool:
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


def _resample_polyline(points: list[list[float]], count: int = _ROUTE_SAMPLES) -> list[list[float]]:
    array = np.asarray(points, dtype=float)
    segment = np.hypot(np.diff(array[:, 0]), np.diff(array[:, 1]))
    cumulative = np.concatenate(([0.0], np.cumsum(segment)))
    total = float(cumulative[-1])
    if total <= 0.0:
        return [list(map(float, array[0]))] * count
    targets = np.linspace(0.0, total, count)
    x = np.interp(targets, cumulative, array[:, 0])
    y = np.interp(targets, cumulative, array[:, 1])
    return [[float(xi), float(yi)] for xi, yi in zip(x, y)]


def _read_gds(gds_path: str | Path) -> dict[str, Any]:
    target = Path(gds_path)
    if not target.is_file():
        raise ValueError(f"larger bank GDS not found: {target}")
    try:
        library = gdstk.read_gds(str(target))
    except Exception as exc:  # pragma: no cover - gdstk error type depends on version
        raise ValueError(f"larger bank GDS {target} cannot be read: {exc}") from exc
    cells = {cell.name: cell for cell in library.cells}
    if TOP_CELL not in cells:
        raise ValueError(
            f"larger bank GDS {target} has no {TOP_CELL!r} top cell; cells are "
            f"{sorted(cells)}"
        )
    top = cells[TOP_CELL]
    references = [
        {
            "cell_name": ref.cell_name,
            "origin": [float(ref.origin[0]), float(ref.origin[1])],
            "rotation": float(ref.rotation),
            "x_reflection": bool(ref.x_reflection),
            "magnification": float(ref.magnification),
        }
        for ref in top.references
    ]
    referenced = sorted({record["cell_name"] for record in references})
    empty = sorted(
        name
        for name in referenced
        if name in cells and not cells[name].get_polygons(depth=0)
    )
    polygons = top.get_polygons()
    if not polygons:
        return {
            "cell_names": referenced,
            "library_cell_count": len(cells),
            "empty_cells": empty,
            "polygon_count": 0,
            "used_layers": [],
            "bounds_um": None,
            "references": references,
            "top": top,
            "cells": cells,
        }
    xs: list[float] = []
    ys: list[float] = []
    used_layers: set[tuple[int, int]] = set()
    for polygon in polygons:
        points = polygon.points
        xs.extend(float(v) for v in points[:, 0])
        ys.extend(float(v) for v in points[:, 1])
        used_layers.add((int(polygon.layer), int(polygon.datatype)))
    return {
        "cell_names": referenced,
        "library_cell_count": len(cells),
        "empty_cells": empty,
        "polygon_count": len(polygons),
        "used_layers": sorted(used_layers),
        "bounds_um": [min(xs), min(ys), max(xs), max(ys)],
        "references": references,
        "top": top,
        "cells": cells,
    }


def _ref_point(record: dict[str, Any], local: list[float] | tuple[float, float]) -> list[float]:
    x = float(local[0])
    y = float(local[1])
    if record["x_reflection"]:
        y = -y
    angle = math.radians(float(record["rotation"]))
    c, s = math.cos(angle), math.sin(angle)
    xr = x * c - y * s
    yr = x * s + y * c
    magnification = float(record["magnification"])
    return [
        float(record["origin"][0]) + magnification * xr,
        float(record["origin"][1]) + magnification * yr,
    ]


def _ref_direction(record: dict[str, Any], local_degrees: float) -> float:
    angle = -local_degrees if record["x_reflection"] else local_degrees
    angle += float(record["rotation"])
    return angle % 360.0


def _identity_problem(name: str, record: dict[str, Any]) -> str | None:
    if (
        not _angle_close(float(record["rotation"]) % 360.0, 0.0)
        or record["x_reflection"]
        or abs(float(record["magnification"]) - 1.0) > 1e-9
    ):
        return f"{name} has a rotation, reflection or scale transform"
    return None


def _reference_problem(
    records_by_name: dict[str, list[dict[str, Any]]],
    name: str,
    expected_origin: list[float],
) -> str | None:
    records = records_by_name.get(name, [])
    if not records:
        return f"GDS has no reference to {name}"
    if len(records) > 1:
        return f"GDS places {name} {len(records)} times"
    record = records[0]
    transform = _identity_problem(name, record)
    if transform is not None:
        return transform
    if any(
        abs(float(record["origin"][axis]) - float(expected_origin[axis])) > _UM_TOLERANCE
        for axis in range(2)
    ):
        return (
            f"{name} is placed at ({float(record['origin'][0]):.2f}, "
            f"{float(record['origin'][1]):.2f}) um, expected "
            f"({float(expected_origin[0]):.2f}, {float(expected_origin[1]):.2f}) um"
        )
    return None


def _route_from_polygons(
    polygons: list[gdstk.Polygon],
) -> tuple[dict[str, Any] | None, str | None]:
    """Recover endpoints, centreline, length, width and bend radius from route polygons.

    A GDS writer may fracture one drawn strip into several abutting polygons. The
    outer cap points and the minimum/maximum crossings at each vertical slice describe
    the strip boundary whether it is one polygon or a set of abutting pieces.
    """
    blocks_of_points = [
        np.asarray(polygon.points, dtype=float)
        for polygon in polygons
        if len(polygon.points) >= 3
    ]
    if not blocks_of_points:
        return None, "has no polygon vertices"
    points = np.vstack(blocks_of_points)
    if len(points) < 4:
        return None, "has fewer than 4 polygon vertices"
    x_min = float(points[:, 0].min())
    x_max = float(points[:, 0].max())
    if x_max - x_min <= 1e-6:
        return None, "has no horizontal run"
    cap_start = points[np.abs(points[:, 0] - x_min) <= 1e-4, 1]
    cap_end = points[np.abs(points[:, 0] - x_max) <= 1e-4, 1]
    if len(cap_start) < 2 or len(cap_end) < 2:
        return None, "does not have two full end caps"
    start_y = float(np.mean([cap_start.min(), cap_start.max()]))
    end_y = float(np.mean([cap_end.min(), cap_end.max()]))
    width_start = float(cap_start.max() - cap_start.min())
    width_end = float(cap_end.max() - cap_end.min())
    if width_start <= 0.0 or width_end <= 0.0:
        return None, "has a zero-width end cap"

    xs = np.linspace(x_min, x_max, _SLICE_SAMPLES)[1:-1]
    starts = np.vstack(blocks_of_points)
    ends = np.vstack([np.roll(block, -1, axis=0) for block in blocks_of_points])
    x1 = starts[:, 0]
    y1 = starts[:, 1]
    x2 = ends[:, 0]
    y2 = ends[:, 1]
    keep = x1 != x2
    x1, y1, x2, y2 = x1[keep], y1[keep], x2[keep], y2[keep]
    t = (xs[:, None] - x1[None, :]) / (x2 - x1)[None, :]
    hit = (t >= 0.0) & (t <= 1.0)
    y_hit = y1[None, :] + t * (y2 - y1)[None, :]
    counts = hit.sum(axis=1)
    if np.any(counts < 2):
        return None, "does not give two boundary crossings at every vertical slice"
    y_low = np.where(hit, y_hit, np.inf).min(axis=1)
    y_high = np.where(hit, y_hit, -np.inf).max(axis=1)
    y_center = 0.5 * (y_low + y_high)
    x = np.concatenate(([x_min], xs, [x_max]))
    y = np.concatenate(([start_y], y_center, [end_y]))
    dense = np.column_stack((x, y))
    arc = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))))
    total_length = float(arc[-1])
    if total_length <= 0.0:
        return None, "has zero centreline length"
    try:
        # The width strip's vertical slice midpoint gives y(x) at uniform x spacing.
        # Fit y(x) with a light smoothing spline; this is better conditioned than a
        # parametric fit when the route is steep and curvature changes near the ends.
        spline = UnivariateSpline(x, y, k=3, s=len(x) * _SPLINE_SIGMA_UM**2)
        x_fine = np.linspace(float(x_min), float(x_max), 4001)
        endpoint_start = start_y - float(spline(float(x_min)))
        endpoint_end = end_y - float(spline(float(x_max)))
        correction_slope = (endpoint_end - endpoint_start) / (x_max - x_min)
        slope = spline(x_fine, 1) + correction_slope
        second = spline(x_fine, 2)
        curvature = np.abs(second) / np.maximum(1.0 + slope * slope, 1e-30) ** 1.5
        peak = float(np.max(curvature))
        min_radius = None if peak <= 1e-12 else 1.0 / peak
    except Exception as exc:  # pragma: no cover - spline failure on a broken polygon
        return None, f"centreline fit failed: {exc}"
    dense_list = [[float(a), float(b)] for a, b in dense]
    return (
        {
            "start_um": [x_min, start_y],
            "end_um": [x_max, end_y],
            "dx_um": x_max - x_min,
            "dy_um": end_y - start_y,
            "length_um": total_length,
            "drawn_width_um": max(width_start, width_end),
            "min_bend_radius_um": min_radius,
            "points_um": _resample_polyline(dense_list, _ROUTE_SAMPLES),
            "dense_um": dense_list,
        },
        None,
    )


def _polygon_set_clearance(
    first: list[gdstk.Polygon], second: list[gdstk.Polygon]
) -> float | None:
    if not first or not second:
        return None
    distance, _ = drc._indexed_polygon_distance(
        drc._distance_index(first), drc._distance_index(second)
    )
    distance = float(distance)
    return None if math.isinf(distance) else distance


def _polygon_sets_overlap(
    first: list[gdstk.Polygon], second: list[gdstk.Polygon]
) -> bool:
    if not first or not second:
        return False
    try:
        overlap = gdstk.boolean(first, second, "and", precision=0.001)
    except Exception:  # pragma: no cover - gdstk error type depends on version
        return False
    return any(float(polygon.area()) > 1e-6 for polygon in overlap)


def _feed_route_from_polygons(
    polygons: list[gdstk.Polygon],
) -> tuple[dict[str, Any] | None, str | None]:
    """Measure the L-shaped LO feedthrough route from its drawn strip polygons.

    The route drops vertically from the top edge, turns through a quarter-circle bend
    and runs horizontally into the splitter input. The drawn strip may be fractured by
    a GDS writer, so the pieces are merged first. The cap centres give the endpoints;
    the straight wall extents give the bend tangents and bend radius.
    """
    try:
        merged = gdstk.boolean(polygons, [], "or", precision=0.001)
    except Exception as exc:  # pragma: no cover - gdstk error type depends on version
        return None, f"polygon merge failed: {exc}"
    if not merged:
        return None, "has no polygon area"
    if len(merged) != 1:
        return None, f"gives {len(merged)} separate polygon pieces, expected 1"
    points = np.asarray(merged[0].points, dtype=float)
    if len(points) < 8:
        return None, "has too few polygon vertices"
    x_min = float(points[:, 0].min())
    x_max = float(points[:, 0].max())
    y_min = float(points[:, 1].min())
    y_max = float(points[:, 1].max())
    if x_max - x_min <= 1e-6 or y_max - y_min <= 1e-6:
        return None, "has no route extent"

    tol = 1e-4
    top_cap = points[np.abs(points[:, 1] - y_max) <= tol]
    end_cap = points[np.abs(points[:, 0] - x_max) <= tol]
    if len(top_cap) < 2 or len(end_cap) < 2:
        return None, "does not have two full end caps"
    start_x = 0.5 * (float(top_cap[:, 0].min()) + float(top_cap[:, 0].max()))
    width_start = float(top_cap[:, 0].max() - top_cap[:, 0].min())
    end_y = 0.5 * (float(end_cap[:, 1].min()) + float(end_cap[:, 1].max()))
    width_end = float(end_cap[:, 1].max() - end_cap[:, 1].min())
    if width_start <= 0.0 or width_end <= 0.0:
        return None, "has a zero-width end cap"

    starts = points
    ends = np.roll(points, -1, axis=0)
    dx = ends[:, 0] - starts[:, 0]
    dy = ends[:, 1] - starts[:, 1]
    vertical_mask = (np.abs(dx) <= tol) & (np.abs(dy) > 2.0)
    horizontal_mask = (np.abs(dy) <= tol) & (np.abs(dx) > 2.0)
    x_v: float | None = None
    width_wall: float | None = None
    y_tangent_v: float | None = None
    x_tangent_h: float | None = None
    y_h: float | None = None
    if bool(np.any(vertical_mask)):
        vx_starts = starts[vertical_mask, 0]
        vx_ends = ends[vertical_mask, 0]
        left = float(min(vx_starts.min(), vx_ends.min()))
        right = float(max(vx_starts.max(), vx_ends.max()))
        if right - left > 1e-6:
            x_v = 0.5 * (left + right)
            width_wall = right - left
            lower = np.minimum(
                starts[vertical_mask, 1], ends[vertical_mask, 1]
            )
            y_tangent_v = float(lower.min())
    if bool(np.any(horizontal_mask)):
        hy_starts = starts[horizontal_mask, 1]
        hy_ends = ends[horizontal_mask, 1]
        bottom = float(min(hy_starts.min(), hy_ends.min()))
        top = float(max(hy_starts.max(), hy_ends.max()))
        if top - bottom > 1e-6:
            y_h = 0.5 * (bottom + top)
            hx_starts = starts[horizontal_mask, 0]
            hx_ends = ends[horizontal_mask, 0]
            x_tangent_h = float(min(hx_starts.min(), hx_ends.min()))

    if width_wall is None:
        width_wall = 0.5 * (width_start + width_end)
    if x_v is None:
        x_v = start_x
    if y_h is None:
        y_h = end_y
    if y_tangent_v is None:
        half = 0.5 * width_wall
        wall_mask = (
            (np.abs(points[:, 0] - (x_v - half)) <= tol)
            | (np.abs(points[:, 0] - (x_v + half)) <= tol)
        )
        candidates = points[wall_mask, 1]
        candidates = candidates[candidates > y_h + half]
        if len(candidates):
            y_tangent_v = float(candidates.min())
    if x_tangent_h is None:
        half = 0.5 * width_wall
        wall_mask = (
            (np.abs(points[:, 1] - (y_h - half)) <= tol)
            | (np.abs(points[:, 1] - (y_h + half)) <= tol)
        )
        candidates = points[wall_mask, 0]
        candidates = candidates[candidates > x_v + half]
        if len(candidates):
            x_tangent_h = float(candidates.min())

    rx = (
        float(x_tangent_h) - float(x_v)
        if x_tangent_h is not None
        else None
    )
    ry = (
        float(y_tangent_v) - float(y_h)
        if y_tangent_v is not None
        else None
    )
    radii = [value for value in (rx, ry) if value is not None and value > 0.0]
    if not radii:
        return None, "does not give a positive bend radius"
    bend_radius = min(radii)
    if rx is None or rx <= 0.0:
        rx = bend_radius
    if ry is None or ry <= 0.0:
        ry = bend_radius
    bend_tol = max(0.05, width_wall)
    if abs(start_x - x_v) > bend_tol:
        return None, "start cap is not on the vertical leg"
    if abs(end_y - y_h) > bend_tol:
        return None, "end cap is not on the horizontal leg"
    if y_max < y_h + ry - 1e-6 or x_max < x_v + rx - 1e-6:
        return None, "has bend tangents outside the polygon extent"

    x_tangent = x_v + rx
    y_tangent = y_h + ry
    centerline: list[list[float]] = [[float(start_x), float(y_max)]]
    if y_max - y_tangent > 1e-9:
        centerline.append([float(x_v), float(y_tangent)])
    for angle in np.linspace(math.pi, 1.5 * math.pi, 33):
        point = [
            float(x_tangent + rx * math.cos(angle)),
            float(y_tangent + ry * math.sin(angle)),
        ]
        if centerline and math.hypot(
            point[0] - centerline[-1][0], point[1] - centerline[-1][1]
        ) <= 1e-12:
            continue
        centerline.append(point)
    if math.hypot(
        float(x_max) - centerline[-1][0], float(end_y) - centerline[-1][1]
    ) > 1e-12:
        centerline.append([float(x_max), float(end_y)])
    else:
        centerline[-1] = [float(x_max), float(end_y)]
    length_um = 0.0
    for first, second in zip(centerline, centerline[1:]):
        length_um += math.hypot(second[0] - first[0], second[1] - first[1])
    start = [float(start_x), float(y_max)]
    end = [float(x_max), float(end_y)]
    return (
        {
            "start_um": start,
            "end_um": end,
            "dx_um": float(end[0] - start[0]),
            "dy_um": float(end[1] - start[1]),
            "length_um": float(length_um),
            "bend_radius_um": float(bend_radius),
            "drawn_width_um": float(0.5 * (width_start + width_end)),
            "vertical_tangent_y_um": float(y_tangent),
            "horizontal_tangent_x_um": float(x_tangent),
            "polygon_bounds_um": [x_min, y_min, x_max, y_max],
            "points_um": centerline,
        },
        None,
    )


def _expected_placement_map(
    scaled_cfg: AcceleratorConfig, planned: dict[str, Any]
) -> tuple[dict[str, list[float]], list[str], list[str], list[str]]:
    fp = planned["floorplan"]
    lane_y = planned["lane_y_um"]
    line_pitch = float(planned["line_pitch_um"])
    n, k = scaled_cfg.N, scaled_cfg.K
    splitter_plan = planned["splitter"]
    placements: dict[str, list[float]] = {}
    bank_names: list[str] = []
    splitter_names: list[str] = []
    fanout_names: list[str] = []

    def put(name: str, origin: list[float]) -> None:
        placements[name] = [float(origin[0]), float(origin[1])]

    put("CORE_SITE_PLACEHOLDER", [fp["core_center_x"], 0.0])
    bank_names.append("CORE_SITE_PLACEHOLDER")
    for lane in range(n):
        y = float(lane_y[lane])
        mux_name = f"WDM_MUX_L{lane}"
        put(mux_name, [fp["mux_x"], y])
        bank_names.append(mux_name)
        hybrid_name = f"HOMODYNE_HYBRID_L{lane}"
        put(hybrid_name, [fp["hybrid_x"], y])
        bank_names.append(hybrid_name)
        for line in range(k):
            mzm_y = y - (line - (k - 1) / 2.0) * line_pitch
            mzm_name = f"MZM_L{lane}_C{line}"
            put(mzm_name, [fp["mzm_x"], mzm_y])
            bank_names.append(mzm_name)
            route_name = f"ROUTE_MZM_L{lane}_C{line}"
            put(route_name, [fp["mzm_x"] + fp["mzm_length"], mzm_y])
            bank_names.append(route_name)
    splitter_name = str(splitter_plan["name"])
    put(splitter_name, [splitter_plan["x_um"], 0.0])
    splitter_names.append(splitter_name)
    feed_name = str(splitter_plan["feed_route"]["name"])
    put(feed_name, planned["splitter"]["feed_route"]["start_um"])
    splitter_names.append(feed_name)
    for route in planned["fanout"]["routes"]:
        name = str(route["name"])
        put(name, route["start_um"])
        fanout_names.append(name)
    return placements, bank_names, splitter_names, fanout_names


def _expected_port_centres(
    scaled_cfg: AcceleratorConfig, planned: dict[str, Any]
) -> dict[str, list[float]]:
    fp = planned["floorplan"]
    n, k = scaled_cfg.N, scaled_cfg.K
    ports: dict[str, list[float]] = {}
    for lane in range(n):
        y = float(planned["lane_y_um"][lane])
        for line in range(k):
            mzm_y = y - (line - (k - 1) / 2.0) * float(planned["line_pitch_um"])
            ports[f"COMB_SIG_IN_{lane}_{line}"] = [float(fp["mzm_x"]), mzm_y]
        for sign, label in ((1.0, "POS"), (-1.0, "NEG")):
            ports[f"PD_{label}_{lane}"] = [
                float(fp["hybrid_x"]) + blocks.HYBRID_HALF_LENGTH,
                y + sign * 0.5 * blocks.HYBRID_PORT_PITCH,
            ]
    feed = planned["splitter"]["feed_route"]
    ports["LO_FEED_IN"] = [float(feed["start_um"][0]), float(feed["start_um"][1])]
    return ports


def inspect_gds(
    gds_path: str | Path,
    scaled_cfg: AcceleratorConfig,
    planned: dict[str, Any],
    card: Any,
) -> dict[str, Any]:
    """Measure the placed cells, fan-out routes and ports in the written GDS."""
    gds = _read_gds(gds_path)
    top = gds["top"]
    cell_names = set(gds["cell_names"])
    references = gds["references"]
    records_by_name: dict[str, list[dict[str, Any]]] = {}
    for record in references:
        records_by_name.setdefault(record["cell_name"], []).append(record)
    ref_objects_by_name: dict[str, list[Any]] = {}
    for reference in top.references:
        ref_objects_by_name.setdefault(reference.cell_name, []).append(reference)

    n, k = scaled_cfg.N, scaled_cfg.K
    fp = planned["floorplan"]
    env = planned["envelope"]
    envelope_box = [env["x_min"], env["y_min"], env["x_max"], env["y_max"]]
    placements, bank_names, splitter_names, fanout_names = _expected_placement_map(
        scaled_cfg, planned
    )
    expected_all = set(placements)
    missing_cells = [name for name in sorted(placements) if name not in cell_names]
    empty_cells = [name for name in sorted(placements) if name in set(gds["empty_cells"])]
    unexpected = sorted(set(records_by_name) - expected_all)

    placement_problems: dict[str, list[str]] = {
        "bank": [],
        "splitter": [],
        "fanout": [],
    }
    for category, names in (
        ("bank", bank_names),
        ("splitter", splitter_names),
        ("fanout", fanout_names),
    ):
        for name in names:
            problem = _reference_problem(records_by_name, name, placements[name])
            if problem is not None:
                placement_problems[category].append(problem)
    if unexpected:
        placement_problems["bank"].append(
            "GDS has unexpected reference(s): " + ", ".join(unexpected[:3])
        )

    # -- bank placements --------------------------------------------------------------
    bank_missing = [name for name in missing_cells if name in set(bank_names)]
    bank_empty = [name for name in empty_cells if name in set(bank_names)]
    gds_lane_y: list[float | None] = []
    for lane in range(n):
        name = f"HOMODYNE_HYBRID_L{lane}"
        records = records_by_name.get(name, [])
        gds_lane_y.append(
            float(records[0]["origin"][1]) if len(records) == 1 else None
        )
    bank_problems: list[str] = []
    if bank_missing:
        bank_problems.append(
            f"GDS is missing {len(bank_missing)} bank cell(s), starting with "
            f"{bank_missing[0]}"
        )
    if bank_empty:
        bank_problems.append(
            f"GDS has {len(bank_empty)} empty bank cell(s), starting with "
            f"{bank_empty[0]}"
        )
    bank_problems.extend(placement_problems["bank"])

    core_records = records_by_name.get("CORE_SITE_PLACEHOLDER", [])
    core_origin = (
        [float(v) for v in core_records[0]["origin"]]
        if len(core_records) == 1
        else [float(fp["core_center_x"]), 0.0]
    )
    actual_core_box = [
        core_origin[0] - 0.5 * scaled_cfg.design_lx,
        core_origin[1] - 0.5 * scaled_cfg.design_ly,
        core_origin[0] + 0.5 * scaled_cfg.design_lx,
        core_origin[1] + 0.5 * scaled_cfg.design_ly,
    ]

    # -- splitter and feedthrough placements ------------------------------------------
    sin_layer = scaled_cfg.layer("sin_core")
    splitter_plan = planned["splitter"]
    splitter_name = str(splitter_plan["name"])
    feed_name = str(splitter_plan["feed_route"]["name"])
    splitter_missing = [name for name in missing_cells if name in set(splitter_names)]
    splitter_empty = [name for name in empty_cells if name in set(splitter_names)]
    splitter_records = records_by_name.get(splitter_name, [])
    feed_records = records_by_name.get(feed_name, [])
    splitter_origin = (
        [float(v) for v in splitter_records[0]["origin"]]
        if len(splitter_records) == 1
        else None
    )
    feed_origin = (
        [float(v) for v in feed_records[0]["origin"]] if len(feed_records) == 1 else None
    )
    splitter_input = (
        _ref_point(splitter_records[0], [0.0, 0.0])
        if len(splitter_records) == 1
        else [
            float(splitter_plan["input_um"][0]),
            float(splitter_plan["input_um"][1]),
        ]
    )
    splitter_slab_half = (
        (n - 1) * blocks.LO_SPLITTER_PITCH_UM + blocks.LO_SPLITTER_SLAB_MARGIN_UM
    ) / 2.0
    actual_splitter_box = (
        None
        if splitter_origin is None
        else [
            splitter_origin[0],
            splitter_origin[1] - splitter_slab_half,
            splitter_origin[0] + blocks.LO_SPLITTER_LENGTH_UM,
            splitter_origin[1] + splitter_slab_half,
        ]
    )
    hybrid_faces: list[float] = []
    for lane in range(n):
        records = records_by_name.get(f"HOMODYNE_HYBRID_L{lane}", [])
        hybrid_faces.append(
            float(records[0]["origin"][0]) - blocks.HYBRID_HALF_LENGTH
            if len(records) == 1
            else float(fp["hybrid_x"]) - blocks.HYBRID_HALF_LENGTH
        )
    splitter_problems: list[str] = []
    if splitter_missing:
        splitter_problems.append(
            f"GDS is missing {len(splitter_missing)} splitter cell(s), starting with "
            f"{splitter_missing[0]}"
        )
    if splitter_empty:
        splitter_problems.append(
            f"GDS has {len(splitter_empty)} empty splitter cell(s), starting with "
            f"{splitter_empty[0]}"
        )
    splitter_problems.extend(placement_problems["splitter"])

    feed_route: dict[str, Any] | None = None
    feed_polygons: list[gdstk.Polygon] = []
    feed_extraction_problems: list[str] = []
    feed_intrusions: list[str] = []
    feed_outside: list[str] = []
    if feed_name in cell_names and feed_name in records_by_name:
        feed_refs = ref_objects_by_name.get(feed_name, [])
        if len(feed_refs) == 1:
            feed_polygons = feed_refs[0].get_polygons(
                layer=sin_layer[0], datatype=sin_layer[1]
            )
            if not feed_polygons:
                feed_extraction_problems.append(
                    f"{feed_name} draws no sin_core polygon"
                )
            else:
                feed_metrics, feed_error = _feed_route_from_polygons(feed_polygons)
                if feed_metrics is None:
                    feed_extraction_problems.append(f"{feed_name} {feed_error}")
                else:
                    feed_route = {
                        "name": feed_name,
                        **feed_metrics,
                        "sin_core_polygons": len(feed_polygons),
                    }
                    feed_intrusions = _route_intrusions(
                        [
                            {
                                "name": feed_name,
                                "points_um": feed_metrics["points_um"],
                            }
                        ],
                        [("the core site", actual_core_box)],
                    )
                    for polygon in feed_polygons:
                        polygon_points = polygon.points
                        if (
                            polygon_points[:, 0].min() < envelope_box[0] - 1e-6
                            or polygon_points[:, 0].max() > envelope_box[2] + 1e-6
                            or polygon_points[:, 1].min() < envelope_box[1] - 1e-6
                            or polygon_points[:, 1].max() > envelope_box[3] + 1e-6
                        ):
                            feed_outside.append(
                                "LO feedthrough leaves the die envelope"
                            )
                            break

    feed_core_clearance: float | None = None
    feed_splitter_input_clearance: float | None = None
    feed_core_overlap = False
    feed_splitter_overlap = False
    feed_polygon_clearance_problems: list[str] = []
    if feed_polygons:
        core_refs = ref_objects_by_name.get("CORE_SITE_PLACEHOLDER", [])
        core_polygons: list[gdstk.Polygon] = []
        if len(core_refs) == 1:
            core_polygons = core_refs[0].get_polygons()
        if not core_polygons:
            core_polygons = [
                gdstk.rectangle(
                    (actual_core_box[0], actual_core_box[1]),
                    (actual_core_box[2], actual_core_box[3]),
                )
            ]
        feed_core_overlap = _polygon_sets_overlap(feed_polygons, core_polygons)
        feed_core_clearance = (
            0.0
            if feed_core_overlap
            else _polygon_set_clearance(feed_polygons, core_polygons)
        )
        if feed_core_overlap:
            feed_polygon_clearance_problems.append(
                "LO feedthrough polygon overlaps the core site"
            )
        elif (
            feed_core_clearance is not None
            and feed_core_clearance + 1e-9 < float(scaled_cfg.drc_min_gap)
        ):
            feed_polygon_clearance_problems.append(
                f"LO feedthrough polygon clearance to the core site "
                f"{feed_core_clearance:.2f} um is below the "
                f"{float(scaled_cfg.drc_min_gap):g} um minimum"
            )
        splitter_refs = ref_objects_by_name.get(splitter_name, [])
        splitter_polygons: list[gdstk.Polygon] = []
        if len(splitter_refs) == 1:
            splitter_polygons = splitter_refs[0].get_polygons(
                layer=sin_layer[0], datatype=sin_layer[1]
            )
        input_polygons: list[gdstk.Polygon] = []
        input_x, input_y = splitter_input
        for polygon in splitter_polygons:
            (bx0, by0), (bx1, by1) = polygon.bounding_box()
            if (
                bx0 - 1e-3 <= float(input_x) <= bx1 + 1e-3
                and by0 - 1e-3 <= float(input_y) <= by1 + 1e-3
            ):
                input_polygons.append(polygon)
        if not input_polygons:
            input_polygons = splitter_polygons
        if splitter_polygons:
            feed_splitter_overlap = _polygon_sets_overlap(
                feed_polygons, splitter_polygons
            )
        if input_polygons:
            feed_splitter_input_clearance = (
                0.0
                if feed_splitter_overlap
                else _polygon_set_clearance(feed_polygons, input_polygons)
            )
        if feed_splitter_overlap:
            feed_polygon_clearance_problems.append(
                "LO feedthrough polygon overlaps the splitter input"
            )
        elif (
            feed_splitter_input_clearance is not None
            and feed_splitter_input_clearance > _ENDPOINT_TOLERANCE_UM
        ):
            feed_polygon_clearance_problems.append(
                f"LO feedthrough polygon does not touch the splitter input "
                f"(gap {feed_splitter_input_clearance:.2f} um)"
            )

    # -- fan-out route geometry from the GDS ------------------------------------------
    expected_outputs = splitter_plan["outputs_um"]
    actual_outputs: list[list[float]] = []
    splitter_record = splitter_records[0] if len(splitter_records) == 1 else None
    for index in range(n):
        if splitter_record is not None:
            y = (index - (n - 1) / 2.0) * blocks.LO_SPLITTER_PITCH_UM
            actual_outputs.append(
                _ref_point(splitter_record, [blocks.LO_SPLITTER_LENGTH_UM, y])
            )
        else:
            actual_outputs.append(
                [float(v) for v in expected_outputs[index]]
                if index < len(expected_outputs)
                else [float(splitter_plan["x_um"]) + blocks.LO_SPLITTER_LENGTH_UM, 0.0]
            )
    actual_hybrid_inputs: list[list[float]] = []
    for lane in range(n):
        records = records_by_name.get(f"HOMODYNE_HYBRID_L{lane}", [])
        if len(records) == 1:
            actual_hybrid_inputs.append(
                _ref_point(
                    records[0],
                    [
                        -blocks.HYBRID_HALF_LENGTH,
                        -0.5 * blocks.HYBRID_PORT_PITCH,
                    ],
                )
            )
        else:
            actual_hybrid_inputs.append(
                [
                    float(fp["hybrid_x"]) - blocks.HYBRID_HALF_LENGTH,
                    float(planned["lane_y_um"][lane]) - 0.5 * blocks.HYBRID_PORT_PITCH,
                ]
            )

    route_entries: list[dict[str, Any]] = []
    internal_routes: list[dict[str, Any]] = []
    route_polygons: list[tuple[str, list[gdstk.Polygon]]] = []
    missing_routes: list[str] = []
    empty_routes: list[str] = []
    endpoint_problems: list[str] = []
    route_extraction_problems: list[str] = []
    for lane in range(n):
        name = f"ROUTE_LO_FANOUT_L{lane}"
        if name not in cell_names or name not in records_by_name:
            missing_routes.append(name)
            continue
        if name in set(gds["empty_cells"]):
            empty_routes.append(name)
            continue
        refs = ref_objects_by_name.get(name, [])
        if not refs:
            missing_routes.append(name)
            continue
        polygons = refs[0].get_polygons(layer=sin_layer[0], datatype=sin_layer[1])
        if not polygons:
            route_extraction_problems.append(
                f"{name} draws no sin_core polygon"
            )
            continue
        metrics, error = _route_from_polygons(polygons)
        if metrics is None:
            route_extraction_problems.append(f"{name} {error}")
            continue
        expected_start = actual_outputs[lane]
        expected_end = actual_hybrid_inputs[lane]
        if any(
            abs(float(metrics["start_um"][axis]) - expected_start[axis])
            > _ENDPOINT_TOLERANCE_UM
            for axis in range(2)
        ):
            endpoint_problems.append(
                f"{name} starts at ({metrics['start_um'][0]:.2f}, "
                f"{metrics['start_um'][1]:.2f}) um, not at splitter output {lane} "
                f"({expected_start[0]:.2f}, {expected_start[1]:.2f}) um"
            )
        if any(
            abs(float(metrics["end_um"][axis]) - expected_end[axis])
            > _ENDPOINT_TOLERANCE_UM
            for axis in range(2)
        ):
            endpoint_problems.append(
                f"{name} ends at ({metrics['end_um'][0]:.2f}, "
                f"{metrics['end_um'][1]:.2f}) um, not at hybrid LO_IN_{lane} "
                f"({expected_end[0]:.2f}, {expected_end[1]:.2f}) um"
            )
        entry = {
            "name": name,
            "lane": lane,
            "start_um": metrics["start_um"],
            "end_um": metrics["end_um"],
            "dx_um": metrics["dx_um"],
            "dy_um": metrics["dy_um"],
            "length_um": metrics["length_um"],
            "min_bend_radius_um": metrics["min_bend_radius_um"],
            "drawn_width_um": metrics["drawn_width_um"],
            "sin_core_polygons": len(polygons),
        }
        route_entries.append(entry)
        internal_routes.append(
            {
                **entry,
                "points_um": metrics["points_um"],
                "dense_um": metrics["dense_um"],
            }
        )
        route_polygons.append((name, polygons))

    actual_route_count = len(route_entries)
    order_ok = actual_route_count == n and all(
        float(internal_routes[i]["start_um"][1])
        < float(internal_routes[j]["start_um"][1])
        and float(internal_routes[i]["end_um"][1])
        < float(internal_routes[j]["end_um"][1])
        for i in range(actual_route_count)
        for j in range(i + 1, actual_route_count)
    )
    crossings = _polyline_crossings(internal_routes)
    min_spacing = _min_route_spacing(internal_routes)
    indexes = {
        name: drc._distance_index(polygons) for name, polygons in route_polygons
    }
    route_names = [name for name, _ in route_polygons]
    min_edge_gap: float | None = None
    clearance_pair: list[str] | None = None
    polygon_overlaps: list[list[str]] = []
    for first in range(len(route_names)):
        for second in range(first + 1, len(route_names)):
            distance, _ = drc._indexed_polygon_distance(
                indexes[route_names[first]], indexes[route_names[second]]
            )
            distance = float(distance)
            if min_edge_gap is None or distance < min_edge_gap:
                min_edge_gap = distance
                clearance_pair = [route_names[first], route_names[second]]
            if distance <= 1e-6:
                polygon_overlaps.append([route_names[first], route_names[second]])
    radii = [
        float(entry["min_bend_radius_um"])
        for entry in route_entries
        if entry["min_bend_radius_um"] is not None
    ]
    min_bend_radius = min(radii) if radii else None
    widths = [float(entry["drawn_width_um"]) for entry in route_entries]
    total_length = sum(float(entry["length_um"]) for entry in route_entries)
    max_length = max((float(entry["length_um"]) for entry in route_entries), default=0.0)
    dx_values = [float(entry["dx_um"]) for entry in route_entries]
    dx_um = max(dx_values) if dx_values else 0.0

    hybrid_boxes: list[tuple[str, list[float]]] = []
    for lane in range(n):
        records = records_by_name.get(f"HOMODYNE_HYBRID_L{lane}", [])
        origin = (
            [float(v) for v in records[0]["origin"]]
            if len(records) == 1
            else [float(fp["hybrid_x"]), float(planned["lane_y_um"][lane])]
        )
        hybrid_boxes.append(
            (
                f"HYBRID_L{lane}",
                [
                    origin[0] - blocks.HYBRID_HALF_LENGTH,
                    origin[1] - 0.5 * blocks.HYBRID_PORT_PITCH,
                    origin[0] + blocks.HYBRID_HALF_LENGTH,
                    origin[1] + 0.5 * blocks.HYBRID_PORT_PITCH,
                ],
            )
        )
    intrusions = _route_intrusions(
        internal_routes, [("the core site", actual_core_box), *hybrid_boxes]
    )
    outside: list[str] = []
    for name, polygons in route_polygons:
        for polygon in polygons:
            points = polygon.points
            if (
                points[:, 0].min() < envelope_box[0] - 1e-6
                or points[:, 0].max() > envelope_box[2] + 1e-6
                or points[:, 1].min() < envelope_box[1] - 1e-6
                or points[:, 1].max() > envelope_box[3] + 1e-6
            ):
                outside.append(f"{name} leaves the die envelope")
                break
    fanout_problems: list[str] = []
    if missing_routes:
        fanout_problems.append(
            f"GDS is missing {len(missing_routes)} fan-out route cell(s), starting with "
            f"{missing_routes[0]}"
        )
    if empty_routes:
        fanout_problems.append(
            f"GDS has {len(empty_routes)} empty fan-out route cell(s), starting with "
            f"{empty_routes[0]}"
        )
    if route_extraction_problems:
        fanout_problems.extend(route_extraction_problems[:3])
    fanout_problems.extend(placement_problems["fanout"])
    fanout_problems.extend(endpoint_problems)
    if actual_route_count != n:
        fanout_problems.append(
            f"GDS has {actual_route_count} measured fan-out route(s), expected {n}"
        )
    if not order_ok:
        fanout_problems.append("fan-out route endpoints do not keep lane order")
    if crossings:
        fanout_problems.append(
            f"fan-out has {len(crossings)} centreline crossing pair(s), starting with "
            f"{crossings[0]}"
        )
    if polygon_overlaps:
        fanout_problems.append(
            f"fan-out has {len(polygon_overlaps)} overlapping polygon pair(s), starting "
            f"with {polygon_overlaps[0]}"
        )
    if min_edge_gap is not None and min_edge_gap + 1e-9 < float(scaled_cfg.drc_min_gap):
        fanout_problems.append(
            f"minimum drawn fan-out edge gap {min_edge_gap:.2f} um is below the "
            f"{float(scaled_cfg.drc_min_gap):g} um minimum"
        )
    if (
        min_bend_radius is not None
        and min_bend_radius + 1e-9 < float(scaled_cfg.drc_min_radius)
    ):
        fanout_problems.append(
            f"minimum fan-out bend radius {min_bend_radius:.2f} um is below the "
            f"{float(scaled_cfg.drc_min_radius):g} um minimum"
        )
    fanout_problems.extend(intrusions[:3])
    fanout_problems.extend(outside[:3])

    # -- ports from the placed GDS references -----------------------------------------
    expected_ports = _expected_port_centres(scaled_cfg, planned)
    actual_ports: dict[str, dict[str, Any]] = {}
    for lane in range(n):
        for line in range(k):
            cell = f"MZM_L{lane}_C{line}"
            records = records_by_name.get(cell, [])
            if len(records) == 1:
                record = records[0]
                actual_ports[f"COMB_SIG_IN_{lane}_{line}"] = {
                    "center": _ref_point(record, [0.0, 0.0]),
                    "direction": _ref_direction(record, 0.0),
                }
        hybrid_records = records_by_name.get(f"HOMODYNE_HYBRID_L{lane}", [])
        if len(hybrid_records) == 1:
            record = hybrid_records[0]
            for sign, label in ((1.0, "POS"), (-1.0, "NEG")):
                actual_ports[f"PD_{label}_{lane}"] = {
                    "center": _ref_point(
                        record,
                        [
                            blocks.HYBRID_HALF_LENGTH,
                            sign * 0.5 * blocks.HYBRID_PORT_PITCH,
                        ],
                    ),
                    "direction": _ref_direction(record, 180.0),
                }
    if len(feed_records) == 1:
        record = feed_records[0]
        actual_ports["LO_FEED_IN"] = {
            "center": _ref_point(record, [0.0, 0.0]),
            "direction": _ref_direction(record, 270.0),
        }
    port_problems: list[str] = []
    missing_ports = sorted(set(expected_ports) - set(actual_ports))
    extra_ports = sorted(set(actual_ports) - set(expected_ports))
    if missing_ports:
        port_problems.append(
            f"layout has {len(missing_ports)} missing optical port(s), starting with "
            f"{missing_ports[0]}"
        )
    if extra_ports:
        port_problems.append(
            f"layout has {len(extra_ports)} extra optical port(s), starting with "
            f"{extra_ports[0]}"
        )
    wrong_ports: list[str] = []
    expected_directions = {
        "signal": 0.0,
        "lo": 270.0,
        "detector": 180.0,
    }
    for name in sorted(set(expected_ports) & set(actual_ports)):
        expected = expected_ports[name]
        actual = actual_ports[name]
        if any(
            abs(actual["center"][axis] - expected[axis]) > _UM_TOLERANCE
            for axis in range(2)
        ):
            wrong_ports.append(f"{name} centre")
        else:
            if name == "LO_FEED_IN":
                expected_direction = expected_directions["lo"]
            elif name.startswith("PD_"):
                expected_direction = expected_directions["detector"]
            else:
                expected_direction = expected_directions["signal"]
            if not _angle_close(actual["direction"], expected_direction):
                wrong_ports.append(f"{name} direction")
    if wrong_ports:
        port_problems.append(
            f"layout has {len(wrong_ports)} misplaced port(s), starting with {wrong_ports[0]}"
        )
    port_counts = {
        "optical_ports": len(actual_ports),
        "signal_inputs": len(
            [name for name in actual_ports if name.startswith("COMB_SIG_IN_")]
        ),
        "lo_inputs": len([name for name in actual_ports if name == "LO_FEED_IN"]),
        "detector_planes": len(
            [name for name in actual_ports if name.startswith("PD_")]
        ),
        "feedthrough_fibres": len(
            [name for name in actual_ports if name.startswith("COMB_SIG_IN_")]
        )
        + len([name for name in actual_ports if name == "LO_FEED_IN"]),
        "off_chip_lo_fibres": 0,
    }

    return {
        "cell_names": gds["cell_names"],
        "library_cell_count": gds["library_cell_count"],
        "empty_cells": gds["empty_cells"],
        "polygon_count": gds["polygon_count"],
        "used_layers": gds["used_layers"],
        "bounds_um": gds["bounds_um"],
        "references_count": len(references),
        "bank": {
            "gds_lane_y_um": gds_lane_y,
            "missing_cells": bank_missing,
            "empty_cells": bank_empty,
            "placement_problems": placement_problems["bank"],
        },
        "splitter": {
            "gds_origin_um": splitter_origin,
            "feed_origin_um": feed_origin,
            "splitter_input_um": splitter_input,
            "feed_route": feed_route,
            "feed_extraction_problems": feed_extraction_problems,
            "feed_intrusions": feed_intrusions,
            "feed_outside": feed_outside,
            "feed_core_clearance_um": feed_core_clearance,
            "feed_splitter_input_clearance_um": feed_splitter_input_clearance,
            "feed_core_overlap": feed_core_overlap,
            "feed_splitter_overlap": feed_splitter_overlap,
            "feed_polygon_clearance_problems": feed_polygon_clearance_problems,
            "feed_core_min_gap_um": float(scaled_cfg.drc_min_gap),
            "actual_box_um": actual_splitter_box,
            "actual_hybrid_face_x_um": min(hybrid_faces) if hybrid_faces else None,
            "actual_core_box_um": actual_core_box,
            "missing_cells": splitter_missing,
            "empty_cells": splitter_empty,
            "placement_problems": placement_problems["splitter"],
        },
        "fanout": {
            "routes": route_entries,
            "route_count": actual_route_count,
            "dx_um": dx_um,
            "output_order_matches_lane_order": bool(order_ok),
            "crossings": crossings,
            "crossing_count": len(crossings),
            "polygon_overlaps": polygon_overlaps,
            "overlap_count": len(polygon_overlaps),
            "min_centerline_spacing_um": min_spacing,
            "min_edge_gap_um": min_edge_gap,
            "clearance_pair": clearance_pair,
            "min_bend_radius_um": min_bend_radius,
            "total_length_um": total_length,
            "max_length_um": max_length,
            "drawn_width_range_um": [min(widths), max(widths)] if widths else None,
            "intrusions": intrusions,
            "outside_envelope": outside,
            "missing_routes": missing_routes,
            "empty_routes": empty_routes,
            "endpoint_problems": endpoint_problems,
            "extraction_problems": route_extraction_problems,
            "placement_problems": placement_problems["fanout"],
            "problems": fanout_problems,
        },
        "ports": {
            **port_counts,
            "problems": port_problems,
        },
        "splitter_problems": splitter_problems,
        "bank_problems": bank_problems,
    }
