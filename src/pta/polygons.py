"""Density-to-GDS polygon conversion with foundry DRC filtering.

The inverse-designed density map is turned into manufacturable geometry in four steps:

1. Gaussian smoothing removes sub-pixel staircase edges.
2. Morphological opening then closing removes islands and pinholes below the minimum
   feature size.
3. Contours are extracted at the 0.5 level, with holes handled as a boolean difference so
   the exported polygons carry real voids instead of filled ones.
4. Vertices are simplified to a 5 nm tolerance and clipped to the design box.

The result is a list of exterior boundaries in micrometres, ready for
:class:`photonforge.Polygon`.
"""

from __future__ import annotations

import gdstk
import numpy as np
from scipy.ndimage import binary_closing, binary_opening, gaussian_filter

from . import drc as drc_module
from .config import AcceleratorConfig

PRECISION = 1e-3  # 1 nm GDS grid


def _disk(radius_px: int) -> np.ndarray:
    y, x = np.ogrid[-radius_px : radius_px + 1, -radius_px : radius_px + 1]
    return (x * x + y * y) <= radius_px * radius_px


def clean_density(density: np.ndarray, cfg: AcceleratorConfig) -> np.ndarray:
    """Smooth and morphologically clean a density map; returns a boolean material mask."""
    smoothed = gaussian_filter(np.asarray(density, dtype=float), sigma=1.2, mode="constant")
    mask = smoothed >= 0.5

    radius_px = max(1, int(np.ceil(0.5 * cfg.drc_min_feature / cfg.dl_opt)))
    disk = _disk(radius_px)
    mask = binary_opening(mask, structure=disk)
    mask = binary_closing(mask, structure=disk)
    return mask


def _contours_to_um(
    mask: np.ndarray,
    cfg: AcceleratorConfig,
    pad_px: int,
) -> list[list[tuple[float, float]]]:
    """Extract contours of ``mask`` and map array indices to chip coordinates (um)."""
    dx = cfg.design_lx / cfg.nx
    dy = cfg.design_ly / cfg.ny
    # gdstk indexes contours as [column, row]; transpose so x runs along the design x axis.
    outlines = gdstk.contour(mask.astype(float).T, level=0.5)
    result = []
    for polygon in outlines:
        points = polygon.points.copy()
        points[:, 0] = (points[:, 0] - pad_px) * dx - cfg.design_lx / 2.0
        points[:, 1] = (points[:, 1] - pad_px) * dy - cfg.design_ly / 2.0
        result.append([(float(x), float(y)) for x, y in points])
    return result


def _to_gdstk(boundaries: list[list[tuple[float, float]]]) -> list[gdstk.Polygon]:
    return [gdstk.Polygon(points) for points in boundaries if len(points) >= 3]


def simplify_closed(points: np.ndarray, tolerance: float) -> np.ndarray:
    """Douglas-Peucker simplification of a closed polygon, implemented iteratively."""
    points = np.asarray(points, dtype=float)
    if len(points) < 5 or tolerance <= 0.0:
        return points
    keep = np.zeros(len(points), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(points) - 1)]
    while stack:
        start, end = stack.pop()
        if end <= start + 1:
            continue
        segment = points[end] - points[start]
        norm = float(np.hypot(*segment))
        if norm < 1e-12:
            distances = np.hypot(*(points[start + 1 : end] - points[start]).T)
        else:
            offsets = points[start + 1 : end] - points[start]
            distances = np.abs(segment[0] * offsets[:, 1] - segment[1] * offsets[:, 0]) / norm
        index = int(np.argmax(distances))
        if float(distances[index]) > tolerance:
            split = start + 1 + index
            keep[split] = True
            stack.extend([(start, split), (split, end)])
    kept = points[keep]
    return kept if len(kept) >= 3 else points


def _area(polygons: list[gdstk.Polygon]) -> float:
    return float(sum(polygon.area() for polygon in polygons))


def density_to_polygons(
    density: np.ndarray,
    cfg: AcceleratorConfig,
    simplify_um: float = 0.005,
) -> list[list[tuple[float, float]]]:
    """Convert a density map into DRC-filtered, hole-aware polygons in micrometres."""
    density = np.asarray(density, dtype=float)
    if density.shape != (cfg.nx, cfg.ny):
        raise ValueError(f"expected density of shape {(cfg.nx, cfg.ny)}, got {density.shape}")

    pad_px = 4
    padded = np.pad(density, pad_width=pad_px, mode="constant", constant_values=0.0)
    mask = clean_density(padded, cfg)

    material = _to_gdstk(_contours_to_um(mask, cfg, pad_px))
    voids = _to_gdstk(_contours_to_um(~mask, cfg, pad_px))
    if not material:
        return []

    merged = gdstk.boolean(material, voids, "not", precision=PRECISION) if voids else material
    box = gdstk.rectangle(
        (-cfg.design_lx / 2.0, -cfg.design_ly / 2.0),
        (cfg.design_lx / 2.0, cfg.design_ly / 2.0),
    )
    clipped = gdstk.boolean(merged, [box], "and", precision=PRECISION)

    result: list[list[tuple[float, float]]] = []
    for polygon in clipped:
        if polygon.area() <= 1e-6:
            continue
        points = simplify_closed(polygon.points, simplify_um)
        if len(points) < 3:
            continue
        result.append([(float(x), float(y)) for x, y in points])
    return result


def polygon_area(boundaries: list[list[tuple[float, float]]]) -> float:
    return _area(_to_gdstk(boundaries))


def _repair_disk(cx: float, cy: float, radius: float, vertices: int = 64) -> gdstk.Polygon:
    angles = np.linspace(0.0, 2.0 * np.pi, vertices, endpoint=False)
    points = np.column_stack((cx + radius * np.cos(angles), cy + radius * np.sin(angles)))
    return gdstk.Polygon(points)


def _freeform_defects(cfg: AcceleratorConfig, material: list[gdstk.Polygon]):
    radius_width = 0.5 * cfg.drc_freeform_um - drc_module.RESOLUTION
    _, vanished, pinched = drc_module._erode_report(material, radius_width)
    bridges = []
    if len(material) > 1:
        _, bridges = drc_module._dilate_report(material, radius_width)
    opening = drc_module.opening_report(material, 0.5 * cfg.drc_freeform_um)
    counts = {
        "width": len(vanished) + len(pinched),
        "gap": len(bridges),
        "opening": int(opening["count"]),
    }
    counts["passes"] = counts["width"] == 0 and counts["gap"] == 0 and counts["opening"] == 0
    return counts, vanished, pinched, bridges, opening


def _opening_residuals(
    material: list[gdstk.Polygon], defects: list[dict], radius: float
) -> list[gdstk.Polygon]:
    opened = drc_module.merge(drc_module._offset(drc_module._offset(material, -radius), radius))
    residual = gdstk.boolean(material, opened, "not", precision=drc_module.GRID) or []
    targets: list[gdstk.Polygon] = []
    for item in defects:
        box = item["bbox_um"]
        for polygon in residual:
            bounds = polygon.bounding_box()
            found = [bounds[0][0], bounds[0][1], bounds[1][0], bounds[1][1]]
            if np.allclose(found, box, atol=2e-4):
                targets.append(polygon)
                break
    return targets


def repair_freeform_material(
    cfg: AcceleratorConfig,
    material: list[gdstk.Polygon],
    max_rounds: int = 10,
) -> tuple[list[gdstk.Polygon], dict]:
    """Repair local freeform DRC defects with the smallest geometric edit.

    Width necks and narrow gaps get a small disk at each defect center; opening slivers
    are trimmed by subtracting only the flagged opening residual.  The loop sees the
    repair through the same morphological predicates as the core DRC check, so a core
    that needs no repair is returned unchanged.  The S-matrix is not involved here: only
    the mask geometry is edited, and the report records the counts and changed area.
    """
    merged = drc_module.merge([gdstk.Polygon(p.points) for p in material]) if material else []
    report: dict = {
        "initial": {"width": 0, "gap": 0, "opening": 0, "passes": True},
        "final": {"width": 0, "gap": 0, "opening": 0, "passes": True},
        "rounds": 0,
        "disks_added": 0,
        "residuals_trimmed": 0,
        "changed_area_um2": 0.0,
        "area_change_um2": 0.0,
        "changed_fraction": 0.0,
    }
    if not merged:
        return [], report

    base = [gdstk.Polygon(p.points) for p in merged]
    base_area = sum(polygon.area() for polygon in base)
    initial, _, _, _, _ = _freeform_defects(cfg, merged)
    report["initial"] = dict(initial)
    if initial["passes"]:
        report["final"] = dict(initial)
        return base, report

    radius_open = 0.5 * cfg.drc_freeform_um
    radius_add = radius_open + 0.006
    working = merged
    for round_index in range(max_rounds):
        stats, _, pinched, bridges, opened = _freeform_defects(cfg, working)
        if stats["passes"]:
            report["rounds"] = round_index
            break
        centers = []
        for item in pinched + bridges:
            box = item["bbox_um"]
            centers.append((0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])))
        if centers:
            working = drc_module.merge(
                list(working) + [_repair_disk(x, y, radius_add) for x, y in centers]
            )
            report["disks_added"] += len(centers)
            stats, _, pinched, bridges, opened = _freeform_defects(cfg, working)
            if stats["passes"]:
                report["rounds"] = round_index + 1
                break
        if opened["defects"]:
            targets = _opening_residuals(working, opened["defects"], radius_open)
            if targets:
                buffered = gdstk.offset(
                    targets, 0.004, join="round", tolerance=1e-4,
                    precision=drc_module.GRID, use_union=True,
                ) or []
                working = gdstk.boolean(
                    working, buffered, "not", precision=drc_module.GRID
                ) or []
                working = [p for p in working if p.area() > 1e-8]
                report["residuals_trimmed"] += len(targets)
                stats, _, pinched, bridges, opened = _freeform_defects(cfg, working)
            if opened["defects"] and not stats["passes"]:
                add_centers = []
                for item in opened["defects"]:
                    box = item["bbox_um"]
                    add_centers.append((0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])))
                if add_centers:
                    working = drc_module.merge(
                        list(working) + [_repair_disk(x, y, radius_add) for x, y in add_centers]
                    )
                    report["disks_added"] += len(add_centers)
        report["rounds"] = round_index + 1

    final, _, _, _, _ = _freeform_defects(cfg, working)
    report["final"] = dict(final)
    if not final["passes"]:
        raise RuntimeError(
            "local core mask repair did not converge: "
            f"width {final['width']}, gap {final['gap']}, opening {final['opening']}"
        )
    repaired = [gdstk.Polygon(p.points) for p in working]
    area = sum(polygon.area() for polygon in repaired)
    changed = gdstk.boolean(base, repaired, "xor", precision=drc_module.GRID) or []
    changed_area = sum(polygon.area() for polygon in changed)
    report["changed_area_um2"] = round(float(changed_area), 6)
    report["area_change_um2"] = round(float(area - base_area), 6)
    report["changed_fraction"] = round(float(changed_area / base_area), 8) if base_area else 0.0
    return repaired, report
