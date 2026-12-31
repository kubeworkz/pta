"""Recompute the exact cleaned and repaired GDS mask weights from a projected density.

This mirrors `pta.pipeline.port_pad_repair` + `pta.blocks.freeform_core` geometry +
`pta.polygons.repair_freeform_material`, without importing photonforge. The helper is
used by the forward optimizer so every step sees the current repaired mask.
"""

from __future__ import annotations

import sys
from pathlib import Path

import gdstk
import numpy as np
import shapely
from shapely.geometry import Polygon as SP
from shapely.geometry import box
from shapely.ops import unary_union
from shapely.prepared import prep
from shapely.validation import make_valid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from pta import drc, polygons  # noqa: E402
from pta.config import load_config  # noqa: E402

_CFG = None
LANDING_STEP_UM = 0.1
MIN_STUB_JOIN_UM2 = 0.1


def _cfg():
    global _CFG
    if _CFG is None:
        _CFG = load_config(str(ROOT / "configs" / "pta.yaml"))
    return _CFG


def _stub_landing(cfg, islands, y, side, port_name, max_extension_um):
    half = 0.5 * cfg.wg_width
    boundary = side * 0.5 * cfg.design_lx
    start = boundary + side * cfg.stub_len
    depth = LANDING_STEP_UM
    while depth <= max_extension_um:
        tip = boundary - side * depth
        stub = gdstk.rectangle((min(start, tip), y - half), (max(start, tip), y + half))
        shared = gdstk.boolean([stub], islands, "and", precision=1e-4) or []
        join = sum(float(p.area()) for p in shared)
        if join >= MIN_STUB_JOIN_UM2:
            return stub, depth
        depth += LANDING_STEP_UM
    raise ValueError(f"core port {port_name} finds no island within {max_extension_um:.1f} um")


def _port_joins(cfg, islands, y, side, port_name, max_extension_um):
    try:
        _stub_landing(cfg, islands, y, side, port_name, max_extension_um)
    except ValueError:
        return False
    return True


def _port_pad(cfg, y, side):
    edge = side * 0.5 * cfg.design_lx
    inner = edge - side * cfg.port_pad_depth_um
    half = 0.5 * cfg.wg_width + cfg.port_pad_margin_um + cfg.drc_freeform_um
    return [min(edge, inner), max(edge, inner), y - half, y + half]


def _fill_density(cfg, density, target):
    x0, x1, y0, y1 = target
    i0 = int(np.ceil((x0 + cfg.design_lx / 2.0) / cfg.dl_opt - 0.5))
    i1 = int(np.floor((x1 + cfg.design_lx / 2.0) / cfg.dl_opt - 0.5))
    j0 = int(np.ceil((y0 + cfg.design_ly / 2.0) / cfg.dl_opt - 0.5))
    j1 = int(np.floor((y1 + cfg.design_ly / 2.0) / cfg.dl_opt - 0.5))
    window = density[max(i0, 0):i1 + 1, max(j0, 0):j1 + 1]
    window[...] = np.maximum(window, 1.0)


def _pad_fuses(cfg, density, target, tolerance_um):
    x0 = min(target[0], target[1]) - tolerance_um
    x1 = max(target[0], target[1]) + tolerance_um
    y0 = target[2] - tolerance_um
    y1 = target[3] + tolerance_um
    i0 = max(int(np.ceil((x0 + cfg.design_lx / 2.0) / cfg.dl_opt - 0.5)), 0)
    i1 = min(int(np.floor((x1 + cfg.design_lx / 2.0) / cfg.dl_opt - 0.5)), cfg.nx - 1)
    j0 = max(int(np.ceil((y0 + cfg.design_ly / 2.0) / cfg.dl_opt - 0.5)), 0)
    j1 = min(int(np.floor((y1 + cfg.design_ly / 2.0) / cfg.dl_opt - 0.5)), cfg.ny - 1)
    if i0 > i1 or j0 > j1:
        return False
    return bool((density[i0:i1 + 1, j0:j1 + 1] >= 0.5).any())


def _port_pad_repair(cfg, density, limit):
    density = np.array(density, dtype=float, copy=True)
    patches = {}
    fuse_um = cfg.port_pad_margin_um + cfg.drc_freeform_um + cfg.dl_opt
    for _ in range(cfg.N):
        islands = [gdstk.Polygon(points) for points in polygons.density_to_polygons(density, cfg)]
        missing = []
        for index in range(cfg.N):
            y = cfg.port_y(index)
            for side, stem in ((-1.0, "IN"), (1.0, "OUT")):
                name = f"{stem}_{index}"
                if name in patches:
                    continue
                if not _port_joins(cfg, islands, y, side, name, limit):
                    missing.append((name, y, side))
        if not missing:
            break
        padded = False
        for name, y, side in missing:
            target = _port_pad(cfg, y, side)
            if not _pad_fuses(cfg, density, target, fuse_um):
                continue
            patches[name] = [float(v) for v in target]
            _fill_density(cfg, density, target)
            padded = True
        if not padded:
            break
    return density, patches


def _trim_near_stubs(cfg, islands, stubs):
    if not stubs:
        return islands
    radius = cfg.drc_freeform_um + cfg.dl_opt
    keepout = gdstk.offset(
        stubs, radius, join="round", tolerance=1e-4, precision=1e-3, use_union=False
    )
    result = []
    for island in islands:
        if any(gdstk.boolean([island], [stub], "and", precision=1e-3) for stub in stubs):
            result.append(island)
            continue
        result.extend(
            piece
            for piece in (gdstk.boolean([island], keepout, "not", precision=1e-3) or [])
            if piece.area() > 1e-6
        )
    return result


def _area_fraction_2d(polys, nx, ny, lx, ly):
    shapes = []
    for polygon in polys:
        if len(polygon.points) >= 3:
            shapes.append(make_valid(SP(polygon.points)))
    if not shapes:
        return np.zeros((nx, ny))
    clipped = unary_union(shapes).intersection(box(-lx / 2.0, -ly / 2.0, lx / 2.0, ly / 2.0))
    pg = prep(clipped)
    dx, dy = lx / nx, ly / ny
    out = np.zeros((nx, ny))
    for i in range(nx):
        xc = -lx / 2.0 + (i + 0.5) * dx
        for j in range(ny):
            yc = -ly / 2.0 + (j + 0.5) * dy
            cell = box(xc - dx / 2, yc - dy / 2, xc + dx / 2, yc + dy / 2)
            if pg.intersects(cell):
                out[i, j] = clipped.intersection(cell).area / (dx * dy)
    return out


def repaired_weights(projected: np.ndarray, resolution: float) -> np.ndarray:
    """Exact area-fraction weights of the cleaned and repaired built mask."""
    cfg = _cfg()
    density, _pads = _port_pad_repair(cfg, projected, cfg.stub_landing_em_max_um)
    polygons_um = polygons.density_to_polygons(density, cfg)
    islands = [gdstk.Polygon(points) for points in polygons_um]
    limit = cfg.stub_landing_em_max_um
    placed = []
    from_patches = {}
    for i in range(cfg.N):
        y = cfg.port_y(i)
        for side, name in ((-1.0, f"IN_{i}"), (1.0, f"OUT_{i}")):
            try:
                stub, depth = _stub_landing(cfg, islands, y, side, name, limit)
            except ValueError:
                continue
            placed.append((stub, y, side, name))
    stubs = [p[0] for p in placed]
    trimmed = _trim_near_stubs(cfg, islands, stubs)
    material = drc.merge(list(trimmed) + list(stubs)) if stubs else drc.merge(trimmed)
    repaired, _report = polygons.repair_freeform_material(cfg, material)
    nx = max(1, int(round(cfg.design_lx * resolution)))
    ny = max(1, int(round(cfg.design_ly * resolution)))
    weights = _area_fraction_2d(repaired, nx, ny, cfg.design_lx, cfg.design_ly)
    return np.repeat(weights[:, :, None], max(1, int(round(cfg.t_sin * resolution))), axis=2)
