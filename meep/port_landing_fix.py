"""Add the two edge landings the step-40 map is missing and re-run the build's landing test.

`blocks._stub_landing` refuses `IN_0` and `OUT_1` on the step-40 map: at the 0.6 um limit
`IN_0` shares 0.0194 um^2 and `OUT_1` nothing at all, while `OUT_0` lands at 0.20 um and
`IN_1` at 0.40 um. Both refused ports sit at the mouth of an edge notch -- `IN_0` in the
left-edge notch (y -0.62..-1.66, 0.6 um deep at its widest), `OUT_1` in the right-edge
notch (y +0.54..+2.02) -- so a pad at the edge can merge into the body beside the notch
instead of floating in front of the port.

The two pads below are written into the raw density (the optimizer's variable) as
``max(density, 1)``, then the same conic filter, tanh projection at ``--beta`` and
``polygons.clean_density`` the build runs are applied, so the landing test sees what
`pta all --core` would build. On the step-40 map at beta 5.0 (10 px/um, 6 x 6 um region)
they give:

    port    | join@0.6 um^2 | lands at      (before)
    IN_0          0.2476       0.20 um      (floating, 0.0194)
    IN_1          0.1760       0.40 um      (0.40 um)
    OUT_0         0.4640       0.20 um      (0.20 um)
    OUT_1         0.2488       0.20 um      (floating, 0.0000)

    micromamba run -n meep python meep/port_landing_fix.py \
        --from-map meep/epoch_schedule_continuation_10px_step40.npz --beta 5.0 \
        --out meep/epoch_schedule_continuation_10px_step40_landing_fix.npz \
        --json meep/port_landing_fix_step40.json

The cost is measured, not assumed. `meep/to_core.py` on the fixed map at beta 5.0
(10 px/um, 2.0 um monitors, four processes, 846 s for the four tasks) reads, against the
step-40 map's own `own_beta` in `meep/epoch_schedule_continuation_10px.json`:

    task        overlap before -> after      change
    line0_in0     0.668871 -> 0.624545        -6.6%
    line0_in1     0.831553 -> 0.807929        -2.8%
    line1_in0     0.646961 -> 0.604118        -6.6%
    line1_in1     0.876440 -> 0.853173        -2.7%
    summed        3.023824 -> 2.889766        -4.4%

The earlier 0.44/0.48 x ~1.0 um pads added 0.931 um^2 of SiN and cost 7.1% (2.808120);
these add 0.527 um^2 and recover 38% of that loss. The shortfall term stays zero on every
task, so the objective is the overlap, and the S-matrix stays passive (sigma_max 0.666 /
0.665, sum |T|^2 0.769). Both pads merge into the same 17.246 um^2 body island (bbox
x -3.00..+2.98, y -3.00..+1.42; the polygon count stays 2), so neither is a pad floating in
front of its port. The notches the pads narrow are a DRC result from `pta all --core`, not
part of this test.

The step-43 core then failed the freeform width rule on the OUT_1 side: the access stub's
inner end and the core body's diagonal taper under the pad formed a 0.1145 um neck at
x 2.742..2.818, y 0.494..0.546 (0.0023 um^2), where the erosion at the 66 nm radius
pinched one island into two. `TAPERS` fills the raw density under the pad down to y 0.44
over the pad's own x 2.68..2.98, so the diagonal becomes a solid column into the port; it
changes only the density, never the S-matrix. Measured with `pta all --core` on the step-43
core: core DRC 0.1145 um and one defect -> 0.2520 um and no defects, chip DRC passes on
both sides, and the landings stay 0.2/0.2/0.4/0.2 um. The signed MVM error (20.39% /
24.40%) does not move: this is a layout repair, not a core that got easier.
"""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

try:
    import meep as mp  # noqa: F401
except ImportError:
    # The filter, projection and landing test are pure NumPy; only the solves need Meep, and
    # this script runs none, so a stub keeps `import epoch1` working on a host without it.
    _stub = types.ModuleType("meep")
    _stub.__version__ = "stubbed: no solve run"
    sys.modules["meep"] = _stub

import gdstk  # noqa: E402
import epoch1 as e1  # noqa: E402

from pta import blocks, polygons  # noqa: E402
from pta.config import AcceleratorConfig  # noqa: E402
from pta.core import build_core  # noqa: E402

# The pads, in um on the design grid: x0, x1, y0, y1. They are the raw density that the
# projection and cleaning see, so the built landing is slightly smaller than these. 0.30 x
# 0.84 um: the earlier 0.44/0.48 x ~1.0 um pads passed the 0.1 um^2 join rule 3.4-4.1x over
# and cost 7.13% of the summed objective, so these are the thinner pads the review asked for.
PADS = {
    "IN_0": (-2.98, -2.68, -1.42, -0.58),   # left edge, over the port footprint y -1.4..-0.6
    "OUT_1": (2.68, 2.98, 0.58, 1.42),       # right edge, over the port footprint y 0.6..1.4
}

# The step-43 core tapers diagonally up to OUT_1's pad, and the access stub's inner end
# meets that taper through a 0.1145 um neck just below the pad: the core's only DRC
# defect, a pinch at the 66 nm erosion radius. A contiguous taper pad under the pad
# widens the neck instead of thinning the body -- the two boxes share the y 0.58 edge, so
# the raw density is one solid column from the body into the port. The port's landing,
# which only measures the last 0.2 um inside the port footprint, does not move.
TAPERS = {
    "OUT_1_TAPER": (2.68, 2.98, 0.44, 0.58),
}

def build_cfg() -> AcceleratorConfig:
    """The chain's configuration, from `epoch1`'s own constants, so the map matches its grid."""
    return AcceleratorConfig(
        N=e1.N,
        wavelengths_um=tuple(e1.WAVELENGTHS_UM),
        design_lx=e1.DESIGN_LX,
        design_ly=e1.DESIGN_LY,
        dl_opt=e1.PIXEL,
        port_pitch=e1.PORT_PITCH,
        stub_len=e1.STUB_LEN,
        wg_width=e1.WG_WIDTH,
    )


def pad_indices(cfg: AcceleratorConfig, box) -> tuple[slice, slice]:
    """Index window of a um box on the (nx, ny) grid, from pixel-centre coordinates."""
    x0, x1, y0, y1 = box
    i0 = int(np.ceil((x0 + cfg.design_lx / 2) / cfg.dl_opt - 0.5))
    i1 = int(np.floor((x1 + cfg.design_lx / 2) / cfg.dl_opt - 0.5))
    j0 = int(np.ceil((y0 + cfg.design_ly / 2) / cfg.dl_opt - 0.5))
    j1 = int(np.floor((y1 + cfg.design_ly / 2) / cfg.dl_opt - 0.5))
    return (slice(max(i0, 0), min(i1 + 1, cfg.nx)),
            slice(max(j0, 0), min(j1 + 1, cfg.ny)))


def ports(cfg: AcceleratorConfig):
    """The build's port names and sides: `IN_<i>` on the left (-1), `OUT_<i>` on the right (+1)."""
    for index in range(cfg.N):
        yield f"IN_{index}", cfg.port_y(index), -1.0
        yield f"OUT_{index}", cfg.port_y(index), +1.0


def stub_join_um2(cfg: AcceleratorConfig, islands, y: float, side: float, depth: float) -> float:
    """Shared area under the 0.8 um stub footprint when it reaches `depth` um into the map."""
    half = 0.5 * cfg.wg_width
    boundary = side * 0.5 * cfg.design_lx
    start = boundary + side * cfg.stub_len
    tip = boundary - side * depth
    stub = gdstk.rectangle((min(start, tip), y - half), (max(start, tip), y + half))
    shared = gdstk.boolean([stub], islands, "and", precision=1e-4) or []
    return sum(float(polygon.area()) for polygon in shared)


def island_at(cfg: AcceleratorConfig, islands, y: float, side: float, depth: float):
    """The island the stub shares at `depth`: its area and bounds, or None.

    The largest sharing island is the body the pad merged into; its bounds show how far that
    body reaches, since an interior test box can fall in a void of the pattern.
    """
    half = 0.5 * cfg.wg_width
    boundary = side * 0.5 * cfg.design_lx
    start = boundary + side * cfg.stub_len
    tip = boundary - side * depth
    stub = gdstk.rectangle((min(start, tip), y - half), (max(start, tip), y + half))
    found = []
    for island in islands:
        if gdstk.boolean([stub], [island], "and", precision=1e-4) or []:
            found.append(island)
    if not found:
        return None
    island = max(found, key=lambda polygon: polygon.area())
    (x0, y0), (x1, y1) = island.bounding_box()
    return float(island.area()), (float(x0), float(y0), float(x1), float(y1))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-map", type=Path, required=True,
                        help="a schedule map to repair: npz with `density`, saved beside the record")
    parser.add_argument("--beta", type=float, default=5.0,
                        help="projection strength the map is scored and built at (default 5.0)")
    parser.add_argument("--out", type=Path, default=None,
                        help="fixed map to write (default: <from-map>_landing_fix.npz)")
    parser.add_argument("--json", type=Path, default=None,
                        help="write the repair record (pads, joins, landings)")
    args = parser.parse_args(argv)

    payload = np.load(args.from_map)
    cfg = build_cfg()
    density = payload["density"].astype(float)
    step = int(payload["step"]) if "step" in payload.files else None
    if density.shape != (cfg.nx, cfg.ny):
        raise SystemExit(f"{args.from_map} holds a {density.shape} map; this chain's design "
                         f"region is {cfg.design_lx:g} x {cfg.design_ly:g} um on a "
                         f"{cfg.dl_opt * 1000:g} nm grid, i.e. {(cfg.nx, cfg.ny)}")
    limit = blocks.stub_landing_limit(cfg, build_core(cfg, backend="fdtd"))

    out = args.out or args.from_map.with_name(f"{args.from_map.stem}_landing_fix.npz")
    raw = density.copy()
    patches = {}
    for name, box in {**PADS, **TAPERS}.items():
        si, sj = pad_indices(cfg, box)
        raw[si, sj] = np.maximum(raw[si, sj], 1.0)
        patches[name] = [float(v) for v in box]

    projected = e1.project(e1.conic_filter(raw, e1.FILTER_RADIUS / e1.PIXEL), beta=args.beta)
    polygons_um = polygons.density_to_polygons(projected, cfg)
    islands = [gdstk.Polygon(points) for points in polygons_um]
    material = sum(float(polygon.area()) for polygon in islands)
    print(f"map {args.from_map.name} (after step {step}) at beta {args.beta:.2f} | "
          f"{len(islands)} islands, {material:.3f} um^2 "
          f"({material / (cfg.design_lx * cfg.design_ly):.4f} of the region)", flush=True)

    report = {}
    failed = []
    for name, y, side in ports(cfg):
        join = stub_join_um2(cfg, islands, y, side, limit)
        try:
            _, depth = blocks._stub_landing(cfg, islands, y, side, name, limit)
            landing = depth
        except ValueError:
            failed.append(name)
            landing = None
        body = island_at(cfg, islands, y, side, limit) if landing is not None else None
        report[name] = {
            "y": y,
            "join_um2_at_0.6": join,
            "landing_um": landing,
            "island_um2": body[0] if body else None,
            "island_bbox": body[1] if body else None,
        }
        extra = (f" | island {body[0]:.3f} um^2, bbox x {body[1][0]:+.2f}..{body[1][2]:+.2f} "
                 f"y {body[1][1]:+.2f}..{body[1][3]:+.2f}") if body else ""
        print(f"  {name:4s}: join@0.6 {join:.4f} um^2 | "
              f"lands at {f'{landing:.2f} um' if landing is not None else 'none'}" + extra,
              flush=True)

    if failed:
        raise SystemExit(f"still floating at the {limit} um limit: {', '.join(failed)}")

    np.savez_compressed(
        out,
        density=raw,
        step=np.asarray(step),
        pads=json.dumps(patches),
        note=np.asarray(
            f"step {step}'s map with the two edge landings from meep/port_landing_fix.py "
            f"({', '.join(PADS)}); raw density patched, projected at beta {args.beta:g} and "
            f"cleaned by polygons.clean_density before the landing test. Not re-solved."
        ),
    )
    print(f"  -> wrote {out} (density {raw.shape}, step {step})", flush=True)
    if args.json is not None:
        args.json.write_text(json.dumps({
            "from_map": str(args.from_map),
            "step": step,
            "beta": args.beta,
            "pads": patches,
            "limit_um": limit,
            "islands": len(islands),
            "material_um2": material,
            "ports": report,
            "out": str(out),
        }, indent=1))
        print(f"  -> wrote {args.json}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
