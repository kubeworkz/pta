"""Test the build's port pads on a map and record the landing at every port.

The pads are the build's own: `pipeline.port_pad_repair` fills the raw density in front
of a port the projected pattern does not reach, sized by `port_pad_depth_um`,
`port_pad_margin_um` and one `drc_freeform_um` band of taper beside the port line. It pads
only a mouth the pattern reaches within a minimum feature (`pipeline._pad_fuses`), because
a pad with no material in reach would itself be a floating island, and the build states
every pad in the core report (`pipeline.port_pad_warnings`). This script runs that repair
on a map file so the result can be inspected and recorded; it is not a geometry input of
its own, and the map is not re-solved.

History the pad geometry comes from. `blocks._stub_landing` refused `IN_0` and `OUT_1` on
the step-40 map: at the 0.6 um limit `IN_0` shared 0.0194 um^2 and `OUT_1` nothing,
while `OUT_0` landed at 0.20 um and `IN_1` at 0.40 um. 0.30 x 0.84 um pads landed all
four and cost 4.43% of the summed objective (0.44/0.48 x ~1.0 um pads cost 7.13%, so the
thinner pads recovered 38% of that). The step-43 core then failed the freeform width rule
on a 0.1145 um neck at x 2.742..2.818, y 0.494..0.546 (0.0023 um^2): the access stub's
inner end met the body's diagonal taper under the OUT_1 pad, and the erosion at the 66 nm
radius pinched one island into two. The taper band beside the pad clears it -- 0.2520 um
and no defects on the same step-43 core, chip DRC passes both sides, the landings stay
0.2/0.2/0.4/0.2 um, and the signed MVM (20.39% / 24.40%) does not move, because only
the density changes and the S-matrix does not. The pads make the layout buildable; they
do not make the core easier.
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

from pta import blocks, pipeline, polygons  # noqa: E402
from pta.config import AcceleratorConfig  # noqa: E402
from pta.core import build_core  # noqa: E402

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
    raw, patches = pipeline.port_pad_repair(cfg, density, limit)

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
            f"({', '.join(sorted(patches)) or 'none'}); raw density patched by the build, "
            f"projected at beta {args.beta:g} and "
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
