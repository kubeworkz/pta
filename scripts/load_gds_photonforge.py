"""Load a PTA GDSII file back into PhotonForge with the PTA technology.

PhotonForge imports GDSII/OASIS locally with ``photonforge.load_layout``.  A GDS file
carries no technology, so the PTA technology from :mod:`pta.pdk` must be installed
before the load, or the layers map to PhotonForge's basic default.

After the load, the script looks for SiN ports on the top-level cells and on every
leaf cell (a cell with no sub-cells).  It prints what it finds.  It does not add
the ports to the components and does not change the GDS file.

Use ``--leaves-only`` to skip top-level cells, ``--boundary`` to keep only ports on
the SiN layer boundary, and ``--ports-json`` to write the detected ports to
``<name>.ports.json`` next to each GDS file.

Usage:
    python scripts/load_gds_photonforge.py artifacts/pta_core.gds
    python scripts/load_gds_photonforge.py artifacts/pta_chip.gds --leaves-only --boundary xy
    python scripts/load_gds_photonforge.py artifacts/pta_core.gds --ports-json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import photonforge as pf  # noqa: E402

from pta import pdk  # noqa: E402
from pta.config import load_config  # noqa: E402

BOUNDARY_CHOICES = ("xy", "x", "+x", "-x", "y", "+y", "-y")
BOUNDARY_TOLERANCE_UM = 1e-3


def port_entry(port) -> dict:
    """Describe one detected port as JSON-safe data."""
    center = port.center
    if isinstance(center, complex):
        x, y = center.real, center.imag
    else:
        x, y = float(center[0]), float(center[1])
    spec = port.spec
    return {
        "center_um": [x, y],
        "input_direction_deg": float(port.input_direction),
        "spec": spec.description if isinstance(spec, pf.PortSpec) else str(spec),
    }


def _on_sin_boundary(port, bounds, boundary: str) -> bool:
    """Whether a port centre sits on the requested SiN layer boundary."""
    (x0, y0), (x1, y1) = bounds
    x, y = float(port.center[0]), float(port.center[1])
    tol = BOUNDARY_TOLERANCE_UM
    on_x0 = abs(x - x0) <= tol
    on_x1 = abs(x - x1) <= tol
    on_y0 = abs(y - y0) <= tol
    on_y1 = abs(y - y1) <= tol
    if boundary == "xy":
        return on_x0 or on_x1 or on_y0 or on_y1
    if boundary == "x":
        return on_x0 or on_x1
    if boundary == "+x":
        return on_x1
    if boundary == "-x":
        return on_x0
    if boundary == "y":
        return on_y0 or on_y1
    if boundary == "+y":
        return on_y1
    if boundary == "-y":
        return on_y0
    return False


def detect_one(component, cfg, boundary: str | None) -> list[dict]:
    """Detect SiN ports on *component* and print them."""
    ports = component.detect_ports([pdk.PORT_SPEC])
    if boundary is not None:
        # Use the SiN layer bounds: the TFLN slab and device marker can extend past
        # the waveguide ports and make the whole-component boundary too wide.
        bounds = component.bounds(include_ports=False, layers=[cfg.layer("sin_core")])
        ports = [port for port in ports if _on_sin_boundary(port, bounds, boundary)]
    print(f"  {component.name}: {len(ports)} {pdk.PORT_SPEC} port(s) detected")
    for port in ports:
        print(f"    {port}")
    return [port_entry(port) for port in ports]


def load_one(
    path: Path,
    cfg,
    leaves_only: bool = False,
    boundary: str | None = None,
    write_json: bool = False,
) -> dict:
    """Load one GDS file with the PTA technology, detect ports, and return its components."""
    components = pf.load_layout(str(path))
    top_level = pf.find_top_level(*components.values())
    leaves = [c for c in components.values() if len(c.references) == 0]
    print(f"file: {path}")
    print(f"  cells ({len(components)}): {', '.join(sorted(components))}")
    print(f"  top level: {', '.join(c.name for c in top_level)}")
    for component in top_level:
        print(f"  {component.name}: references={len(component.references)}")

    top_names = {c.name for c in top_level}
    targets: list[tuple[object, str]] = []
    if not leaves_only:
        targets.extend((c, "top") for c in top_level)
    for component in leaves:
        if leaves_only or component.name not in top_names:
            targets.append((component, "leaf"))

    print(f"ports ({pdk.PORT_SPEC} spec):")
    cells: dict[str, dict] = {}
    for component, role in targets:
        ports = detect_one(component, cfg, boundary)
        cells[component.name] = {"role": role, "ports": ports}

    if write_json:
        out = path.with_suffix(".ports.json")
        data = {
            "file": str(path),
            "port_spec": pdk.PORT_SPEC,
            "port_width_um": float(pf.config.default_technology.ports[pdk.PORT_SPEC].width),
            "leaves_only": leaves_only,
            "boundary": boundary,
            "cells": cells,
        }
        out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out}")
    return components


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("gds", nargs="+", type=Path, help="GDSII or OASIS file to load")
    parser.add_argument("--config", type=Path, default=None, help="config YAML (default: configs/pta.yaml)")
    parser.add_argument(
        "--leaves-only",
        action="store_true",
        help="detect ports only on leaf cells (cells with no sub-cells)",
    )
    parser.add_argument(
        "--boundary",
        choices=BOUNDARY_CHOICES,
        default=None,
        help="keep only ports on this component boundary (PhotonForge on_boundary)",
    )
    parser.add_argument(
        "--ports-json",
        action="store_true",
        help="write detected ports to <name>.ports.json next to each GDS file",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    tech = pdk.install(cfg)
    print(
        f"{pdk.PORT_SPEC} port spec: width={tech.ports[pdk.PORT_SPEC].width:.3f} um "
        f"(core {cfg.wg_width:.3f} um + {pdk.PORT_MARGIN_UM:.1f} um margin each side)"
    )

    missing = [p for p in args.gds if not p.is_file()]
    if missing:
        for path in missing:
            print(f"missing: {path}", file=sys.stderr)
        return 1

    for path in args.gds:
        load_one(
            path,
            cfg,
            leaves_only=args.leaves_only,
            boundary=args.boundary,
            write_json=args.ports_json,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
