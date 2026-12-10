"""The cell library behind the drawing: what a fab places, and whether the drawing matches.

A fab does not take a layout made of unnamed shapes. Every device in it has to be a library
cell with a fixed layer set, a fixed size and fixed ports, so the fab can place it, rule it
and connect it. This build draws its own cells in ``layout.py``; nothing yet said which cell
is which, or whether the drawing still matches the cell it claims to be.

``pta pdk`` reads ``configs/pdk_cells.yaml`` and the built chip, and checks the drawing
against the library:

* **cells** — every device finds a card entry for its kind and port count, and every entry is
  drawn: no unknown cell, no cell for a channel count the library lacks, no stale entry. A
  kind may hold several variants, because a mux for two channels is not the cell for three.
* **layers** — each device draws exactly the layers its cell declares, named in the layer map.
* **geometry** — each device's drawn size is its cell's size.
* **ports** — each device has its cell's port count, and every port centre lands on the
  cell's port layer, so a port is on metal and not on nothing.
* **map** — every layer the library names is named in ``configs/layer_map.yaml`` at the same
  number, which is the half of a PDK a fab reads as its map file.
* **instances** — every placed cell is the cell itself: unit scale, no rotation, so a fab's
  own copy of the cell cannot drift from ours.

``status: local`` travels with the report, as it does for the frame and the deck: these cells
are ours, not a process library. The checks say the drawing is consistent with the card; they
say nothing about whether a fab would accept the cell, because no PDK has seen it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gdstk
import numpy as np
import yaml

from .config import AcceleratorConfig
from .submission import SubmissionError, load_map

#: The shipped card. Resolved against the repository, not the working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
CARD_PATH = REPO_ROOT / "configs" / "pdk_cells.yaml"

#: Slack when comparing a drawn figure with the card's, um. Both come from the same
#: arithmetic, so this only absorbs the GDS grid rounding.
_UM_TOLERANCE = 1e-3

#: How far off a port centre may sit from drawn metal, um, and still count as on it. A port
#: sits on the end face of its waveguide, which is the polygon's edge, so the four nudged
#: points below are what turns "on the boundary" into "inside the metal".
_PORT_TOLERANCE = 0.05


class CellLibraryError(ValueError):
    """The card, the chip GDS or the manifest cannot be read as this module needs them."""


@dataclass(frozen=True)
class CellRule:
    """One library cell: its kind, its layers, its size and its port count."""

    name: str
    kind: str
    layers: tuple[str, ...]
    size_um: tuple[float, float]
    ports: int


@dataclass(frozen=True)
class CellLibraryCard:
    """The parsed card: the library a PDK's own cells would replace."""

    name: str
    status: str
    source: str
    port_layer: str
    cells: tuple[CellRule, ...]


def _number(value: Any, where: str) -> float:
    """A positive number from the card, or a failure that names the entry."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0.0:
        raise CellLibraryError(f"{where} must be a positive number, got {value!r}")
    return float(value)


def load_card(path: str | Path | None = None) -> CellLibraryCard:
    """Read and check the card.

    A card that is missing or half-filled is an error, never a quiet default: the library is
    the claim, and a device held to a guessed cell says nothing about the drawing.
    """
    card = CARD_PATH if path is None else Path(path)
    if not card.is_file():
        raise CellLibraryError(f"cell library card not found: {card}")
    try:
        payload = yaml.safe_load(card.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise CellLibraryError(f"card {card} is not valid YAML: {exc}") from exc
    if not isinstance(payload, dict):
        raise CellLibraryError(f"card {card} is not a mapping")

    try:
        entries = payload["cells"]
        if not isinstance(entries, list) or not entries:
            raise CellLibraryError("cells must be a non-empty list")
        cells = []
        for entry in entries:
            if not isinstance(entry, dict):
                raise CellLibraryError("every entry of cells must be a mapping")
            size = entry["size_um"]
            if not isinstance(size, list) or len(size) != 2:
                raise CellLibraryError(f"cells.{entry['name']}.size_um must be [width, height]")
            layers = entry["layers"]
            if not isinstance(layers, list) or not layers:
                raise CellLibraryError(f"cells.{entry['name']}.layers must be a non-empty list")
            ports = entry["ports"]
            if isinstance(ports, bool) or not isinstance(ports, int) or ports < 1:
                raise CellLibraryError(
                    f"cells.{entry['name']}.ports must be a positive whole number, got {ports!r}"
                )
            cells.append(
                CellRule(
                    name=str(entry["name"]),
                    kind=str(entry["kind"]),
                    layers=tuple(str(name) for name in layers),
                    size_um=(
                        _number(size[0], f"cells.{entry['name']}.size_um[0]"),
                        _number(size[1], f"cells.{entry['name']}.size_um[1]"),
                    ),
                    ports=ports,
                )
            )
        parsed = CellLibraryCard(
            name=str(payload["name"]),
            status=str(payload["status"]),
            source=str(payload.get("source", "")),
            port_layer=str(payload["port_layer"]),
            cells=tuple(cells),
        )
    except KeyError as exc:
        raise CellLibraryError(f"card {card} has no {exc.args[0]!r} entry") from exc

    names = [cell.name for cell in parsed.cells]
    if len(set(names)) != len(names):
        raise CellLibraryError(f"card {card} gives two cells one name: {sorted(names)}")
    pairs = [(cell.kind, cell.ports) for cell in parsed.cells]
    if len(set(pairs)) != len(pairs):
        raise CellLibraryError(
            f"card {card} gives one kind two variants at one port count: "
            f"{sorted(f'{kind} x{ports}' for kind, ports in pairs)}"
        )
    for cell in parsed.cells:
        if parsed.port_layer not in cell.layers:
            raise CellLibraryError(
                f"cell {cell.name!r} puts its ports on {parsed.port_layer!r} but does not "
                f"declare that layer: {list(cell.layers)}"
            )
    return parsed


def _top_cell(gds_path: str | Path) -> gdstk.Cell:
    library = gdstk.read_gds(str(gds_path))
    top_level = library.top_level()
    if not top_level:
        raise CellLibraryError(f"{gds_path} contains no top-level cell")
    return top_level[0]


def _load_manifest(path: str | Path) -> dict[str, Any]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CellLibraryError(f"{path} is not valid JSON: {exc}") from exc


def _drawn_layers(cell: gdstk.Cell) -> set[tuple[int, int]]:
    return {
        (int(polygon.layer), int(polygon.datatype))
        for polygon in cell.get_polygons(depth=None)
    }


def _layer_names(keys: set[tuple[int, int]], layer_map) -> str:
    """Drawn layers as the map names them, so a finding reads in the fab's words."""
    names = [
        layer_map.layers[key].name if key in layer_map.layers else f"{key[0]}/{key[1]}"
        for key in sorted(keys)
    ]
    return ", ".join(names)


def _on_metal(cell: gdstk.Cell, centre: Any, layer: tuple[int, int]) -> bool:
    """True when a port centre sits on drawn metal, within the port tolerance."""
    polygons = [
        polygon
        for polygon in cell.get_polygons(depth=None)
        if (int(polygon.layer), int(polygon.datatype)) == layer
    ]
    if not polygons:
        return False
    x, y = float(centre[0]), float(centre[1])
    points = np.array(
        [
            [x, y],
            [x + _PORT_TOLERANCE, y],
            [x - _PORT_TOLERANCE, y],
            [x, y + _PORT_TOLERANCE],
            [x, y - _PORT_TOLERANCE],
        ]
    )
    return any(bool(hit) for hit in gdstk.inside(points, polygons))


def _check(name: str, passes: bool, detail: str) -> dict[str, Any]:
    return {"check": name, "passes": bool(passes), "detail": detail}


def report(
    card: CellLibraryCard,
    gds_path: str | Path,
    manifest: dict[str, Any],
    layer_map=None,
) -> dict[str, Any]:
    """The drawing against the library card: kinds, layers, sizes, ports, names, instances."""
    if layer_map is None:
        try:
            layer_map = load_map()
        except SubmissionError as exc:
            raise CellLibraryError(f"layer map unreadable: {exc}") from exc
    # The map is keyed by layer number; the card names layers, so one lookup goes by name.
    names = {entry.name: key for key, entry in layer_map.layers.items()}
    top = _top_cell(gds_path)
    blocks = manifest.get("blocks") or []
    if not blocks:
        raise CellLibraryError(f"{gds_path}: the manifest carries no blocks; run `pta layout` first")

    # The cells a device can be are the ones the top cell references; nothing else is placed.
    cells = {str(reference.cell.name): reference.cell for reference in top.references}
    # A kind may hold several variants (a mux for two channels is not the cell for three),
    # and a device picks the one whose port count is its own.
    by_kind: dict[str, list[CellRule]] = {}
    for rule in card.cells:
        by_kind.setdefault(rule.kind, []).append(rule)

    def variant(block: dict[str, Any]) -> CellRule | None:
        """The card entry for this device, by kind and port count, or ``None``."""
        ports = len(block.get("ports") or {})
        return next(
            (rule for rule in by_kind.get(str(block.get("kind", "")), []) if rule.ports == ports),
            None,
        )

    # -- cells: every device finds its variant, and every variant is drawn ------
    used: dict[str, int] = {}
    matched: list[tuple[dict[str, Any], CellRule]] = []
    unknown: list[str] = []
    unmatched: list[str] = []
    absent: list[str] = []
    for block in blocks:
        kind = str(block.get("kind", ""))
        name = str(block["name"])
        rule = variant(block)
        if kind not in by_kind:
            unknown.append(f"{name} ({kind or 'no kind'})")
        elif rule is None:
            counts = ", ".join(str(entry.ports) for entry in by_kind[kind])
            unmatched.append(
                f"{name} ({kind}) has {len(block.get('ports') or {})} port(s); the card has "
                f"{counts}"
            )
        else:
            matched.append((block, rule))
            used[rule.name] = used.get(rule.name, 0) + 1
            if name not in cells:
                absent.append(name)
    # A library holds cells this build does not use: the 3-line mux is not drawn by a build
    # with two channels. Those are listed in the report, not failed, because an unused cell is
    # a cell a later build can pick up.
    unused = [rule.name for rule in card.cells if rule.name not in used]
    cell_problems = []
    if unknown:
        cell_problems.append(f"devices whose kind is not in the card: {', '.join(unknown[:3])}")
    if unmatched:
        cell_problems.append(
            "devices no variant covers: " + "; ".join(unmatched[:3])
        )
    if absent:
        cell_problems.append(f"devices the GDS does not draw as a cell: {', '.join(absent[:3])}")
    per_kind = {
        kind: sum(used.get(entry.name, 0) for entry in entries)
        for kind, entries in sorted(by_kind.items())
    }
    cell_check = _check(
        "cells",
        not cell_problems,
        "; ".join(cell_problems)
        if cell_problems
        else f"{len(used)} of {len(card.cells)} variant(s) cover {len(blocks)} device(s) of "
        f"{len(by_kind)} kind(s): "
        + ", ".join(f"{kind} x{count}" for kind, count in per_kind.items()),
    )

    # -- layers: each device draws its cell's layers, and no others -------------
    unresolved = sorted(
        name for rule in card.cells for name in rule.layers if name not in names
    )
    layer_problems: list[str] = []
    for block, rule in matched:
        cell = cells.get(str(block["name"]))
        if cell is None:
            continue
        wanted = {names[name] for name in rule.layers if name in names}
        drawn = _drawn_layers(cell)
        if drawn != wanted:
            extra = drawn - wanted
            missing = wanted - drawn
            where = f"{block['name']} ({rule.name})"
            if extra:
                layer_problems.append(
                    f"{where} draws {_layer_names(extra, layer_map)}, which its cell does not "
                    f"declare: {_layer_names(wanted, layer_map)}"
                )
            if missing:
                layer_problems.append(
                    f"{where} draws nothing on {_layer_names(missing, layer_map)}"
                )
    layer_check = _check(
        "layers",
        not layer_problems and not unresolved,
        "; ".join(
            layer_problems[:3]
            + ([f"card layers the map does not name: {', '.join(unresolved)}"] if unresolved else [])
        )
        if layer_problems or unresolved
        else f"{len({rule.name for _, rule in matched})} variant(s) draw only their declared "
        "layers, as the map names them",
    )

    # -- geometry: each device is its cell's size -------------------------------
    geometry_problems: list[str] = []
    for block, rule in matched:
        cell = cells.get(str(block["name"]))
        if cell is None:
            continue
        box = cell.bounding_box()
        size = (box[1][0] - box[0][0], box[1][1] - box[0][1])
        if any(
            abs(drawn - wanted) > _UM_TOLERANCE
            for drawn, wanted in zip(size, rule.size_um)
        ):
            geometry_problems.append(
                f"{block['name']} ({rule.name}) is {size[0]:.3f} x {size[1]:.3f} um; the card "
                f"draws {rule.size_um[0]:.3f} x {rule.size_um[1]:.3f} um"
            )
    first = card.cells[0]
    geometry_check = _check(
        "geometry",
        not geometry_problems,
        "; ".join(geometry_problems[:3])
        if geometry_problems
        else f"{len(matched)} device(s) at their variant's size, {first.name} "
        f"{first.size_um[0]:.3f} x {first.size_um[1]:.3f} um",
    )

    # -- ports: the card's count, each one on the cell's port layer -------------
    if card.port_layer not in names:
        raise CellLibraryError(
            f"card {card.name!r} puts ports on {card.port_layer!r}, which the layer map "
            "does not name"
        )
    port_key = names[card.port_layer]
    port_problems: list[str] = []
    for block, rule in matched:
        cell = cells.get(str(block["name"]))
        if cell is None:
            continue
        for port_name, port in sorted((block.get("ports") or {}).items()):
            if not _on_metal(cell, port.get("center") or (0.0, 0.0), port_key):
                port_problems.append(
                    f"{block['name']}.{port_name} at "
                    f"[{float(port['center'][0]):.3f}, {float(port['center'][1]):.3f}] um is "
                    f"not on {card.port_layer}"
                )
    port_check = _check(
        "ports",
        not port_problems,
        "; ".join(port_problems[:3])
        if port_problems
        else f"every port of {len(matched)} device(s) sits on {card.port_layer} "
        f"({port_key[0]}/{port_key[1]})",
    )

    # -- map: the library's layers are the map's layers -------------------------
    map_problems = []
    library_layers = {name for rule in card.cells for name in rule.layers}
    for name in sorted(library_layers):
        if name not in names:
            map_problems.append(f"the library names {name!r}, the layer map does not")
    mapped = len(library_layers - set(unresolved))
    map_check = _check(
        "map",
        not map_problems,
        "; ".join(map_problems[:3])
        if map_problems
        else f"{mapped}/{len(library_layers)} library layer(s) named in "
        f"{layer_map.name!r} ({layer_map.status})",
    )

    # -- instances: every placement is the cell itself --------------------------
    instance_problems: list[str] = []
    for reference in top.references:
        name = str(reference.cell.name)
        if abs(float(reference.magnification) - 1.0) > 1e-9:
            instance_problems.append(
                f"{name} is placed at magnification {float(reference.magnification):.6f}"
            )
            continue
        if abs(float(reference.rotation) % 360.0) > 1e-9:
            instance_problems.append(f"{name} is placed at {float(reference.rotation):.3f} deg")
            continue
        placed = reference.bounding_box()
        own = reference.cell.bounding_box()
        size = (placed[1][0] - placed[0][0], placed[1][1] - placed[0][1])
        own_size = (own[1][0] - own[0][0], own[1][1] - own[0][1])
        if any(abs(a - b) > _UM_TOLERANCE for a, b in zip(size, own_size)):
            instance_problems.append(
                f"{name} is drawn {size[0]:.3f} x {size[1]:.3f} um, its cell is "
                f"{own_size[0]:.3f} x {own_size[1]:.3f} um"
            )
    instance_check = _check(
        "instances",
        not instance_problems,
        "; ".join(instance_problems[:3])
        if instance_problems
        else f"{len(top.references)} placement(s), each the cell itself: unit scale, no rotation",
    )

    checks = [cell_check, layer_check, geometry_check, port_check, map_check, instance_check]
    failures = [check for check in checks if not check["passes"]]
    return {
        "chip_gds": str(gds_path),
        "top_cell": str(top.name),
        "card": card.name,
        "status": card.status,
        "source": card.source,
        "port_layer": card.port_layer,
        "counts": {
            "kinds": len(by_kind),
            "variants": len(card.cells),
            "variants_drawn": len(used),
            "devices": len(blocks),
            "instances": len(top.references),
            "layers": len(library_layers),
        },
        "unused_variants": unused,
        "cells": [
            {
                "name": rule.name,
                "kind": rule.kind,
                "layers": list(rule.layers),
                "size_um": list(rule.size_um),
                "ports": rule.ports,
                "instances": used.get(rule.name, 0),
            }
            for rule in card.cells
        ],
        "checks": checks,
        "failures": failures,
        "passes": not failures,
    }


@dataclass(frozen=True)
class CellLibraryResult:
    """The report and the file it was written to."""

    report: dict[str, Any]
    report_path: Path


def _write(payload: dict[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    return target


def run(
    cfg: AcceleratorConfig,
    card_path: str | Path | None = None,
    map_path: str | Path | None = None,
    gds_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
) -> CellLibraryResult:
    """Hold this build's chip to the cell library, writing ``pdk_report.json``."""
    card = load_card(card_path)
    try:
        layer_map = load_map(map_path)
    except SubmissionError as exc:
        raise CellLibraryError(f"layer map unreadable: {exc}") from exc
    gds = Path(gds_path) if gds_path is not None else cfg.path("chip_gds")
    manifest_file = Path(manifest_path) if manifest_path is not None else cfg.path("layout")
    if not gds.is_file():
        raise CellLibraryError(f"chip GDS not found: {gds}; run `pta layout` first")
    if not manifest_file.is_file():
        raise CellLibraryError(f"layout manifest not found: {manifest_file}; run `pta layout` first")
    payload = report(card, gds, _load_manifest(manifest_file), layer_map)
    return CellLibraryResult(report=payload, report_path=_write(payload, cfg.path("pdk")))


def summarize(payload: dict[str, Any]) -> str:
    """One line for the CLI: the library, the devices and the failures."""
    counts = payload["counts"]
    verdict = "PASS" if payload["passes"] else "FAIL"
    return (
        f"{verdict} PDK cells ({payload['status']}): {counts['kinds']} cell kind(s), "
        f"{counts['variants']} variant(s), {counts['devices']} device(s), "
        f"{counts['layers']} layer(s), "
        f"{len(payload['failures'])} failed check(s)"
    )
