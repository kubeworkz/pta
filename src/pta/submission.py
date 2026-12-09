"""The two tables a fab asks for: the layer map and the device list.

A shuttle submission is a GDS plus paperwork, and none of the paperwork can be written by
hand from a drawing: the layer map has to name every layer and datatype the GDS actually
uses, and the device list has to name every instance with its position and size. Both are
derived here from the files the build already writes, and both are checked on the way out,
because an incomplete map or a repeated instance name is what sends a mask set back.

The checks are the ones the tables themselves imply:

* **layers** — every drawn layer is in ``configs/layer_map.yaml``; a layer drawn but not
  named means the fab etches something nobody described.
* **reserved layers** — the shuttle adds its frame, scribe lane and alignment marks on
  layers of its own, so the design must leave those empty.
* **instances** — every top-level reference is either a device the manifest describes or a
  route, which this build names ``ROUTE_*``; a reference neither of those is an instance no
  one can identify.
* **dimensions** — a device's drawn bounding box is its size in the table, and the manifest's
  bounds are what the rest of the build thinks it is, so the two must agree.
* **names** — two instances of the same cell share its name, and a table with repeated names
  cannot point a fab at one of them. The build gives each lane its own hybrid cell
  (``HOMODYNE_HYBRID_L{i}``) for that reason, so this check should find none.
* **ports** — a device with no port in the manifest is a shape, not a device.

``status: local`` travels with the report, as it does for the electrical deck: these are our
layer numbers, and a PDK's map replaces the card and nothing else.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gdstk
import yaml

from .config import AcceleratorConfig

#: The shipped map, resolved against the repository rather than the working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
MAP_PATH = REPO_ROOT / "configs" / "layer_map.yaml"

#: Prefix the floorplan gives every router cell. A reference with this prefix is a route,
#: which is not a device and has no row in the device list.
ROUTE_PREFIX = "ROUTE_"

#: Slack allowed when comparing a drawn box with the manifest's, um. The two are read from
#: the same numbers, so this only absorbs floating-point order.
_UM_TOLERANCE = 1e-3


class SubmissionError(ValueError):
    """The map, the GDS or the manifest cannot be read as these tables need them."""


@dataclass(frozen=True)
class LayerEntry:
    """One layer of the map: what it is called and what it means."""

    name: str
    gds: tuple[int, int]
    purpose: str


@dataclass(frozen=True)
class LayerMap:
    """The parsed map, plus the layers the shuttle reserves for its own frame."""

    name: str
    status: str
    source: str
    layers: dict[tuple[int, int], LayerEntry]
    reserved: dict[tuple[int, int], str]


def load_map(path: str | Path | None = None) -> LayerMap:
    """Read and check the layer map.

    A map that is missing or names the same layer twice is an error, not a default: the
    numbers in it are what a fab etches, and a guess here is worse than a stop.
    """
    card = MAP_PATH if path is None else Path(path)
    if not card.is_file():
        raise SubmissionError(f"layer map not found: {card}")
    try:
        payload = yaml.safe_load(card.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise SubmissionError(f"layer map {card} is not valid YAML: {exc}") from exc
    if not isinstance(payload, dict):
        raise SubmissionError(f"layer map {card} is not a mapping")

    layers: dict[tuple[int, int], LayerEntry] = {}
    try:
        for name, entry in payload["layers"].items():
            if not isinstance(entry, dict):
                raise SubmissionError(f"layer {name!r} is not a mapping")
            gds = _pair(entry["gds"], f"layers.{name}.gds")
            if gds in layers:
                raise SubmissionError(
                    f"layers {layers[gds].name!r} and {name!r} both claim {list(gds)}"
                )
            layers[gds] = LayerEntry(
                name=str(name), gds=gds, purpose=str(entry.get("purpose", ""))
            )
        reserved: dict[tuple[int, int], str] = {}
        for entry in payload.get("reserved") or ():
            gds = _pair(entry["gds"], "reserved.gds")
            if gds in layers:
                raise SubmissionError(
                    f"{list(gds)} is both a design layer and a reserved one"
                )
            reserved[gds] = str(entry.get("purpose", "reserved"))
        return LayerMap(
            name=str(payload["name"]),
            status=str(payload["status"]),
            source=str(payload.get("source", "")),
            layers=layers,
            reserved=reserved,
        )
    except KeyError as exc:
        raise SubmissionError(f"layer map {card} has no {exc.args[0]!r} entry") from exc


def _pair(value: Any, where: str) -> tuple[int, int]:
    """A ``[layer, datatype]`` pair from the map, or a failure naming the entry."""
    if (
        not isinstance(value, list)
        or len(value) != 2
        or not all(isinstance(item, int) and not isinstance(item, bool) for item in value)
    ):
        raise SubmissionError(f"{where} must be [layer, datatype], got {value!r}")
    return (int(value[0]), int(value[1]))


def _top_cell(gds_path: str | Path) -> gdstk.Cell:
    library = gdstk.read_gds(str(gds_path))
    top_level = library.top_level()
    if not top_level:
        raise SubmissionError(f"{gds_path} contains no top-level cell")
    return top_level[0]


def _drawn(top: gdstk.Cell) -> dict[tuple[int, int], int]:
    """Shape count per layer, over the top cell and every cell it references."""
    counts: dict[tuple[int, int], int] = {}
    for polygon in top.get_polygons(depth=None):
        key = (int(polygon.layer), int(polygon.datatype))
        counts[key] = counts.get(key, 0) + 1
    return counts


def _microns(value: float) -> float:
    """A number a fab table can print: 1 nm, which is the grid the GDS is written on."""
    return round(float(value), 3)


def _reference_box(reference: gdstk.Reference) -> list[float]:
    (x0, y0), (x1, y1) = reference.bounding_box()
    return [_microns(x0), _microns(y0), _microns(x1), _microns(y1)]


def _reference_layers(reference: gdstk.Reference) -> list[str]:
    """Layer names a reference draws on, as the map names them, in layer order."""
    seen = sorted(
        {
            (int(polygon.layer), int(polygon.datatype))
            for polygon in reference.cell.get_polygons(depth=None)
        }
    )
    return [f"{layer}/{datatype}" for layer, datatype in seen]


def _devices(top: gdstk.Cell, blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per top-level reference: what it is, where it is, and how big it is."""
    by_name = {str(block["name"]): block for block in blocks}
    rows: list[dict[str, Any]] = []
    for reference in top.references:
        cell = str(reference.cell.name)
        block = by_name.get(cell)
        box = _reference_box(reference)
        rows.append(
            {
                "instance": cell,
                "cell": cell,
                "kind": str(block["kind"]) if block else "route",
                "model": str(block.get("model", "")) if block else "",
                "status": str(block.get("status", "")) if block else "",
                "x_um": _microns(reference.origin[0]),
                "y_um": _microns(reference.origin[1]),
                "x_min_um": box[0],
                "y_min_um": box[1],
                "x_max_um": box[2],
                "y_max_um": box[3],
                "width_um": _microns(box[2] - box[0]),
                "height_um": _microns(box[3] - box[1]),
                "ports": len(block.get("ports") or {}) if block else 0,
                "layers": " ".join(_reference_layers(reference)),
                "in_manifest": block is not None,
            }
        )
    return sorted(rows, key=lambda row: (row["kind"], row["instance"], row["y_um"], row["x_um"]))


def tables(
    gds_path: str | Path, manifest: dict[str, Any], layer_map: LayerMap
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The device rows and the layer rows, as the fab's two tables."""
    top = _top_cell(gds_path)
    drawn = _drawn(top)
    blocks = manifest.get("blocks") or []
    if not blocks:
        raise SubmissionError(
            f"{gds_path}: the manifest carries no blocks; run `pta layout` first"
        )
    devices = _devices(top, blocks)
    layers: list[dict[str, Any]] = []
    for key in sorted(set(drawn) | set(layer_map.layers)):
        entry = layer_map.layers.get(key)
        layers.append(
            {
                "layer": key[0],
                "datatype": key[1],
                "name": entry.name if entry else "",
                "purpose": entry.purpose if entry else "",
                "shapes": drawn.get(key, 0),
                "drawn": key in drawn,
                "mapped": entry is not None,
                "reserved": layer_map.reserved.get(key, ""),
            }
        )
    return devices, layers


def report(
    gds_path: str | Path, manifest: dict[str, Any], layer_map: LayerMap
) -> dict[str, Any]:
    """The two tables and the checks that make them safe to send."""
    top = _top_cell(gds_path)
    drawn = _drawn(top)
    devices, layers = tables(gds_path, manifest, layer_map)
    blocks = manifest.get("blocks") or []

    # A reserved layer is declared, just not a design layer, so it is not unknown.
    unknown = sorted(set(drawn) - set(layer_map.layers) - set(layer_map.reserved))
    unused = sorted(set(layer_map.layers) - set(drawn))
    reserved_used = sorted(set(drawn) & set(layer_map.reserved))
    unnamed = sorted(
        row["instance"]
        for row in devices
        if not row["in_manifest"] and not row["instance"].startswith(ROUTE_PREFIX)
    )
    counts: dict[str, int] = {}
    for row in devices:
        counts[row["instance"]] = counts.get(row["instance"], 0) + 1
    repeated = sorted(name for name, count in counts.items() if count > 1)
    missing = sorted(
        str(block["name"]) for block in blocks if counts.get(str(block["name"])) is None
    )
    portless = sorted(str(block["name"]) for block in blocks if not block.get("ports"))

    # A repeated name is already a failure of its own, and the row it picks would be a
    # guess, so the box comparison skips those names rather than blaming the wrong one.
    boxes = {row["instance"]: row for row in devices if row["in_manifest"]}
    mismatched: list[dict[str, Any]] = []
    for block in blocks:
        row = boxes.get(str(block["name"]))
        if row is None or counts.get(row["instance"], 0) > 1:
            continue
        expected = [float(value) for value in block["bounds_um"]]
        # The manifest records a block's bounds in its own cell, so the reference's box
        # comes back to the same frame before the two are compared.
        drawn_box = [
            row["x_min_um"] - row["x_um"],
            row["y_min_um"] - row["y_um"],
            row["x_max_um"] - row["x_um"],
            row["y_max_um"] - row["y_um"],
        ]
        if any(abs(a - b) > _UM_TOLERANCE for a, b in zip(expected, drawn_box)):
            mismatched.append(
                {"device": row["instance"], "manifest_um": expected, "drawn_um": drawn_box}
            )

    checks = [
        _check(
            "layers",
            not unknown,
            f"{len(drawn)} drawn layer(s) all named in the map"
            if not unknown
            else f"drawn but not in the map: {_layers(unknown)}",
        ),
        _check(
            "reserved_layers",
            not reserved_used,
            "no shuttle layer is drawn on"
            if not reserved_used
            else f"the shuttle's own layers are drawn on: {_layers(reserved_used)}",
        ),
        _check(
            "instances",
            not unnamed,
            f"{len(devices)} top-level reference(s) named" if not unnamed
            else f"references that are neither a device nor a route: {', '.join(unnamed)}",
        ),
        _check(
            "names",
            not repeated,
            "every instance has its own name"
            if not repeated
            else f"names used by more than one instance: {', '.join(repeated)}",
        ),
        _check(
            "manifest_devices",
            not missing,
            f"{len(blocks)} device(s) from the manifest are drawn" if not missing
            else f"in the manifest but not in the GDS: {', '.join(missing)}",
        ),
        _check(
            "dimensions",
            not mismatched,
            "every device's drawn box is its manifest bounds" if not mismatched
            else "drawn box is not the manifest bounds: "
            + ", ".join(item["device"] for item in mismatched),
        ),
        _check(
            "ports",
            not portless,
            "every device has at least one port" if not portless
            else f"devices with no port: {', '.join(portless)}",
        ),
    ]
    failures = [check for check in checks if not check["passes"]]
    return {
        "file": str(gds_path),
        "map": layer_map.name,
        "status": layer_map.status,
        "source": layer_map.source,
        "top_cell": str(top.name),
        "checks": checks,
        "counts": {
            "devices": sum(1 for row in devices if row["in_manifest"]),
            "routes": sum(1 for row in devices if not row["in_manifest"]),
            "instances": len(devices),
            "layers_drawn": len(drawn),
            "layers_mapped": len(layer_map.layers),
            "unused_layers": len(unused),
        },
        "unused_layers": [_layers([key]) for key in unused],
        "failures": failures,
        "devices": devices,
        "layers": layers,
        "passes": not failures,
    }


def _layers(keys: list[tuple[int, int]]) -> str:
    return ", ".join(f"{layer}/{datatype}" for layer, datatype in keys)


def _check(name: str, passes: bool, detail: str) -> dict[str, Any]:
    return {"check": name, "passes": bool(passes), "detail": detail}


def _write_csv(rows: list[dict[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _write_json(payload: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    return path


@dataclass(frozen=True)
class SubmissionResult:
    """The report and the four files it was written to."""

    report: dict[str, Any]
    paths: dict[str, Path]


def run(
    cfg: AcceleratorConfig,
    map_path: str | Path | None = None,
    gds_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
) -> SubmissionResult:
    """Write the layer map and the device list for this build, and check them.

    The defaults are the build's own files, so the tables describe the chip that was just
    drawn. JSON for a checker, CSV for the form a fab sends.
    """
    layer_map = load_map(map_path)
    gds = Path(gds_path) if gds_path is not None else cfg.path("chip_gds")
    manifest_file = Path(manifest_path) if manifest_path is not None else cfg.path("layout")
    if not gds.is_file():
        raise SubmissionError(f"chip GDS not found: {gds}")
    if not manifest_file.is_file():
        raise SubmissionError(f"layout manifest not found: {manifest_file}")
    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SubmissionError(f"{manifest_file} is not valid JSON: {exc}") from exc

    payload = report(gds, manifest, layer_map)
    paths = {
        "device_list": _write_json(payload["devices"], cfg.path("device_list")),
        "device_list_csv": _write_csv(payload["devices"], cfg.path("device_list_csv")),
        "layer_map": _write_json(payload["layers"], cfg.path("layer_map")),
        "layer_map_csv": _write_csv(payload["layers"], cfg.path("layer_map_csv")),
        "report": _write_json(payload, cfg.path("submission")),
    }
    return SubmissionResult(report=payload, paths=paths)


def summarize(payload: dict[str, Any]) -> str:
    """One line for the CLI: what was written and what the checks said."""
    counts = payload["counts"]
    verdict = "PASS" if payload["passes"] else "FAIL"
    return (
        f"{verdict} submission ({payload['status']}): "
        f"{counts['devices']} device(s), {counts['routes']} route(s), "
        f"{counts['layers_drawn']}/{counts['layers_mapped']} layers named, "
        f"{len(payload['failures'])} failed check(s)"
    )
