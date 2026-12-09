"""Electrical DRC and LVS: one deck file, run on the chip's own GDS.

:mod:`pta.drc` measures the optical layers. Nothing measured the layers that carry current —
the TiN heaters, the Au travelling-wave electrodes with their GSG pads, and the passivation
openings over both — so a pad could land on its neighbour, a lead could stop short of the
device it serves, and every existing guard stayed green. That is the gap this module fills,
with the two checks a fab asks for:

* **DRC** — width, space and pad size on each electrical layer, read from
  ``configs/electrical_deck.yaml``. The deck is a file, not constants in Python, because a
  foundry deck is a file: replacing ours is one edit, and ``status: local`` travels with
  every report so a pass cannot be mistaken for a foundry sign-off.
* **LVS** — the drawn metal is turned into a netlist and compared with the one the layout
  declares. Each pad in ``layout_manifest.json`` must sit on its layer, its metal must reach
  the device point the manifest names, two nets may not share one piece of metal, no piece
  of metal may carry no pad, and each pad's passivation opening must match its size. A
  component count alone cannot say any of that: :func:`pta.drc.check_gds` counts nets on the
  optical layer only, and it counts them per cell, so a pad joined to the pad beside it in
  the top cell is invisible to it.

The extraction is deliberately simple, because the layout is: every electrical net here is
one pad, one lead and the device metal it touches, merged. A tree of vias or a shared ground
bus would need a real extractor; when the nets grow, this is the module that grows with them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gdstk
import yaml

from . import drc as drc_module
from .config import AcceleratorConfig

#: The shipped deck. Resolved against the repository, not the working directory, so a run
#: from another folder reports on the same rules the chip was built to.
REPO_ROOT = Path(__file__).resolve().parents[2]
DECK_PATH = REPO_ROOT / "configs" / "electrical_deck.yaml"


class DeckError(ValueError):
    """The deck, the GDS or the manifest cannot be read as this module needs them."""


@dataclass(frozen=True)
class LayerRule:
    """One electrical layer's rules, as the deck states them."""

    name: str
    gds: tuple[int, int]
    purpose: str
    min_width_um: float
    min_space_um: float | None
    min_pad_um: float | None


@dataclass(frozen=True)
class PadRule:
    """The passivation opening over a pad: which layer, what size, how much slack."""

    opening_layer: str
    size_um: float
    tolerance_um: float


@dataclass(frozen=True)
class Deck:
    """The parsed deck: the numbers a foundry file would replace."""

    name: str
    status: str
    source: str
    grid_um: float
    resolution_um: float
    layers: dict[str, LayerRule]
    pad: PadRule
    lvs_layers: tuple[str, ...]


def _number(value: Any, where: str) -> float:
    """A positive number from the deck, or a failure that names the entry."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0.0:
        raise DeckError(f"{where} must be a positive number, got {value!r}")
    return float(value)


def load_deck(path: str | Path | None = None) -> Deck:
    """Read and check the deck file.

    A deck that is missing or half-filled is an error, never a quiet default: the numbers
    are the claim, and a check that ran against guessed numbers is worse than no check.
    """
    card = DECK_PATH if path is None else Path(path)
    if not card.is_file():
        raise DeckError(f"deck not found: {card}")
    try:
        payload = yaml.safe_load(card.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise DeckError(f"deck {card} is not valid YAML: {exc}") from exc
    if not isinstance(payload, dict):
        raise DeckError(f"deck {card} is not a mapping")

    try:
        layers: dict[str, LayerRule] = {}
        for name, entry in payload["drc"]["layers"].items():
            if not isinstance(entry, dict):
                raise DeckError(f"deck layer {name!r} is not a mapping")
            gds = entry["gds"]
            if not isinstance(gds, list) or len(gds) != 2 or not all(
                isinstance(value, int) for value in gds
            ):
                raise DeckError(f"deck layer {name!r}: gds must be [layer, datatype]")
            space = entry.get("min_space_um")
            pad = entry.get("min_pad_um")
            layers[str(name)] = LayerRule(
                name=str(name),
                gds=(int(gds[0]), int(gds[1])),
                purpose=str(entry.get("purpose", name)),
                min_width_um=_number(entry["min_width_um"], f"drc.layers.{name}.min_width_um"),
                min_space_um=None
                if space is None
                else _number(space, f"drc.layers.{name}.min_space_um"),
                min_pad_um=None if pad is None else _number(pad, f"drc.layers.{name}.min_pad_um"),
            )
        pad_entry = payload["pad"]
        deck = Deck(
            name=str(payload["name"]),
            status=str(payload["status"]),
            source=str(payload.get("source", "")),
            grid_um=_number(payload["grid_um"], "grid_um"),
            resolution_um=_number(payload["resolution_um"], "resolution_um"),
            layers=layers,
            pad=PadRule(
                opening_layer=str(pad_entry["opening_layer"]),
                size_um=_number(pad_entry["size_um"], "pad.size_um"),
                tolerance_um=_number(pad_entry["tolerance_um"], "pad.tolerance_um"),
            ),
            lvs_layers=tuple(str(name) for name in payload["lvs"]["layers"]),
        )
    except KeyError as exc:
        raise DeckError(f"deck {card} has no {exc.args[0]!r} entry") from exc

    if not deck.layers:
        raise DeckError(f"deck {card} declares no layers")
    for name in (*deck.lvs_layers, deck.pad.opening_layer):
        if name not in deck.layers:
            raise DeckError(f"deck {card} uses layer {name!r}, which drc.layers does not declare")
    return deck


def _top_cell(gds_path: str | Path) -> gdstk.Cell:
    library = gdstk.read_gds(str(gds_path))
    top_level = library.top_level()
    if not top_level:
        raise DeckError(f"{gds_path} contains no top-level cell")
    return top_level[0]


def _polygons(top: gdstk.Cell, layer: tuple[int, int]) -> list[gdstk.Polygon]:
    """Every polygon of one layer in the top cell, referenced cells included."""
    return list(top.get_polygons(layer=layer[0], datatype=layer[1], depth=None))


def _bbox(polygons: list[gdstk.Polygon]) -> list[float]:
    boxes = [polygon.bounding_box() for polygon in polygons]
    return [
        float(min(box[0][0] for box in boxes)),
        float(min(box[0][1] for box in boxes)),
        float(max(box[1][0] for box in boxes)),
        float(max(box[1][1] for box in boxes)),
    ]


def _width_defects(rule: LayerRule, components: list[gdstk.Polygon], resolution: float):
    """Material narrower than the rule, found by opening at half the width.

    A mean width per component cannot do this job here: a 0.5 um lead welded to a 40 um pad
    reads as one 15 um band, so the defect that matters -- the lead a fab would etch through
    -- disappears into the pad's average. :func:`pta.drc.opening_report` tests every point
    against an inscribed disk of ``w / 2`` instead, and excuses a convex corner only as far
    as its own geometry can reach, so the pad's square is not reported and the thin lead is.
    """
    report = drc_module.opening_report(components, 0.5 * rule.min_width_um, resolution)
    return [
        {
            "kind": "width",
            "layer": rule.name,
            "beyond_corner_um": defect["beyond_corner_um"],
            "area_um2": defect["area_um2"],
            "bbox_um": defect["bbox_um"],
            "rule_um": rule.min_width_um,
        }
        for defect in report["defects"]
    ]


def _space_defects(
    rule: LayerRule, components: list[gdstk.Polygon], resolution: float
) -> list[dict[str, Any]]:
    """Components closer than the space rule, at the closest pair of points.

    Measured after merging, so two pieces that overlap are one component and are reported
    by LVS as a short rather than here as a zero space.
    """
    if rule.min_space_um is None:
        return []
    limit = rule.min_space_um
    defects: list[dict[str, Any]] = []
    boxes = [component.bounding_box() for component in components]
    for index, first in enumerate(components):
        for other in range(index + 1, len(components)):
            second = components[other]
            a, b = boxes[index], boxes[other]
            if a[0][0] - b[1][0] > limit or b[0][0] - a[1][0] > limit:
                continue
            if a[0][1] - b[1][1] > limit or b[0][1] - a[1][1] > limit:
                continue
            distance, location = drc_module.polygon_distance([first], [second])
            if distance < limit - resolution:
                defects.append(
                    {
                        "kind": "space",
                        "layer": rule.name,
                        "measured_um": distance,
                        "rule_um": limit,
                        "location_um": location,
                    }
                )
    return defects


def _pad_size(top: gdstk.Cell, rule: LayerRule, center: tuple[float, float]) -> float | None:
    """Smallest side of the pad square drawn at ``center``, or ``None`` if no metal is there.

    The pad is the largest polygon of the layer that contains the point: the lead shapes
    that meet it are smaller and lie on its edge, so this reads the pad and not the lead.
    """
    candidates = [
        polygon
        for polygon in _polygons(top, rule.gds)
        if gdstk.inside([center], [polygon])[0]
    ]
    if not candidates:
        return None
    box = max(candidates, key=lambda polygon: polygon.area()).bounding_box()
    return min(box[1][0] - box[0][0], box[1][1] - box[0][1])


def drc_report(gds_path: str | Path, deck: Deck) -> dict[str, Any]:
    """Width, space and pad size on every layer the deck declares."""
    top = _top_cell(gds_path)
    reports: dict[str, Any] = {}
    defects: list[dict[str, Any]] = []
    for rule in deck.layers.values():
        drawn = _polygons(top, rule.gds)
        components = drc_module.merge(drawn)
        layer_defects = _width_defects(rule, components, deck.resolution_um)
        layer_defects += _space_defects(rule, components, deck.resolution_um)
        # Band width is reported beside the opening count because it is the one number a
        # reader can compare with a drawn lead; the rule itself is enforced by the opening.
        band = min(
            (drc_module.band_width([component]) for component in components), default=0.0
        )
        spaces = []
        for index, first in enumerate(components):
            for second in components[index + 1 :]:
                distance, _ = drc_module.polygon_distance([first], [second])
                spaces.append(distance)
        reports[rule.name] = {
            "gds": list(rule.gds),
            "purpose": rule.purpose,
            "polygons": len(drawn),
            "components": len(components),
            "width_method": "opening at w/2, convex corners excused",
            "measured_min_band_um": band if components else None,
            "measured_min_space_um": min(spaces) if spaces else None,
            "width_rule_um": rule.min_width_um,
            "space_rule_um": rule.min_space_um,
            "pad_rule_um": rule.min_pad_um,
            "defects": layer_defects,
            "count": len(layer_defects),
        }
        defects.extend(layer_defects)
    return {
        "file": str(gds_path),
        "deck": deck.name,
        "status": deck.status,
        "source": deck.source,
        "grid_um": deck.grid_um,
        "resolution_um": deck.resolution_um,
        "layers": reports,
        "defects": defects,
        "count": len(defects),
        "passes": not defects,
    }


def _component_at(components: list[gdstk.Polygon], point: tuple[float, float]) -> int | None:
    for index, component in enumerate(components):
        if gdstk.inside([point], [component])[0]:
            return index
    return None


def _opening_size(
    top: gdstk.Cell, rule: LayerRule, center: tuple[float, float]
) -> float | None:
    """Smallest side of the opening at ``center``, or ``None`` if the pad is covered."""
    candidates = [
        polygon
        for polygon in _polygons(top, rule.gds)
        if gdstk.inside([center], [polygon])[0]
    ]
    if not candidates:
        return None
    box = max(candidates, key=lambda polygon: polygon.area()).bounding_box()
    return min(box[1][0] - box[0][0], box[1][1] - box[0][1])


def lvs_report(
    gds_path: str | Path, deck: Deck, manifest: dict[str, Any]
) -> dict[str, Any]:
    """The netlist drawn in metal, compared with the one the layout declares.

    Four mismatches are reported per layer: a pad with no metal, a pad whose metal does not
    reach the device point the manifest names, one piece of metal carrying two nets (a
    short), and a piece of metal carrying no net (floating metal, which a fab etches but
    cannot contact). The opening over each pad is checked on its own layer, because a pad
    with its passivation intact cannot be bonded to.
    """
    terminals = manifest.get("terminals") or []
    nets = manifest.get("nets") or []
    if not terminals:
        raise DeckError(f"{gds_path}: the manifest carries no terminals; run `pta layout` first")
    if not nets:
        raise DeckError(f"{gds_path}: the manifest carries no nets; run `pta layout` first")

    net_of_pad: dict[str, str] = {}
    for net in nets:
        for pad in net.get("pads") or ():
            net_of_pad[str(pad)] = str(net["name"])

    top = _top_cell(gds_path)
    opening_rule = deck.layers[deck.pad.opening_layer]
    reports: dict[str, Any] = {}
    defects: list[dict[str, Any]] = []
    pads_labelled = 0
    for name in deck.lvs_layers:
        rule = deck.layers[name]
        components = drc_module.merge(_polygons(top, rule.gds))
        layer_defects: list[dict[str, Any]] = []
        claimed: dict[int, list[str]] = {}
        pads = [terminal for terminal in terminals if terminal.get("layer") == name]
        for terminal in pads:
            pad = str(terminal["name"])
            center = tuple(float(value) for value in terminal["center_um"])
            index = _component_at(components, center)
            if index is None:
                layer_defects.append({"kind": "pad_missing_metal", "layer": name, "pad": pad})
                continue
            claimed.setdefault(index, []).append(pad)
            pads_labelled += 1
            attach = tuple(float(value) for value in terminal["attach_um"])
            if _component_at(components, attach) != index:
                layer_defects.append(
                    {
                        "kind": "pad_not_connected",
                        "layer": name,
                        "pad": pad,
                        "device": terminal.get("anchor"),
                        "attach_um": list(attach),
                    }
                )
            if rule.min_pad_um is not None:
                size = _pad_size(top, rule, center)
                if size is None or size < rule.min_pad_um - deck.resolution_um:
                    layer_defects.append(
                        {
                            "kind": "pad",
                            "layer": name,
                            "pad": pad,
                            "measured_um": size,
                            "rule_um": rule.min_pad_um,
                        }
                    )
            opening = _opening_size(top, opening_rule, center)
            if opening is None:
                layer_defects.append(
                    {"kind": "opening_missing", "layer": name, "pad": pad}
                )
            elif abs(opening - deck.pad.size_um) > deck.pad.tolerance_um:
                layer_defects.append(
                    {
                        "kind": "opening_mismatch",
                        "layer": name,
                        "pad": pad,
                        "measured_um": opening,
                        "expected_um": deck.pad.size_um,
                    }
                )

        for index, holders in claimed.items():
            owners = sorted({net_of_pad.get(pad, f"UNNETTED_{pad}") for pad in holders})
            if len(owners) > 1:
                layer_defects.append(
                    {
                        "kind": "short",
                        "layer": name,
                        "nets": owners,
                        "pads": sorted(holders),
                        "bbox_um": _bbox([components[index]]),
                    }
                )
        for index, component in enumerate(components):
            if index not in claimed:
                layer_defects.append(
                    {
                        "kind": "floating_metal",
                        "layer": name,
                        "area_um2": float(component.area()),
                        "bbox_um": _bbox([component]),
                    }
                )

        reports[name] = {
            "gds": list(rule.gds),
            "purpose": rule.purpose,
            "components": len(components),
            "pads": len(pads),
            "nets": len({net_of_pad[pad] for pad in net_of_pad if pad in
                         {str(terminal["name"]) for terminal in pads}}),
            "defects": layer_defects,
            "count": len(layer_defects),
        }
        defects.extend(layer_defects)

    return {
        "file": str(gds_path),
        "deck": deck.name,
        "status": deck.status,
        "source": deck.source,
        "layers": reports,
        "nets_expected": len(nets),
        "pads_checked": sum(len(net.get("pads") or ()) for net in nets),
        "pads_labelled": pads_labelled,
        "defects": defects,
        "count": len(defects),
        "passes": not defects,
    }


@dataclass(frozen=True)
class DeckResult:
    """Both reports and the files they were written to, so a caller need not re-read them."""

    drc: dict[str, Any]
    lvs: dict[str, Any]
    drc_path: Path
    lvs_path: Path


def _write(payload: dict[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    return target


def run(
    cfg: AcceleratorConfig,
    deck_path: str | Path | None = None,
    gds_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
) -> DeckResult:
    """Run the deck on the chip and write both reports, returning their paths.

    The defaults are the build's own files, so ``pta deck`` after ``pta layout`` checks the
    chip that was just drawn rather than whatever copy happens to be in the folder.
    """
    deck = load_deck(deck_path)
    gds = Path(gds_path) if gds_path is not None else cfg.path("chip_gds")
    manifest_file = Path(manifest_path) if manifest_path is not None else cfg.path("layout")
    if not gds.is_file():
        raise DeckError(f"chip GDS not found: {gds}")
    if not manifest_file.is_file():
        raise DeckError(f"layout manifest not found: {manifest_file}")
    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DeckError(f"{manifest_file} is not valid JSON: {exc}") from exc

    electrical = drc_report(gds, deck)
    netlist = lvs_report(gds, deck, manifest)
    return DeckResult(
        drc=electrical,
        lvs=netlist,
        drc_path=_write(electrical, cfg.path("deck_drc")),
        lvs_path=_write(netlist, cfg.path("deck_lvs")),
    )


def describe(defect: dict[str, Any]) -> str:
    """One line of the finding, from the fields the report already carries.

    A count cannot be fixed from; a line has to say which pad, which net or how far short.
    """
    kind = defect["kind"]
    if kind == "width":
        return (
            f"{defect['area_um2']:.2f} um2 narrower than {defect['rule_um']:.3f} um, "
            f"{defect['beyond_corner_um']:.3f} um past any corner"
        )
    if kind == "space":
        return f"{defect['measured_um']:.3f} um < {defect['rule_um']:.3f} um"
    if kind in ("pad", "opening_mismatch"):
        expected = defect.get("expected_um", defect.get("rule_um"))
        measured = "missing" if defect.get("measured_um") is None else (
            f"{defect['measured_um']:.3f} um"
        )
        return f"{defect['pad']}: {measured}, expected {expected:.3f} um"
    if kind == "pad_missing_metal":
        return f"{defect['pad']}: no metal at the pad centre"
    if kind == "pad_not_connected":
        return f"{defect['pad']}: metal does not reach {defect.get('device')}"
    if kind == "opening_missing":
        return f"{defect['pad']}: no passivation opening"
    if kind == "short":
        return f"{', '.join(defect['nets'])} share one piece of metal ({len(defect['pads'])} pads)"
    if kind == "floating_metal":
        return f"{defect['area_um2']:.1f} um2 of metal carries no pad"
    return kind


def summarize(drc: dict[str, Any], lvs: dict[str, Any]) -> str:
    """One line per check, for the CLI."""
    def verdict(report: dict[str, Any]) -> str:
        return "PASS" if report["passes"] else "FAIL"

    return (
        f"{verdict(drc)} drc {drc['deck']} ({drc['status']}): "
        f"{drc['count']} defect(s) | "
        f"{verdict(lvs)} lvs: {lvs['count']} mismatch(es), "
        f"{lvs['pads_labelled']}/{lvs['pads_checked']} pads, "
        f"{lvs['nets_expected']} net(s) expected"
    )
