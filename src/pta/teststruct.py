"""Optical test structures: what the die carries so the process can be measured.

A layout of circuitry alone cannot report what a fab did to it. A ring monitor turns a
linewidth or thickness shift into a resonance shift, two or more cutback guides turn loss
into a slope against length, a kerf pair shows whether the etch stopped short of the drawn
gap, and alignment marks let a mask aligner find the die. None of that is circuitry, and
none of it is a note: ``pta test-structures`` draws it on one block beside the die, writes
``pta_test_structures.gds``, and checks the drawing against ``configs/test_structures.yaml``:

* **rings** — each monitor is one closed annulus of the card's radius and width, with its
  buses the card's gap away.
* **cutbacks** — each guide is one rectangle of the card's length and width, and the lengths
  increase, so loss against length has a slope.
* **kerfs** — each pair is two lines the card's gap apart and the card's length long.
* **marks** — the card's count of crosses, each the card's size, mirrored about the block.
* **slots** — every structure fits its own slot and no two structures overlap.
* **layers** — the block draws only the card's layers, each named in the layer map, and
  never on a layer the shuttle reserves.
* **fit** — the block keeps its lane to the die, does not overlap it, and die + lane + block
  fits the field the frame card places the die in.

``status: local`` travels with the report, as it does for the frame and the electrical deck:
these numbers are ours. The report says what the mask contains; it says nothing about what
a fab will measure, and it does not make the monitors readable — a ring with no heater and
no detector reports no resonance until something measures it.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gdstk
import yaml

from . import frame as frame_module
from .config import AcceleratorConfig
from .submission import SubmissionError, load_map

#: The shipped card. Resolved against the repository, not the working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
CARD_PATH = REPO_ROOT / "configs" / "test_structures.yaml"

#: The layer a shuttle reserves for its own frame, scribe lane and alignment marks.
RESERVED_LAYER = (0, 0)

#: Slack when comparing a drawn rectangle with the card's figure, um: both come from the
#: same arithmetic, so this only absorbs the GDS grid rounding.
_UM_TOLERANCE = 1e-3

#: Slack on a ring's radius, width and bus gap, um. The annulus is a polygon, so its drawn
#: radius is up to the tessellation tolerance (0.01 um) short of the circle it stands for.
_RING_TOLERANCE = 0.05


class TestStructureError(ValueError):
    """The card, the frame report or the drawings cannot be read as this module needs them."""


@dataclass(frozen=True)
class RingRule:
    """One ring monitor: where the ring is, how wide it is, and its gap to each bus."""

    name: str
    radius_um: float
    width_um: float
    gap_um: float


@dataclass(frozen=True)
class CutbackRule:
    """One cutback guide: a straight length of the card's waveguide width."""

    name: str
    length_um: float


@dataclass(frozen=True)
class KerfRule:
    """One kerf pair: two lines this far apart, for the etch that stops short."""

    name: str
    length_um: float
    gap_um: float


@dataclass(frozen=True)
class SlotGrid:
    """The block's slot grid: one structure per slot, filled left to right, top to bottom."""

    width_um: float
    height_um: float
    gap_um: float
    columns: int
    margin_um: float


@dataclass(frozen=True)
class MarkRule:
    """The alignment marks: a cross at each corner, inset from the block edge."""

    count: int
    cross_um: float
    line_um: float
    inset_um: float


@dataclass(frozen=True)
class TestCard:
    """The parsed card: the numbers a foundry's test-structure rules would replace."""

    name: str
    status: str
    source: str
    block_um: tuple[float, float]
    lane_um: float
    width_um: float
    bus_um: float
    slot: SlotGrid
    marks: MarkRule
    rings: tuple[RingRule, ...]
    cutbacks: tuple[CutbackRule, ...]
    kerfs: tuple[KerfRule, ...]
    layers: dict[str, tuple[int, int]]


def _number(value: Any, where: str) -> float:
    """A positive number from the card, or a failure that names the entry."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0.0:
        raise TestStructureError(f"{where} must be a positive number, got {value!r}")
    return float(value)


def _gds(value: Any, where: str) -> tuple[int, int]:
    """A ``[layer, datatype]`` pair from the card, or a failure naming the entry."""
    if (
        not isinstance(value, list)
        or len(value) != 2
        or not all(isinstance(item, int) and not isinstance(item, bool) for item in value)
    ):
        raise TestStructureError(f"{where} must be [layer, datatype], got {value!r}")
    return (int(value[0]), int(value[1]))


def _entries(payload: Any, where: str) -> list[dict[str, Any]]:
    if not isinstance(payload, list) or not payload:
        raise TestStructureError(f"{where} must be a non-empty list")
    for entry in payload:
        if not isinstance(entry, dict):
            raise TestStructureError(f"every entry of {where} must be a mapping")
    return [dict(entry) for entry in payload]


def load_card(path: str | Path | None = None) -> TestCard:
    """Read and check the card.

    A card that is missing or half-filled is an error, never a quiet default, and the same
    goes for a layer the block may not draw on: a mark on the layer the shuttle reserves
    would collide with its own, so that is refused here rather than only reported.
    """
    card = CARD_PATH if path is None else Path(path)
    if not card.is_file():
        raise TestStructureError(f"test structure card not found: {card}")
    try:
        payload = yaml.safe_load(card.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise TestStructureError(f"card {card} is not valid YAML: {exc}") from exc
    if not isinstance(payload, dict):
        raise TestStructureError(f"card {card} is not a mapping")

    try:
        block = payload["block_um"]
        if not isinstance(block, list) or len(block) != 2:
            raise TestStructureError("block_um must be [width, height]")
        slot = payload["slot"]
        marks = payload["marks"]
        columns = slot["columns"]
        if isinstance(columns, bool) or not isinstance(columns, int) or columns < 1:
            raise TestStructureError(f"slot.columns must be a whole number, got {columns!r}")
        count = marks["count"]
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise TestStructureError(f"marks.count must be a whole number, got {count!r}")
        rings = tuple(
            RingRule(
                name=str(entry["name"]),
                radius_um=_number(entry["radius_um"], f"rings.{entry['name']}.radius_um"),
                width_um=_number(entry["width_um"], f"rings.{entry['name']}.width_um"),
                gap_um=_number(entry["gap_um"], f"rings.{entry['name']}.gap_um"),
            )
            for entry in _entries(payload["rings"], "rings")
        )
        cutbacks = tuple(
            CutbackRule(
                name=str(entry["name"]),
                length_um=_number(entry["length_um"], f"cutbacks.{entry['name']}.length_um"),
            )
            for entry in _entries(payload["cutbacks"], "cutbacks")
        )
        kerfs = tuple(
            KerfRule(
                name=str(entry["name"]),
                length_um=_number(entry["length_um"], f"kerfs.{entry['name']}.length_um"),
                gap_um=_number(entry["gap_um"], f"kerfs.{entry['name']}.gap_um"),
            )
            for entry in _entries(payload["kerfs"], "kerfs")
        )
        parsed = TestCard(
            name=str(payload["name"]),
            status=str(payload["status"]),
            source=str(payload.get("source", "")),
            block_um=(
                _number(block[0], "block_um[0]"),
                _number(block[1], "block_um[1]"),
            ),
            lane_um=_number(payload["lane_um"], "lane_um"),
            width_um=_number(payload["width_um"], "width_um"),
            bus_um=_number(payload["bus_um"], "bus_um"),
            slot=SlotGrid(
                width_um=_number(slot["width_um"], "slot.width_um"),
                height_um=_number(slot["height_um"], "slot.height_um"),
                gap_um=_number(slot["gap_um"], "slot.gap_um"),
                columns=columns,
                margin_um=_number(slot["margin_um"], "slot.margin_um"),
            ),
            marks=MarkRule(
                count=count,
                cross_um=_number(marks["cross_um"], "marks.cross_um"),
                line_um=_number(marks["line_um"], "marks.line_um"),
                inset_um=_number(marks["inset_um"], "marks.inset_um"),
            ),
            rings=rings,
            cutbacks=cutbacks,
            kerfs=kerfs,
            layers={
                str(name): _gds(value, f"layers.{name}")
                for name, value in payload["layers"].items()
            },
        )
    except KeyError as exc:
        raise TestStructureError(f"card {card} has no {exc.args[0]!r} entry") from exc

    for name in ("core", "mark"):
        if name not in parsed.layers:
            raise TestStructureError(f"card {card} declares no {name!r} layer")
    drawn = list(parsed.layers.values())
    if len(set(drawn)) != len(drawn):
        raise TestStructureError(f"card {card} gives two parts of the block one layer: {drawn}")
    if RESERVED_LAYER in drawn:
        raise TestStructureError(
            f"card {card} puts a structure on {list(RESERVED_LAYER)}, the layer a shuttle "
            "reserves for its own frame and alignment marks"
        )
    for ring in parsed.rings:
        if ring.radius_um <= 0.5 * ring.width_um:
            raise TestStructureError(
                f"ring {ring.name!r} is {ring.width_um} um wide at a {ring.radius_um} um "
                "radius: the band would close on itself"
            )
    names = [ring.name for ring in parsed.rings]
    names += [guide.name for guide in parsed.cutbacks]
    names += [kerf.name for kerf in parsed.kerfs]
    if len(set(names)) != len(names):
        raise TestStructureError(f"card {card} gives two structures one name: {names}")
    return parsed


def plan(card: TestCard) -> dict[str, Any]:
    """The slots and the mark positions, from the card alone.

    One chain again: the slot grid fills the block from its lower-left corner, and the marks
    sit in the corners the margin keeps clear. A change to a card number moves the rest with
    it, which is what makes the report a check of the card and not of a second arithmetic.
    """
    slot = card.slot
    block_w, block_h = card.block_um
    order = [("ring", ring.name) for ring in card.rings]
    order += [("cutback", guide.name) for guide in card.cutbacks]
    order += [("kerf", kerf.name) for kerf in card.kerfs]
    slots: list[dict[str, Any]] = []
    for index, (kind, name) in enumerate(order):
        row, column = divmod(index, slot.columns)
        x0 = slot.margin_um + column * (slot.width_um + slot.gap_um)
        y_top = block_h - slot.margin_um - row * (slot.height_um + slot.gap_um)
        y0 = y_top - slot.height_um
        slots.append(
            {
                "name": name,
                "kind": kind,
                "slot_um": [x0, y0, x0 + slot.width_um, y0 + slot.height_um],
                "centre_um": [x0 + 0.5 * slot.width_um, y0 + 0.5 * slot.height_um],
            }
        )
    half = 0.5 * card.marks.cross_um
    inset = card.marks.inset_um + half
    corners = [
        (inset, inset),
        (block_w - inset, inset),
        (inset, block_h - inset),
        (block_w - inset, block_h - inset),
    ]
    marks = [
        {"name": f"ALIGN_MARK_{index + 1}", "centre_um": [x, y]}
        for index, (x, y) in enumerate(corners[: card.marks.count])
    ]
    return {"block_um": [block_w, block_h], "slots": slots, "marks": marks}


def _rect(
    x0: float, y0: float, x1: float, y1: float, layer: tuple[int, int]
) -> gdstk.Polygon:
    return gdstk.rectangle((x0, y0), (x1, y1), layer=layer[0], datatype=layer[1])


def _ring_cell(card: TestCard, ring: RingRule) -> gdstk.Cell:
    """One monitor: the annulus and its two buses, centred on the slot."""
    core = card.layers["core"]
    cell = gdstk.Cell(ring.name)
    outer = ring.radius_um + 0.5 * ring.width_um
    cell.add(
        gdstk.ellipse(
            (0.0, 0.0),
            outer,
            inner_radius=ring.radius_um - 0.5 * ring.width_um,
            layer=core[0],
            datatype=core[1],
        )
    )
    for sign in (-1.0, 1.0):
        near = sign * (outer + ring.gap_um)
        far = sign * (outer + ring.gap_um + card.width_um)
        cell.add(_rect(-card.bus_um, min(near, far), card.bus_um, max(near, far), core))
    return cell


def _cutback_cell(card: TestCard, guide: CutbackRule) -> gdstk.Cell:
    """One straight guide, centred on the slot: its length is the whole of what it tests."""
    cell = gdstk.Cell(guide.name)
    half_length = 0.5 * guide.length_um
    half_width = 0.5 * card.width_um
    cell.add(_rect(-half_length, -half_width, half_length, half_width, card.layers["core"]))
    return cell


def _kerf_cell(card: TestCard, kerf: KerfRule) -> gdstk.Cell:
    """Two lines a card-gap apart, centred on the slot."""
    cell = gdstk.Cell(kerf.name)
    half_length = 0.5 * kerf.length_um
    half_gap = 0.5 * kerf.gap_um
    for sign in (-1.0, 1.0):
        near = sign * half_gap
        far = sign * (half_gap + card.width_um)
        cell.add(
            _rect(-half_length, min(near, far), half_length, max(near, far), card.layers["core"])
        )
    return cell


def _mark_cell(card: TestCard, name: str) -> gdstk.Cell:
    """One cross: two bars, centred on the slot."""
    cell = gdstk.Cell(name)
    half = 0.5 * card.marks.cross_um
    half_line = 0.5 * card.marks.line_um
    layer = card.layers["mark"]
    cell.add(_rect(-half, -half_line, half, half_line, layer))
    cell.add(_rect(-half_line, -half, half_line, half, layer))
    return cell


def build(card: TestCard, layout: dict[str, Any], out_path: str | Path) -> Path:
    """Write ``pta_test_structures.gds``: one cell per structure under one top cell."""
    # The slot grid names the structures in the same order :func:`plan` laid them out, so a
    # structure cell is built once and referenced at its slot's centre.
    by_name = {ring.name: _ring_cell(card, ring) for ring in card.rings}
    by_name.update({guide.name: _cutback_cell(card, guide) for guide in card.cutbacks})
    by_name.update({kerf.name: _kerf_cell(card, kerf) for kerf in card.kerfs})
    for mark in layout["marks"]:
        by_name[mark["name"]] = _mark_cell(card, mark["name"])

    placed = [(by_name[slot["name"]], slot["centre_um"]) for slot in layout["slots"]]
    placed += [(by_name[mark["name"]], mark["centre_um"]) for mark in layout["marks"]]

    top = gdstk.Cell("TEST_STRUCTURES")
    library = gdstk.Library()
    library.add(top)
    for cell, centre in placed:
        library.add(cell)
        top.add(gdstk.Reference(cell, origin=(centre[0], centre[1])))
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    library.write_gds(str(target))
    return target


def _box(polygons: list[gdstk.Polygon]) -> tuple[float, float, float, float]:
    boxes = [polygon.bounding_box() for polygon in polygons]
    return (
        float(min(box[0][0] for box in boxes)),
        float(min(box[0][1] for box in boxes)),
        float(max(box[1][0] for box in boxes)),
        float(max(box[1][1] for box in boxes)),
    )


def _overlaps(first, second: tuple[float, float, float, float], tolerance: float = 1e-6) -> bool:
    """True when two boxes share positive area, so touching edges do not count."""
    return (
        first[0] < second[2] - tolerance
        and second[0] < first[2] - tolerance
        and first[1] < second[3] - tolerance
        and second[1] < first[3] - tolerance
    )


def _check(name: str, passes: bool, detail: str) -> dict[str, Any]:
    return {"check": name, "passes": bool(passes), "detail": detail}


def _top_cell(gds_path: str | Path) -> gdstk.Cell:
    library = gdstk.read_gds(str(gds_path))
    top_level = library.top_level()
    if not top_level:
        raise TestStructureError(f"{gds_path} contains no top-level cell")
    return top_level[0]


def _structure_polygons(top: gdstk.Cell) -> dict[str, list[gdstk.Polygon]]:
    """Every referenced cell's polygons, in the cell's own frame."""
    return {
        str(reference.cell.name): list(reference.cell.get_polygons(depth=None))
        for reference in top.references
    }


def _measure_ring(
    card: TestCard, ring: RingRule, polygons: dict[str, list[gdstk.Polygon]]
) -> tuple[dict[str, Any], list[str]]:
    """What the ring monitor is drawn as: radius, width and bus gap, against the card."""
    shapes = polygons.get(ring.name) or []
    core = [
        polygon
        for polygon in shapes
        if (int(polygon.layer), int(polygon.datatype)) == card.layers["core"]
    ]
    if not core:
        return {}, [f"{ring.name}: no waveguide drawn"]
    # The annulus is a tessellated circle, so it carries many vertices; a bus is a rectangle
    # with four. Area is no guide: a 600 x 0.8 um bus is larger than a 10 um ring. The GDS
    # writer may split a tessellated circle at its seam, so the pieces are summed, which is
    # also what proves the band is continuous around the ring.
    ring_shapes = [polygon for polygon in core if len(polygon.points) > 4]
    buses = [polygon for polygon in core if len(polygon.points) <= 4]
    if not ring_shapes:
        return {}, [f"{ring.name}: no ring drawn, only straight shapes"]
    boxes = [polygon.bounding_box() for polygon in ring_shapes]
    box = (
        min(edge[0][0] for edge in boxes),
        min(edge[0][1] for edge in boxes),
        max(edge[1][0] for edge in boxes),
        max(edge[1][1] for edge in boxes),
    )
    outer = 0.5 * (box[2] - box[0])
    area = sum(float(polygon.area()) for polygon in ring_shapes)
    inner = math.sqrt(max(outer * outer - area / math.pi, 0.0))
    radius = 0.5 * (outer + inner)
    width = outer - inner
    gaps: list[float] = []
    for bus in buses:
        bus_box = bus.bounding_box()
        if bus_box[1][1] <= box[1]:
            gaps.append(box[1] - bus_box[1][1])
        elif bus_box[0][1] >= box[3]:
            gaps.append(bus_box[0][1] - box[3])
    gap = min(gaps) if gaps else float("nan")
    measured = {"radius_um": radius, "width_um": width, "gap_um": gap, "buses": len(gaps)}
    problems = []
    if len(buses) != 2:
        problems.append(f"{ring.name}: {len(buses)} bus(es), a monitor has two")
    if abs(radius - ring.radius_um) > _RING_TOLERANCE:
        problems.append(
            f"{ring.name}: radius {radius:.3f} um, the card draws {ring.radius_um:.3f} um"
        )
    if abs(width - ring.width_um) > _RING_TOLERANCE:
        problems.append(
            f"{ring.name}: ring {width:.3f} um wide, the card draws {ring.width_um:.3f} um"
        )
    if abs(gap - ring.gap_um) > _RING_TOLERANCE:
        problems.append(f"{ring.name}: bus gap {gap:.3f} um, the card draws {ring.gap_um:.3f} um")
    return measured, problems


def _measure_kerf(
    card: TestCard, kerf: KerfRule, polygons: dict[str, list[gdstk.Polygon]]
) -> tuple[dict[str, Any], list[str]]:
    """What a kerf pair is drawn as: the distance between its two lines, and their length."""
    shapes = polygons.get(kerf.name) or []
    core = [
        polygon
        for polygon in shapes
        if (int(polygon.layer), int(polygon.datatype)) == card.layers["core"]
    ]
    if len(core) != 2:
        return {}, [f"{kerf.name}: {len(core)} line(s), a kerf pair has two"]
    boxes = sorted((polygon.bounding_box() for polygon in core), key=lambda box: box[0][1])
    gap = boxes[1][0][1] - boxes[0][1][1]
    length = min(box[1][0] - box[0][0] for box in boxes)
    measured = {"gap_um": gap, "length_um": length}
    problems = []
    if abs(gap - kerf.gap_um) > _UM_TOLERANCE:
        problems.append(f"{kerf.name}: {gap:.3f} um apart, the card draws {kerf.gap_um:.3f} um")
    if abs(length - kerf.length_um) > _UM_TOLERANCE:
        problems.append(
            f"{kerf.name}: {length:.3f} um long, the card draws {kerf.length_um:.3f} um"
        )
    return measured, problems


def report(
    card: TestCard,
    gds_path: str | Path,
    die_um: tuple[float, float, float, float],
    field_um: tuple[float, float],
    layer_map=None,
) -> dict[str, Any]:
    """The block as drawn, against the card, laid beside the die in the shuttle's field."""
    layout = plan(card)
    top = _top_cell(gds_path)
    polygons = _structure_polygons(top)
    shapes = list(top.get_polygons(depth=None))
    if layer_map is None:
        try:
            layer_map = load_map()
        except SubmissionError as exc:
            raise TestStructureError(f"layer map unreadable: {exc}") from exc
    drawn = sorted({(int(polygon.layer), int(polygon.datatype)) for polygon in shapes})

    # -- rings: one closed band each, at the card's radius and width -------------
    rings = {}
    ring_problems: list[str] = []
    for ring in card.rings:
        measured, problems = _measure_ring(card, ring, polygons)
        rings[ring.name] = measured
        ring_problems += problems
    absent = [ring.name for ring in card.rings if not polygons.get(ring.name)]
    ring_problems += [f"{name}: not drawn" for name in absent]
    radii = ", ".join(f"{ring.radius_um:.3f}" for ring in card.rings)
    ring_check = _check(
        "rings",
        not ring_problems,
        "; ".join(ring_problems[:3])
        if ring_problems
        else f"{len(card.rings)} monitor(s), radii {radii} um, "
        f"rings {card.rings[0].width_um:.3f} um wide, bus gap {card.rings[0].gap_um:.3f} um",
    )

    # -- cutbacks: the card's lengths, increasing, so loss has a slope ----------
    lengths: list[float] = []
    cutback_problems: list[str] = []
    for guide in card.cutbacks:
        shapes_of = [
            polygon
            for polygon in polygons.get(guide.name) or []
            if (int(polygon.layer), int(polygon.datatype)) == card.layers["core"]
        ]
        if len(shapes_of) != 1:
            cutback_problems.append(
                f"{guide.name}: {len(shapes_of)} shape(s), a guide is one rectangle"
            )
            continue
        box = shapes_of[0].bounding_box()
        length = box[1][0] - box[0][0]
        height = box[1][1] - box[0][1]
        lengths.append(length)
        if abs(length - guide.length_um) > _UM_TOLERANCE:
            cutback_problems.append(
                f"{guide.name}: {length:.3f} um long, the card draws {guide.length_um:.3f} um"
            )
        if abs(height - card.width_um) > _UM_TOLERANCE:
            cutback_problems.append(
                f"{guide.name}: {height:.3f} um wide, the card draws {card.width_um:.3f} um"
            )
    if len(lengths) == len(card.cutbacks) and any(
        later <= earlier for earlier, later in zip(lengths, lengths[1:])
    ):
        cutback_problems.append(
            f"lengths {', '.join(f'{value:.0f}' for value in lengths)} um do not increase: "
            "loss against length has no slope"
        )
    cutback_check = _check(
        "cutbacks",
        not cutback_problems,
        "; ".join(cutback_problems[:3])
        if cutback_problems
        else f"{len(lengths)} guide(s), "
        + ", ".join(f"{value:.0f}" for value in lengths)
        + f" um long, {card.width_um:.3f} um wide, so loss against length has a slope",
    )

    # -- kerfs: two lines the card's gap apart ---------------------------------
    kerfs = {}
    kerf_problems: list[str] = []
    for kerf in card.kerfs:
        measured, problems = _measure_kerf(card, kerf, polygons)
        kerfs[kerf.name] = measured
        kerf_problems += problems
    kerf_check = _check(
        "kerfs",
        not kerf_problems,
        "; ".join(kerf_problems[:3])
        if kerf_problems
        else f"{len(card.kerfs)} pair(s), gaps "
        + ", ".join(f"{kerf.gap_um:.3f}" for kerf in card.kerfs)
        + " um",
    )

    # -- marks: the card's count of crosses, each the card's size, mirrored -----
    mark_problems: list[str] = []
    centres: list[tuple[float, float]] = []
    block_w, block_h = card.block_um
    # The boxes are the references' own, so a mark drawn off its corner is reported too.
    placed_marks = {
        str(reference.cell.name): reference.bounding_box() for reference in top.references
    }
    for mark in layout["marks"]:
        placed = placed_marks.get(mark["name"])
        if placed is None:
            mark_problems.append(f"{mark['name']}: not drawn")
            continue
        box = (placed[0][0], placed[0][1], placed[1][0], placed[1][1])
        centres.append((0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])))
        for span, wanted in ((box[2] - box[0], card.marks.cross_um), (box[3] - box[1], card.marks.cross_um)):
            if abs(span - wanted) > _UM_TOLERANCE:
                mark_problems.append(f"{mark['name']}: {span:.3f} um across, the card draws {wanted:.3f} um")
                break
    if len(centres) == len(layout["marks"]):
        for x, y in centres:
            mirrored = (block_w - x, block_h - y)
            if not any(
                abs(mirrored[0] - other_x) <= _UM_TOLERANCE
                and abs(mirrored[1] - other_y) <= _UM_TOLERANCE
                for other_x, other_y in centres
            ):
                mark_problems.append(
                    f"mark at {x:.1f}, {y:.1f} um has no counterpart at "
                    f"{mirrored[0]:.1f}, {mirrored[1]:.1f} um"
                )
                break
    mark_check = _check(
        "marks",
        not mark_problems,
        "; ".join(mark_problems[:3])
        if mark_problems
        else f"{len(centres)} cross(es), {card.marks.cross_um:.3f} um across, "
        f"{card.marks.line_um:.3f} um line, mirrored about the block",
    )

    # -- slots: every structure in its own slot, no two on top of each other ----
    placement = {slot["name"]: slot for slot in layout["slots"]}
    placed: list[tuple[str, tuple[float, float, float, float]]] = []
    slot_problems: list[str] = []
    for name, slot in placement.items():
        shapes_of = polygons.get(name) or []
        if not shapes_of:
            continue
        local = _box(shapes_of)
        centre = slot["centre_um"]
        box = (
            local[0] + centre[0],
            local[1] + centre[1],
            local[2] + centre[0],
            local[3] + centre[1],
        )
        placed.append((name, box))
        wanted = slot["slot_um"]
        if not (
            box[0] >= wanted[0] - _UM_TOLERANCE
            and box[1] >= wanted[1] - _UM_TOLERANCE
            and box[2] <= wanted[2] + _UM_TOLERANCE
            and box[3] <= wanted[3] + _UM_TOLERANCE
        ):
            slot_problems.append(
                f"{name}: {box[2] - box[0]:.1f} x {box[3] - box[1]:.1f} um does not fit its "
                f"{wanted[2] - wanted[0]:.1f} x {wanted[3] - wanted[1]:.1f} um slot"
            )
    for index, (name, box) in enumerate(placed):
        for other_name, other in placed[index + 1 :]:
            if _overlaps(box, other):
                slot_problems.append(f"{name} overlaps {other_name}")
    inside = all(
        box[0] >= -_UM_TOLERANCE
        and box[1] >= -_UM_TOLERANCE
        and box[2] <= block_w + _UM_TOLERANCE
        and box[3] <= block_h + _UM_TOLERANCE
        for _name, box in placed
    )
    if not inside:
        slot_problems.append(f"a structure leaves the {block_w:.0f} x {block_h:.0f} um block")
    rows = math.ceil(len(layout["slots"]) / card.slot.columns)
    slot_check = _check(
        "slots",
        not slot_problems,
        "; ".join(slot_problems[:3])
        if slot_problems
        else f"{len(placed)} structure(s) in {card.slot.columns} x {rows} slot(s) of "
        f"{card.slot.width_um:.0f} x {card.slot.height_um:.0f} um, none overlapping",
    )

    # -- layers: the card's layers only, each named in the layer map ------------
    own = set(card.layers.values())
    stray = sorted(set(drawn) - own)
    missing = sorted(own - set(drawn))
    unnamed = sorted(key for key in drawn if key not in layer_map.layers)
    reserved_used = sorted(set(drawn) & set(layer_map.reserved))
    layers_ok = not stray and not missing and not unnamed and not reserved_used
    if reserved_used:
        layers_detail = f"the block draws on the shuttle's own layer(s): {_layers(reserved_used)}"
    elif unnamed:
        layers_detail = f"drawn but not in the layer map: {_layers(unnamed)}"
    elif stray:
        layers_detail = f"blocks draw on layer(s) that are not the card's: {_layers(stray)}"
    elif missing:
        layers_detail = f"the block draws nothing on layer(s) {_layers(missing)}"
    else:
        layers_detail = f"{len(own)} layer(s), {_layers(sorted(own))}, each named in the layer map"
    layers_check = _check("layers", layers_ok, layers_detail)

    # -- fit: the block beside the die, inside the field the frame card names ---
    lane = card.lane_um
    die_cy = 0.5 * (die_um[1] + die_um[3])
    placed_block = (
        die_um[2] + lane,
        die_cy - 0.5 * block_h,
        die_um[2] + lane + block_w,
        die_cy + 0.5 * block_h,
    )
    composite = (
        die_um[0],
        min(die_um[1], placed_block[1]),
        max(die_um[2], placed_block[2]),
        max(die_um[3], placed_block[3]),
    )
    width = composite[2] - composite[0]
    height = composite[3] - composite[1]
    fits = width <= field_um[0] + _UM_TOLERANCE and height <= field_um[1] + _UM_TOLERANCE
    clear = (
        placed_block[0] - die_um[2] >= lane - _UM_TOLERANCE
        and not _overlaps(placed_block, die_um)
    )
    die_size = (die_um[2] - die_um[0], die_um[3] - die_um[1])
    if not clear:
        fit_detail = (
            f"the block overlaps the die at {[round(value, 3) for value in placed_block]}"
        )
    elif not fits:
        fit_detail = (
            f"die {die_size[0]:.3f} x {die_size[1]:.3f} um, {lane:.3f} um lane and block "
            f"{block_w:.3f} x {block_h:.3f} um make {width:.3f} x {height:.3f} um, which does "
            f"not fit a {field_um[0]:.0f} x {field_um[1]:.0f} um field"
        )
    else:
        fit_detail = (
            f"die {die_size[0]:.3f} x {die_size[1]:.3f} um, {lane:.3f} um lane, block "
            f"{block_w:.3f} x {block_h:.3f} um: {width:.3f} x {height:.3f} um in a "
            f"{field_um[0]:.0f} x {field_um[1]:.0f} um field"
        )
    fit_check = _check("fit", fits and clear, fit_detail)

    checks = [ring_check, cutback_check, kerf_check, mark_check, slot_check, layers_check, fit_check]
    failures = [check for check in checks if not check["passes"]]
    return {
        "test_gds": str(gds_path),
        "card": card.name,
        "status": card.status,
        "source": card.source,
        "block_um": [block_w, block_h],
        "die_um": list(die_um),
        "placed_um": list(placed_block),
        "composite_um": [composite[0], composite[1], composite[2], composite[3]],
        "field_um": list(field_um),
        "counts": {
            "rings": len(card.rings),
            "cutbacks": len(card.cutbacks),
            "kerfs": len(card.kerfs),
            "marks": len(layout["marks"]),
            "structures": len(placed),
        },
        "rings": rings,
        "kerfs": kerfs,
        "cutback_lengths_um": lengths,
        "layers": {name: list(gds) for name, gds in card.layers.items()},
        "structures": [
            {
                "name": slot["name"],
                "kind": slot["kind"],
                "slot_um": slot["slot_um"],
                "centre_um": slot["centre_um"],
            }
            for slot in layout["slots"]
        ],
        "marks": [mark["name"] for mark in layout["marks"]],
        "checks": checks,
        "failures": failures,
        "passes": not failures,
    }


def _layers(keys: list[tuple[int, int]]) -> str:
    return ", ".join(f"{layer}/{datatype}" for layer, datatype in keys)


def _die_box(cfg: AcceleratorConfig, frame_report: str | Path | None = None):
    """The die the frame drew, so the block is placed against the real die and not the core.

    The frame report already holds it; a build with no report falls back to the frame card's
    own arithmetic on the chip GDS, so this step reports rather than stops.
    """
    path = Path(frame_report) if frame_report is not None else cfg.path("frame")
    if path.is_file():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise TestStructureError(f"{path} is not valid JSON: {exc}") from exc
        if payload.get("die_um"):
            return tuple(float(value) for value in payload["die_um"])
    chip = cfg.path("chip_gds")
    if not chip.is_file():
        raise TestStructureError(f"chip GDS not found: {chip}; run `pta layout` first")
    try:
        frame_card = frame_module.load_card()
        planned = frame_module.plan(frame_module.design_box(chip), frame_card)
    except frame_module.FrameError as exc:
        raise TestStructureError(f"no die to place the block beside: {exc}") from exc
    return tuple(float(value) for value in planned["die_um"])


@dataclass(frozen=True)
class TestStructureResult:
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
    frame_report: str | Path | None = None,
    map_path: str | Path | None = None,
) -> TestStructureResult:
    """Draw the blocks beside this build's die and check them, writing both files."""
    card = load_card(card_path)
    try:
        field = frame_module.load_card().block_um
    except frame_module.FrameError as exc:
        raise TestStructureError(f"no field to place the block in: {exc}") from exc
    try:
        layer_map = load_map(map_path)
    except SubmissionError as exc:
        raise TestStructureError(f"layer map unreadable: {exc}") from exc
    die = _die_box(cfg, frame_report)
    gds = build(card, plan(card), cfg.path("test_gds"))
    payload = report(card, gds, die, field, layer_map)
    return TestStructureResult(
        report=payload, gds_path=gds, report_path=_write(payload, cfg.path("test_structures"))
    )


def summarize(payload: dict[str, Any]) -> str:
    """One line for the CLI: what the block holds and what the checks said."""
    counts = payload["counts"]
    verdict = "PASS" if payload["passes"] else "FAIL"
    return (
        f"{verdict} test structures ({payload['status']}): {counts['rings']} ring(s), "
        f"{counts['cutbacks']} cutback(s), {counts['kerfs']} kerf(s), "
        f"{counts['marks']} mark(s), {len(payload['failures'])} failed check(s)"
    )
