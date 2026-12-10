"""The die frame a shuttle composes around the design: seal ring, die edge and fill.

A shuttle places many designs in one reticle and saws them apart. Each design has to say
where its die ends, put a seal ring between the saw and the circuitry, and fill the empty
area so the layer density stays inside the process window. Without that geometry a design
cannot be placed: the fab does not know which line is the die edge, and the saw has nothing
to stop it short of the metal.

``pta frame`` reads the chip GDS, draws the frame around the design's own bounding box,
writes ``pta_frame.gds``, and checks what it wrote against ``configs/die_frame.yaml``:

* **block** — the die, seal included, fits the field the shuttle places it in.
* **seal** — the ring is one closed band of the card's width and area.
* **clearance** — no design shape reaches inside the ring's inner edge.
* **scribe** — the die edge lies half a scribe lane past the ring, so two dies can be cut.
* **fill** — every fill square is inside the ring, on the fill layer, and at least the
  card's margin from the design.
* **layers** — the frame draws on its own three layers only, never on a design layer and
  never on the layer a shuttle reserves for its own frame.

``status: local`` travels with the report, as it does for the electrical deck and the
submission tables: these numbers are ours, and a shuttle's card replaces the file.

The frame is its own GDS rather than a merge into ``pta_chip.gds``. The design GDS is what
the device list and the layer map describe, and the shuttle composes the reticle: it owns
the frame, the alignment marks and the scribe, and merges ours into them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gdstk
import yaml

from . import drc as drc_module
from .config import DEFAULT_LAYERS, AcceleratorConfig

#: The shipped card. Resolved against the repository, not the working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
CARD_PATH = REPO_ROOT / "configs" / "die_frame.yaml"

#: The layer a shuttle reserves for its own frame, scribe lane and alignment marks.
RESERVED_LAYER = (0, 0)

#: Slack when comparing a drawn figure with the card's, um: the two come from the same
#: arithmetic, so this only absorbs the GDS grid rounding.
_UM_TOLERANCE = 1e-3


class FrameError(ValueError):
    """The card, the design GDS or the frame GDS cannot be read as this module needs them."""


@dataclass(frozen=True)
class SealRule:
    """The ring: how wide it is, and how far the design stays from its inner edge."""

    width_um: float
    gap_um: float


@dataclass(frozen=True)
class FillRule:
    """The fill: one square's side, the gap between squares, and the margin it keeps."""

    tile_um: float
    space_um: float
    margin_um: float


@dataclass(frozen=True)
class FrameCard:
    """The parsed card: the numbers a shuttle's composition rules would replace."""

    name: str
    status: str
    source: str
    block_um: tuple[float, float]
    scribe_um: float
    outline_um: float
    seal: SealRule
    fill: FillRule
    layers: dict[str, tuple[int, int]]


def _number(value: Any, where: str) -> float:
    """A positive number from the card, or a failure that names the entry."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0.0:
        raise FrameError(f"{where} must be a positive number, got {value!r}")
    return float(value)


def _gds(value: Any, where: str) -> tuple[int, int]:
    """A ``[layer, datatype]`` pair from the card, or a failure naming the entry."""
    if (
        not isinstance(value, list)
        or len(value) != 2
        or not all(isinstance(item, int) and not isinstance(item, bool) for item in value)
    ):
        raise FrameError(f"{where} must be [layer, datatype], got {value!r}")
    return (int(value[0]), int(value[1]))


def load_card(path: str | Path | None = None) -> FrameCard:
    """Read and check the card.

    A card that is missing or half-filled is an error, never a quiet default: the numbers
    are the claim, and a frame drawn to guessed numbers is worse than one not drawn.

    The frame's layers are checked here rather than left to the report. A ring on a design
    layer would be metal in the circuit, and one on the shuttle's reserved layer would
    collide with the frame it composes, so neither is a frame this build may write.
    """
    card = CARD_PATH if path is None else Path(path)
    if not card.is_file():
        raise FrameError(f"die frame card not found: {card}")
    try:
        payload = yaml.safe_load(card.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise FrameError(f"card {card} is not valid YAML: {exc}") from exc
    if not isinstance(payload, dict):
        raise FrameError(f"card {card} is not a mapping")

    try:
        block = payload["block_um"]
        if not isinstance(block, list) or len(block) != 2:
            raise FrameError("block_um must be [width, height]")
        layers = {
            str(name): _gds(value, f"layers.{name}") for name, value in payload["layers"].items()
        }
        parsed = FrameCard(
            name=str(payload["name"]),
            status=str(payload["status"]),
            source=str(payload.get("source", "")),
            block_um=(
                _number(block[0], "block_um[0]"),
                _number(block[1], "block_um[1]"),
            ),
            scribe_um=_number(payload["scribe_um"], "scribe_um"),
            outline_um=_number(payload["outline_um"], "outline_um"),
            seal=SealRule(
                width_um=_number(payload["seal"]["width_um"], "seal.width_um"),
                gap_um=_number(payload["seal"]["gap_um"], "seal.gap_um"),
            ),
            fill=FillRule(
                tile_um=_number(payload["fill"]["tile_um"], "fill.tile_um"),
                space_um=_number(payload["fill"]["space_um"], "fill.space_um"),
                margin_um=_number(payload["fill"]["margin_um"], "fill.margin_um"),
            ),
            layers=layers,
        )
    except KeyError as exc:
        raise FrameError(f"card {card} has no {exc.args[0]!r} entry") from exc

    for name in ("seal", "outline", "fill"):
        if name not in parsed.layers:
            raise FrameError(f"card {card} declares no {name!r} layer")
    drawn = list(parsed.layers.values())
    if len(set(drawn)) != len(drawn):
        raise FrameError(f"card {card} gives two parts of the frame one layer: {drawn}")
    design = set(DEFAULT_LAYERS.values())
    for name, gds in parsed.layers.items():
        if gds in design:
            raise FrameError(
                f"card {card} puts the {name} on design layer {list(gds)}; the frame may not "
                "be drawn on a layer the circuit uses"
            )
        if gds == RESERVED_LAYER:
            raise FrameError(
                f"card {card} puts the {name} on {list(RESERVED_LAYER)}, the layer a shuttle "
                "reserves for its own frame and alignment marks"
            )
    return parsed


def _top_cell(gds_path: str | Path) -> gdstk.Cell:
    library = gdstk.read_gds(str(gds_path))
    top_level = library.top_level()
    if not top_level:
        raise FrameError(f"{gds_path} contains no top-level cell")
    return top_level[0]


def _box(polygons: list[gdstk.Polygon]) -> tuple[float, float, float, float]:
    boxes = [polygon.bounding_box() for polygon in polygons]
    return (
        float(min(box[0][0] for box in boxes)),
        float(min(box[0][1] for box in boxes)),
        float(max(box[1][0] for box in boxes)),
        float(max(box[1][1] for box in boxes)),
    )


def design_box(gds_path: str | Path) -> tuple[float, float, float, float]:
    """Bounding box of everything the design draws, in the chip GDS's own frame."""
    polygons = list(_top_cell(gds_path).get_polygons(depth=None))
    if not polygons:
        raise FrameError(f"{gds_path} draws nothing; there is no design to frame")
    return _box(polygons)


def _expand(box: tuple[float, float, float, float], by: float):
    return (box[0] - by, box[1] - by, box[2] + by, box[3] + by)


def _overlaps(first: tuple[float, float, float, float], second, tolerance: float = 1e-6) -> bool:
    """True when two boxes share positive area, so touching edges do not count."""
    return (
        first[0] < second[2] - tolerance
        and second[0] < first[2] - tolerance
        and first[1] < second[3] - tolerance
        and second[1] < first[3] - tolerance
    )


def _fill_tiles(
    inner: tuple[float, float, float, float],
    design: tuple[float, float, float, float],
    fill: FillRule,
) -> list[tuple[float, float]]:
    """Centres of the fill squares that fit inside the ring and clear the design.

    The grid is one pitch wide, centred on the ring's inner edge, so a square keeps half a
    space from the ring and half the band's slack from the design. A square whose margin
    box meets the design's bounding box is dropped: the area over the circuitry is not open
    ground, and fill there would sit on the waveguides.
    """
    pitch = fill.tile_um + fill.space_um
    half = 0.5 * fill.tile_um
    centres: set[tuple[float, float]] = set()
    steps_x = int((inner[2] - inner[0] - fill.tile_um) // pitch)
    steps_y = int((inner[3] - inner[1] - fill.tile_um) // pitch)
    for index in range(steps_x + 1):
        x = inner[0] + half + 0.5 * fill.space_um + index * pitch
        for other in range(steps_y + 1):
            y = inner[1] + half + 0.5 * fill.space_um + other * pitch
            tile = (x - half, y - half, x + half, y + half)
            if _overlaps(_expand(tile, fill.margin_um), design):
                continue
            if not (
                inner[0] <= tile[0]
                and tile[2] <= inner[2]
                and inner[1] <= tile[1]
                and tile[3] <= inner[3]
            ):
                continue
            centres.add((round(x, 6), round(y, 6)))
    return sorted(centres)


def plan(
    design: tuple[float, float, float, float], card: FrameCard
) -> dict[str, Any]:
    """The frame's rectangles and fill centres, from the design's box and the card.

    Every figure falls out of one chain: the ring sits ``gap`` outside the design, the die
    edge half a scribe lane outside the ring, and the fill grid fills the ring's inside.
    A change to any card number moves the rest with it, which is what makes the report a
    check of the card rather than of a second arithmetic.
    """
    inner = _expand(design, card.seal.gap_um)
    outer = _expand(inner, card.seal.width_um)
    edge = _expand(outer, 0.5 * card.scribe_um)
    return {
        "design_um": list(design),
        "seal_inner_um": list(inner),
        "seal_outer_um": list(outer),
        "die_um": list(edge),
        "fill_centres_um": _fill_tiles(inner, design, card.fill),
    }


def _rect(x0: float, y0: float, x1: float, y1: float, layer: tuple[int, int]) -> gdstk.Polygon:
    return gdstk.rectangle((x0, y0), (x1, y1), layer=layer[0], datatype=layer[1])


def build(card: FrameCard, layout: dict[str, Any], out_path: str | Path) -> Path:
    """Write ``pta_frame.gds``: three named cells, one per part of the frame.

    The ring is four bars, not one polygon with a hole: every write tool reads bars, and the
    merge in :func:`report` is what proves they are one closed band.
    """
    inner = layout["seal_inner_um"]
    outer = layout["seal_outer_um"]
    die = layout["die_um"]
    seal_layer = card.layers["seal"]
    outline_layer = card.layers["outline"]
    fill_layer = card.layers["fill"]

    ring = gdstk.Cell("SEAL_RING")
    width = inner[1] - outer[1]
    ring.add(_rect(outer[0], inner[1], outer[2], inner[1] + width, seal_layer))
    ring.add(_rect(outer[0], outer[3] - width, outer[2], outer[3], seal_layer))
    ring.add(_rect(outer[0], outer[1], inner[0], outer[3], seal_layer))
    ring.add(_rect(inner[2], outer[1], outer[2], outer[3], seal_layer))

    half = 0.5 * card.outline_um
    edge = gdstk.Cell("DIE_EDGE")
    edge.add(_rect(die[0] - half, die[1] - half, die[2] + half, die[1] + half, outline_layer))
    edge.add(_rect(die[0] - half, die[3] - half, die[2] + half, die[3] + half, outline_layer))
    edge.add(_rect(die[0] - half, die[1] - half, die[0] + half, die[3] + half, outline_layer))
    edge.add(_rect(die[2] - half, die[1] - half, die[2] + half, die[3] + half, outline_layer))

    fill = gdstk.Cell("DUMMY_FILL")
    half_tile = 0.5 * card.fill.tile_um
    for x, y in layout["fill_centres_um"]:
        fill.add(_rect(x - half_tile, y - half_tile, x + half_tile, y + half_tile, fill_layer))

    top = gdstk.Cell("DIE_FRAME")
    for cell in (ring, edge, fill):
        top.add(gdstk.Reference(cell))

    # The references need their cells in the same library, or the GDS is written with a
    # dangling reference and reads back empty.
    library = gdstk.Library()
    library.add(top, ring, edge, fill)
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    library.write_gds(str(target))
    return target


def _check(name: str, passes: bool, detail: str) -> dict[str, Any]:
    return {"check": name, "passes": bool(passes), "detail": detail}


def report(
    card: FrameCard,
    design_gds: str | Path,
    frame_gds: str | Path,
) -> dict[str, Any]:
    """The frame as drawn, against the frame the card asks for.

    The design's box is read from its GDS and the frame's parts from the frame GDS, so a
    frame drawn for another design, or by an older card, is reported rather than accepted.
    """
    design = design_box(design_gds)
    layout = plan(design, card)
    inner = layout["seal_inner_um"]
    outer = layout["seal_outer_um"]
    die = layout["die_um"]

    top = _top_cell(frame_gds)
    polygons = list(top.get_polygons(depth=None))
    drawn = sorted({(int(polygon.layer), int(polygon.datatype)) for polygon in polygons})
    seal = drc_module.merge(
        [
            polygon
            for polygon in polygons
            if (polygon.layer, polygon.datatype) == card.layers["seal"]
        ]
    )
    outline = [
        polygon
        for polygon in polygons
        if (polygon.layer, polygon.datatype) == card.layers["outline"]
    ]
    tiles = [
        polygon
        for polygon in polygons
        if (polygon.layer, polygon.datatype) == card.layers["fill"]
    ]

    # -- block: the die fits the field the shuttle places it in -------------
    width = die[2] - die[0]
    height = die[3] - die[1]
    fits = width <= card.block_um[0] + _UM_TOLERANCE and height <= card.block_um[1] + _UM_TOLERANCE
    block_check = _check(
        "block",
        fits,
        f"die {width:.3f} x {height:.3f} um in a {card.block_um[0]:.0f} x "
        f"{card.block_um[1]:.0f} um field, {card.block_um[0] - width:.3f} um spare"
        if fits
        else f"die {width:.3f} x {height:.3f} um does not fit a {card.block_um[0]:.0f} x "
        f"{card.block_um[1]:.0f} um field by {max(width - card.block_um[0], 0.0):.3f} x "
        f"{max(height - card.block_um[1], 0.0):.3f} um",
    )

    # -- seal: one closed band of the card's width and area -----------------
    expected_area = (
        (outer[2] - outer[0]) * (outer[3] - outer[1])
        - (inner[2] - inner[0]) * (inner[3] - inner[1])
    )
    area = sum(float(polygon.area()) for polygon in seal)
    box = _box(seal) if seal else None
    ring_ok = (
        len(seal) == 1
        and abs(area - expected_area) <= 1e-3 * expected_area
        and box is not None
        and all(
            abs(drawn_value - wanted) <= _UM_TOLERANCE
            for drawn_value, wanted in zip(box, outer)
        )
    )
    if len(seal) != 1:
        ring_detail = f"{len(seal)} piece(s) of ring metal; a closed ring is one"
    elif not ring_ok:
        ring_detail = (
            f"ring area {area:.1f} um2 at {[round(value, 3) for value in (box or ())]}; "
            f"the card's ring is {expected_area:.1f} um2 at {[round(v, 3) for v in outer]}"
        )
    else:
        ring_detail = (
            f"one closed band, {card.seal.width_um:.3f} um wide, "
            f"{area:.1f} um2 at {[round(value, 3) for value in outer]}"
        )
    seal_check = _check("seal", ring_ok, ring_detail)

    # -- clearance: no design shape inside the ring's inner edge ------------
    # Measured against the ring as drawn, not the one the card asks for: a frame built for
    # a smaller design is exactly the case this check has to catch.
    drawn_ring = box if box is not None else outer
    ring_inner = (
        drawn_ring[0] + card.seal.width_um,
        drawn_ring[1] + card.seal.width_um,
        drawn_ring[2] - card.seal.width_um,
        drawn_ring[3] - card.seal.width_um,
    )
    gaps = [
        min(
            polygon.bounding_box()[0][0] - ring_inner[0],
            ring_inner[2] - polygon.bounding_box()[1][0],
            polygon.bounding_box()[0][1] - ring_inner[1],
            ring_inner[3] - polygon.bounding_box()[1][1],
        )
        for polygon in _top_cell(design_gds).get_polygons(depth=None)
    ]
    clearance = min(gaps) if gaps else 0.0
    clear_ok = clearance >= card.seal.gap_um - _UM_TOLERANCE
    clearance_check = _check(
        "clearance",
        clear_ok,
        f"design clears the ring by {clearance:.3f} um (card {card.seal.gap_um:.3f} um)"
        if clear_ok
        else f"design reaches {clearance:.3f} um from the ring; the card asks for "
        f"{card.seal.gap_um:.3f} um",
    )

    # -- scribe: the die edge is half a scribe lane outside the ring --------
    if outline:
        edge_box = _box(outline)
        half_line = 0.5 * card.outline_um
        lane = min(
            outer[0] - (edge_box[0] + half_line),
            (edge_box[2] - half_line) - outer[2],
            outer[1] - (edge_box[1] + half_line),
            (edge_box[3] - half_line) - outer[3],
        )
    else:
        lane = 0.0
    scribe_ok = lane >= 0.5 * card.scribe_um - _UM_TOLERANCE
    scribe_check = _check(
        "scribe",
        scribe_ok,
        f"{2.0 * lane:.3f} um of scribe lane between two dies (card {card.scribe_um:.3f} um)"
        if scribe_ok
        else f"{2.0 * lane:.3f} um of scribe lane between two dies; the card asks for "
        f"{card.scribe_um:.3f} um",
    )

    # -- fill: every square inside the ring and clear of the design ---------
    outside = [
        tile
        for tile in tiles
        if not (
            inner[0] - _UM_TOLERANCE <= tile.bounding_box()[0][0]
            and tile.bounding_box()[1][0] <= inner[2] + _UM_TOLERANCE
            and inner[1] - _UM_TOLERANCE <= tile.bounding_box()[0][1]
            and tile.bounding_box()[1][1] <= inner[3] + _UM_TOLERANCE
        )
    ]
    crowded = [
        tile
        for tile in tiles
        if _overlaps(
            _expand(
                (
                    tile.bounding_box()[0][0],
                    tile.bounding_box()[0][1],
                    tile.bounding_box()[1][0],
                    tile.bounding_box()[1][1],
                ),
                card.fill.margin_um,
            ),
            design,
        )
    ]
    wrong_size = [
        tile
        for tile in tiles
        if abs(
            (tile.bounding_box()[1][0] - tile.bounding_box()[0][0]) - card.fill.tile_um
        )
        > _UM_TOLERANCE
    ]
    coverage = (
        sum(float(tile.area()) for tile in tiles)
        / ((inner[2] - inner[0]) * (inner[3] - inner[1]))
        if inner[2] > inner[0]
        else 0.0
    )
    fill_ok = bool(tiles) and not outside and not crowded and not wrong_size
    if not tiles:
        fill_detail = "no fill drawn: the ring's inside has no open ground to fill"
    elif outside:
        fill_detail = (
            f"{len(outside)} fill square(s) outside the ring, first near "
            f"{[round(v, 3) for v in outside[0].bounding_box()[0]]}"
        )
    elif crowded:
        fill_detail = (
            f"{len(crowded)} fill square(s) closer than {card.fill.margin_um:.3f} um to the "
            f"design, first near {[round(v, 3) for v in crowded[0].bounding_box()[0]]}"
        )
    elif wrong_size:
        side = wrong_size[0].bounding_box()[1][0] - wrong_size[0].bounding_box()[0][0]
        fill_detail = f"fill square is {side:.3f} um; the card draws {card.fill.tile_um:.3f} um"
    else:
        fill_detail = (
            f"{len(tiles)} fill square(s), {coverage * 100.0:.1f} % of the ring's inside"
        )
    fill_check = _check("fill", fill_ok, fill_detail)

    # -- layers: the frame draws on its own layers and no others ------------
    own = set(card.layers.values())
    stray = sorted(set(drawn) - own)
    missing = sorted(own - set(drawn))
    layers_ok = not stray and not missing
    if stray:
        layers_detail = f"frame draws on layer(s) that are not its own: {_layers(stray)}"
    elif missing:
        layers_detail = f"frame draws nothing on layer(s) {_layers(missing)}"
    else:
        layers_detail = f"{len(own)} frame layer(s), none of them a design layer"
    layers_check = _check("layers", layers_ok, layers_detail)

    checks = [block_check, seal_check, clearance_check, scribe_check, fill_check, layers_check]
    failures = [check for check in checks if not check["passes"]]
    return {
        "design_gds": str(design_gds),
        "frame_gds": str(frame_gds),
        "card": card.name,
        "status": card.status,
        "source": card.source,
        "design_um": layout["design_um"],
        "seal_inner_um": inner,
        "seal_outer_um": outer,
        "die_um": die,
        "die_size_um": [width, height],
        "fill": {
            "squares": len(tiles),
            "coverage": coverage,
            "tile_um": card.fill.tile_um,
            "space_um": card.fill.space_um,
            "margin_um": card.fill.margin_um,
        },
        "layers": {name: list(gds) for name, gds in card.layers.items()},
        "checks": checks,
        "failures": failures,
        "passes": not failures,
    }


def _layers(keys: list[tuple[int, int]]) -> str:
    return ", ".join(f"{layer}/{datatype}" for layer, datatype in keys)


@dataclass(frozen=True)
class FrameResult:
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
    gds_path: str | Path | None = None,
) -> FrameResult:
    """Draw the frame around this build's chip and check it, writing both files."""
    card = load_card(card_path)
    design_gds = Path(gds_path) if gds_path is not None else cfg.path("chip_gds")
    if not design_gds.is_file():
        raise FrameError(f"chip GDS not found: {design_gds}; run `pta layout` first")
    layout = plan(design_box(design_gds), card)
    frame_gds = build(card, layout, cfg.path("frame_gds"))
    payload = report(card, design_gds, frame_gds)
    return FrameResult(
        report=payload, gds_path=frame_gds, report_path=_write(payload, cfg.path("frame"))
    )


def summarize(payload: dict[str, Any]) -> str:
    """One line for the CLI: the die, the fill and the failures."""
    verdict = "PASS" if payload["passes"] else "FAIL"
    width, height = payload["die_size_um"]
    return (
        f"{verdict} frame ({payload['status']}): die {width:.3f} x {height:.3f} um, "
        f"{payload['fill']['squares']} fill square(s), "
        f"{len(payload['failures'])} failed check(s)"
    )
