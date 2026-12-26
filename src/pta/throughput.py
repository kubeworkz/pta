"""How the build's throughput scales, computed by the model rather than quoted.

``metrics.json`` says what the golden build gives: 2.4 TOPS at 25 GBd. It does not say
where the next TOPS come from, what they cost, or which lever is the cheap one. A note
with a table answers that once, for one build, and drifts the moment a config field moves.

``pta throughput`` reads ``configs/throughput_options.yaml``, evaluates every option with
``metrics.evaluate`` on the build's own config with that option's overrides, and checks
the card against the numbers it just produced:

* **baseline** — the option marked ``baseline`` is the build's own config, and its figures
  match ``metrics.json``, so the comparison column is the build and not a copy of it.
* **floorplan** — the baseline row is the die the layout drew: when ``layout_manifest.json``
  is there, its area, die count, lane count and line count have to match the manifest's
  bounds and the ports of its core and mux blocks. ``em_solve_plan.yaml`` is held to those
  same ports, so the two cards agree on the die they are talking about instead of each
  carrying its own idea of the floorplan.
* **build** — an option's lane bank counts as a die only when the layout manifest
  carries both `IN_*` and `OUT_*` core ports for that bank, the core block is
  `em_verified`, its `bounds_um` matches the bank's `die_envelope_um`, and the chip
  DRC, core DRC and electrical deck DRC and LVS passed. Every option on the card
  says whether the drawing is its bank, targets and non-target options alike. A bank
  the drawing has not grown to is the floorplan's arithmetic, and the report names
  the stages it would need first: a core solve and `pta import-em`, a
  `layout.build_chip` run, core DRC on the `freeform` rules, chip DRC with the
  deck's electrical checks, a manifest carrying the bank's ports, bounds and EM
  status. Each stage states the line it is accepted on and the source that decides
  it.
* **ports** — a bank's lane ports are placed at `port_pitch` and its outer ports need
  `port_edge_margin_um` of clearance to each design edge, so a bank needs a region at
  least `(lanes - 1) * port_pitch + 2 * port_edge_margin_um` tall. The check states that
  requirement for every target bank against the config's `design_ly`, and fails a
  drawing whose own port row cannot fit the region with that margin.
* **levers** — every lever the card names (lanes, comb, baud, laser, modulator) has at
  least one option, so "we looked at the levers" is a list and not a claim.
* **baud** — an option that runs above the build's assumed rate names what would have to
  be measured first; an option at or below it claims no such need.
* **limits** — the option the card calls best is inside the power and die-area limits the
  card sets.
* **best** — that option has the highest TOPS/W of the options inside those limits, and
  the model, not the card, decides which one that is.
* **marks** — every figure carries the rate it was computed at and the words "model
  output", so a reader of the JSON cannot take it for a measurement.
* **field** — every option with the ``target`` lever names a published part in the card's
  ``field`` section, and the report states how far that option is from it in throughput and
  in efficiency, and how far outside the card's limits its die sits. Both sides are counted
  in MACs first: this model's TOPS counts a multiply and an add separately, so it is halved
  against a reference that counts one operation per MAC. A target may state a ``margin``:
  the lead it has to hold on both figures, which is the honest answer to a part when the
  power terms behind the efficiency are assumptions. A target that states a margin fails
  unless it clears that margin on both; one that states none fails only when it is behind
  its part on both, and behind on one is a trade the report states in full. When a target
  with a margin moves nothing but the lane count, the check holds the card's ``N`` to the
  smallest lane bank that holds that margin across the assumed range and reports it: a card
  whose lane count has gone stale is told the setting it should carry, instead of a test
  elsewhere failing with it.
* **sweep** — the margin rests on power terms nobody has measured: the laser wall-plug
  efficiency and the trimmer budget per heater. The card states a range for both, and the
  check evaluates every corner of it and reports the lane count each corner needs to hold
  the margin. The card's own lane count has to hold the margin at every corner, so a lead
  that survives only the card's own guess of those two terms is a failed build and an ``N``
  to write, not a discovery made after the card was published.

The card carries no figures of its own. An option that states a ``tops``, ``power_w`` or
any other number the model computes is refused when the card is read: that number would
be a note again, and the report would print it beside numbers that are not.

``status: local`` travels with the report: the options, the limits and the lever list are
ours, and every figure is what the model gives at an assumed baud rate. No arrangement of
this chip exists and nothing here is measured.
"""

from __future__ import annotations

import fnmatch
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from . import em_plan as em_plan_module
from . import metrics as metrics_module
from .config import AcceleratorConfig

#: The shipped card. Resolved against the repository, not the working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
CARD_PATH = REPO_ROOT / "configs" / "throughput_options.yaml"

#: What one option may move. ``K`` is here although it is a property: it rebuilds the comb
#: from the build's own grid, because a lane count and a line count are the two knobs a
#: reader is comparing and ``wavelengths_um`` is the field the config actually holds.
ALLOWED_OVERRIDES = frozenset(
    {"N", "K", "baud_ghz", "laser_wpe", "mod_length_mm", "lo_boost_db"}
)

#: The scaling levers the card has to cover. A missing one is a question nobody wrote down.
#: ``target`` is not here: a target is not a lever, it is an option held against a published
#: part, and the ``field`` check is the one that demands one. Each requirement has one owner,
#: so a card with no target is reported once, by the check that reads the field.
LEVERS = ("baseline", "lanes", "comb", "baud", "laser", "modulator")

#: The lever a target option carries: no config field of its own, a reference it is held to.
TARGET_LEVER = "target"

#: What one operation counts as. Ours is one multiply-accumulate; a vendor that quotes FLOPS
#: counts the multiply and the add separately, so its figure is twice ours and is halved
#: before a comparison. A reference has to say which it is: a silent assumption here would
#: overstate or understate the gap by a factor of two without anything reporting it.
OPS_PER_MAC = {"mac": 1.0, "flop": 2.0}
OUR_OPS_PER_MAC = OPS_PER_MAC["flop"]

#: How far the ``field`` check looks for the lane count a target's margin asks for. A card
#: that needs more lanes than this to clear its margin is a card whose margin the model
#: cannot meet by lanes alone, and the report says so rather than searching forever.
LANE_SEARCH_LIMIT = 128

#: Numbers the model produces. An option may not state one: it would be a note, and it
#: would sit in the same table as numbers that came from ``metrics.evaluate``.
MODEL_FIGURES = (
    "tops",
    "tops_per_w",
    "power_w",
    "energy_per_mac_fj",
    "enob_bits",
    "area_mm2",
    "dies",
    "dies_per_200mm_wafer",
    "macs_per_symbol",
)

#: The words every row carries. The report is read by people who did not run the model.
MODEL_MARK = "model output"

#: What a lane bank the layout did not draw would need before its figures are a build.
#: Each step names the tree's own stage and the line it is accepted on, so a target bank
#: reads as the next run it waits on rather than as an arrangement nobody made. The core
#: solve's acceptance is ``None`` here: it is read from ``configs/em_solve_plan.yaml``,
#: where the freeform core's own step states what its solve has to show, so the two cards
#: accept a core on one condition. Each DRC step accepts on a pass with no errors.
BUILD_STEPS = (
    (
        "core",
        "a freeform core solved for the bank's lane ports and imported with "
        "`pta import-em`",
        None,
    ),
    (
        "layout",
        "a `layout.build_chip` run, which rebuilds the mux bank, lane fan-in, pads and "
        "routes",
        None,
    ),
    (
        "core_drc",
        "core DRC with `drc.check_gds` on the freeform rules at `drc_freeform_um`, "
        "opening test included",
        "a pass with no errors on the freeform rules",
    ),
    (
        "chip_drc",
        "chip DRC with `drc.check_gds` on the waveguide rules, shorts and "
        "connectivity, then the electrical deck's DRC and LVS",
        "a pass with no errors on the waveguide rules and the electrical deck",
    ),
    (
        "manifest",
        "a `layout_manifest.json` with the bank's `IN_*` and `OUT_*` core ports, "
        "the build's `CH_IN_*` line ports, the bank's die bounds and an em_verified "
        "core status",
        None,
    ),
)

#: Where each build step's acceptance line comes from: the card that states it, or the
#: check in this report whose facts it restates. A line with no source would be prose
#: chosen here, so ``decided_by`` travels beside every line in the report.
BUILD_STEP_SOURCES = {
    "core": "configs/em_solve_plan.yaml (freeform_core step)",
    "layout": "floorplan",
    "core_drc": "drc.check_gds",
    "chip_drc": "drc.check_gds",
    "manifest": "build",
}

#: The block kinds whose port count *is* the lane count and the line count. They are the
#: kinds ``configs/em_solve_plan.yaml`` orders, so a rename shows up here as a failure
#: rather than as a report that quietly stopped looking.
CORE_KIND = "freeform_core"
MUX_KIND = "wdm_mux"
LANE_PORT_PATTERN = "IN_*"
CORE_OUT_PORT_PATTERN = "OUT_*"
LINE_PORT_PATTERN = "CH_IN_*"


def _core_step_acceptance() -> str:
    """The freeform core's acceptance line, read from the EM solve plan card.

    The core solve is the same run in both reports, so its acceptance is stated once, in
    ``configs/em_solve_plan.yaml``. A card with no step for the core kind leaves this plan
    without a line to accept the solve on, and that is reported rather than filled in.
    """
    try:
        plan = em_plan_module.load_card()
    except em_plan_module.SolvePlanError as exc:
        raise ThroughputError(f"EM solve plan card unreadable: {exc}") from exc
    for step in plan.steps:
        if step.kind == CORE_KIND:
            return step.acceptance
    raise ThroughputError(
        f"configs/em_solve_plan.yaml has no {CORE_KIND} step, so the core solve has no "
        "acceptance line to reuse"
    )


class ThroughputError(ValueError):
    """The card cannot be read as this module needs, or the option names a bad override."""


@dataclass(frozen=True)
class ScaleOption:
    """One scaling choice: the lever it moves, the overrides, and what it would need."""

    name: str
    lever: str
    why: str
    overrides: dict[str, float | int]
    needs: str | None
    reference: str | None = None
    #: The lead a target has to hold on both figures, as a fraction: ``0.10`` is 10 %.
    margin: float | None = None


@dataclass(frozen=True)
class FieldReference:
    """A published part a target option is held against, quoted from its source."""

    name: str
    #: None when the reference states only an efficiency, as sect. 6's Taichi row does.
    tops: float | None
    power_w: float | None
    tops_per_w: float | None
    counts: str
    note: str


@dataclass(frozen=True)
class AssumptionRange:
    """The corners the unmeasured power terms are swept over, and where the range is from."""

    source: str
    laser_wpe: tuple[float, ...]
    trim_budget_mw: tuple[float, ...]


@dataclass(frozen=True)
class ThroughputCard:
    """The parsed card: the options, the limits and the option the card calls best."""

    name: str
    status: str
    source: str
    power_limit_w: float
    area_limit_mm2: float
    best: str
    options: tuple[ScaleOption, ...]
    references: tuple[FieldReference, ...] = ()
    field_source: str = ""
    assumptions: AssumptionRange | None = None


def _text(entry: dict[str, Any], key: str, where: str) -> str:
    """A non-empty string from the card, or a failure that names the entry."""
    value = entry.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ThroughputError(f"{where}.{key} must be a non-empty string, got {value!r}")
    return value.strip()


def _number(entry: dict[str, Any], key: str, where: str, positive: bool = True) -> float:
    value = entry.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ThroughputError(f"{where}.{key} must be a number, got {value!r}")
    if positive and value <= 0:
        raise ThroughputError(f"{where}.{key} must be positive, got {value!r}")
    return float(value)


def load_card(path: str | Path | None = None) -> ThroughputCard:
    """Read and check the card.

    Everything that would make an option a note is refused here: a missing reason, an
    override the config does not have, a lever outside the list, a baseline with overrides,
    or any figure the model is supposed to produce.
    """
    card_path = CARD_PATH if path is None else Path(path)
    if not card_path.is_file():
        raise ThroughputError(f"throughput card not found: {card_path}")
    try:
        payload = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ThroughputError(f"card {card_path} is not valid YAML: {exc}") from exc
    if not isinstance(payload, dict):
        raise ThroughputError(f"card {card_path} is not a mapping")

    try:
        field_payload = payload.get("field") or {}
        if not isinstance(field_payload, dict):
            raise ThroughputError("field must be a mapping")
        references: list[FieldReference] = []
        for entry in field_payload.get("references") or []:
            if not isinstance(entry, dict):
                raise ThroughputError("every field.references entry must be a mapping")
            name = _text(entry, "name", "field.references")
            where = f"field.references.{name}"
            if any(reference.name == name for reference in references):
                raise ThroughputError(f"card {card_path} lists reference {name!r} twice")
            counts = _text(entry, "counts", where)
            if counts not in OPS_PER_MAC:
                raise ThroughputError(
                    f"{where}.counts is {counts!r}; it has to be one of "
                    f"{sorted(OPS_PER_MAC)} so the figure is compared on one basis"
                )
            power_w = entry.get("power_w")
            tops_per_w = entry.get("tops_per_w")
            tops = entry.get("tops")
            if tops is None and power_w is None and tops_per_w is None:
                raise ThroughputError(
                    f"{where} states none of tops, power_w or tops_per_w; a reference "
                    "is one of sect. 6's figures, so it has to carry the one it quotes"
                )
            references.append(
                FieldReference(
                    name=name,
                    tops=None if tops is None else _number(entry, "tops", where),
                    power_w=None if power_w is None else _number(entry, "power_w", where),
                    tops_per_w=(
                        None if tops_per_w is None else _number(entry, "tops_per_w", where)
                    ),
                    counts=counts,
                    note=str(entry.get("note", "")).strip(),
                )
            )
        field_names = {reference.name for reference in references}

        # The two terms the efficiency figure rests on and nothing has measured. The card
        # states the corners they are swept over; a single value would be the card's own
        # guess presented as the range, which is the thing this block exists to avoid.
        assumptions_payload = payload.get("assumptions")
        assumptions = None
        if assumptions_payload is not None:
            if not isinstance(assumptions_payload, dict):
                raise ThroughputError("assumptions must be a mapping")
            unknown = set(assumptions_payload) - {"source", "status", "laser_wpe", "trim_budget_mw"}
            if unknown:
                raise ThroughputError(
                    f"assumptions names {sorted(unknown)}; the sweep moves laser_wpe and "
                    "trim_budget_mw, which are the two power terms nothing has measured"
                )
            swept: dict[str, tuple[float, ...]] = {}
            for key in ("laser_wpe", "trim_budget_mw"):
                values = assumptions_payload.get(key)
                if not isinstance(values, list) or len(values) < 2:
                    raise ThroughputError(
                        f"assumptions.{key} must be a list of at least two values; one value "
                        "is the card's guess, not a range to sweep"
                    )
                checked = []
                for value in values:
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        raise ThroughputError(
                            f"assumptions.{key} holds {value!r}, which is not a number"
                        )
                    if value <= 0:
                        raise ThroughputError(
                            f"assumptions.{key} holds {value!r}; every value has to be positive"
                        )
                    checked.append(float(value))
                swept[key] = tuple(sorted(set(checked)))
            assumptions = AssumptionRange(
                source=_text(assumptions_payload, "source", "assumptions"),
                laser_wpe=swept["laser_wpe"],
                trim_budget_mw=swept["trim_budget_mw"],
            )

        limits = payload["limits"]
        if not isinstance(limits, dict):
            raise ThroughputError("limits must be a mapping")
        power_limit = _number(limits, "power_w", "limits")
        area_limit = _number(limits, "area_mm2", "limits")
        entries = payload["options"]
        if not isinstance(entries, list) or not entries:
            raise ThroughputError("options must be a non-empty list")
        options = []
        names = set()
        for entry in entries:
            if not isinstance(entry, dict):
                raise ThroughputError("every option must be a mapping")
            name = _text(entry, "name", "option")
            where = f"options.{name}"
            if name in names:
                raise ThroughputError(f"card {card_path} lists one option twice: {name!r}")
            names.add(name)
            lever = _text(entry, "lever", where)
            if lever not in (*LEVERS, TARGET_LEVER):
                raise ThroughputError(
                    f"{where}.lever is {lever!r}; the card names "
                    f"{list(LEVERS)} or {TARGET_LEVER}"
                )
            stated = [key for key in entry if key in MODEL_FIGURES]
            if stated:
                raise ThroughputError(
                    f"{where} states {stated}; the model produces those figures, so the card "
                    "must not carry them"
                )
            overrides = entry.get("overrides") or {}
            if not isinstance(overrides, dict):
                raise ThroughputError(f"{where}.overrides must be a mapping")
            for key, value in overrides.items():
                if key in MODEL_FIGURES:
                    raise ThroughputError(
                        f"{where}.overrides states {key!r}; the model produces that figure, "
                        "so the card must not carry it"
                    )
                if key not in ALLOWED_OVERRIDES:
                    raise ThroughputError(
                        f"{where}.overrides sets {key!r}, which this card may not move; "
                        f"the options are {sorted(ALLOWED_OVERRIDES)}"
                    )
                if key in ("N", "K"):
                    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                        raise ThroughputError(
                            f"{where}.overrides.{key} must be a positive whole number, "
                            f"got {value!r}"
                        )
                else:
                    _number(overrides, key, f"{where}.overrides")
            if lever == "baseline" and overrides:
                raise ThroughputError(
                    f"{where} is the baseline, and it moves {sorted(overrides)}; the baseline "
                    "has to be the build's own config"
                )
            needs = entry.get("needs")
            if needs is not None:
                needs = _text(entry, "needs", where)
            reference = entry.get("reference")
            if reference is not None:
                reference = _text(entry, "reference", where)
            if lever == TARGET_LEVER and reference is None:
                raise ThroughputError(
                    f"{where} is a target, and it names no reference; the published part "
                    f"is what the option is held to (the card names {sorted(field_names)})"
                )
            if reference is not None and lever != TARGET_LEVER:
                raise ThroughputError(
                    f"{where}.reference is {reference!r}; only a target option is measured "
                    "against a published part"
                )
            if reference is not None and reference not in field_names:
                raise ThroughputError(
                    f"{where}.reference is {reference!r}; the card's field section names "
                    f"{sorted(field_names)}"
                )
            margin = entry.get("margin")
            if margin is not None:
                if lever != TARGET_LEVER:
                    raise ThroughputError(
                        f"{where}.margin is {margin!r}; only a target option is held to a "
                        "lead over a published part"
                    )
                margin = _number(entry, "margin", where)
                if not 0.0 < margin < 1.0:
                    raise ThroughputError(
                        f"{where}.margin is {margin!r}; it is the lead over the part as a "
                        "fraction, so 0.10 is 10 % and it has to be above 0 and below 1"
                    )
            options.append(
                ScaleOption(
                    name=name,
                    lever=lever,
                    why=_text(entry, "why", where),
                    overrides={str(k): v for k, v in overrides.items()},
                    needs=needs,
                    reference=reference,
                    margin=margin,
                )
            )
        card = ThroughputCard(
            name=str(payload["name"]),
            status=str(payload["status"]),
            source=str(payload.get("source", "")),
            power_limit_w=power_limit,
            area_limit_mm2=area_limit,
            best=str(payload["best"]),
            options=tuple(options),
            references=tuple(references),
            field_source=str(field_payload.get("source", "")).strip(),
            assumptions=assumptions,
        )
    except KeyError as exc:
        raise ThroughputError(f"card {card_path} has no {exc.args[0]!r} entry") from exc

    baselines = [option.name for option in card.options if option.lever == "baseline"]
    if baselines != ["baseline"]:
        raise ThroughputError(
            f"card {card_path} marks {baselines} as the baseline; one option named "
            "'baseline' with the lever 'baseline' is what the comparison is read against"
        )
    if card.best not in {option.name for option in card.options}:
        raise ThroughputError(
            f"card {card_path} names {card.best!r} as best, which is not one of its options"
        )
    return card


def _comb(cfg: AcceleratorConfig, count: int) -> tuple[float, ...]:
    """A comb of ``count`` lines on the build's own grid, so a wider comb keeps the pitch."""
    start = float(cfg.wavelengths_um[0])
    if len(cfg.wavelengths_um) > 1:
        step = float(cfg.wavelengths_um[1] - cfg.wavelengths_um[0])
    else:
        step = 0.005
    return tuple(round(start + step * index, 6) for index in range(count))


def _scaled(cfg: AcceleratorConfig, option: ScaleOption) -> AcceleratorConfig:
    """The build's config with one option's overrides, ``K`` rebuilt as a comb."""
    overrides: dict[str, Any] = {
        key: value for key, value in option.overrides.items() if key != "K"
    }
    if "K" in option.overrides:
        overrides["wavelengths_um"] = _comb(cfg, int(option.overrides["K"]))
    try:
        return replace(cfg, **overrides)
    except (TypeError, ValueError) as exc:
        raise ThroughputError(f"option {option.name!r} cannot be applied: {exc}") from exc


def _port_counts(manifest: dict[str, Any], kind: str, pattern: str) -> list[int]:
    """How many ports of each ``kind`` block match ``pattern``: one count per block.

    Every block of the kind is counted, not the first one found: the plan's patterns are
    held to every block of their kind, so a drawing where two muxes have different channel
    counts would make this report's single line count describe only one of them.
    """
    counts = []
    for block in manifest.get("blocks") or []:
        if not isinstance(block, dict) or str(block.get("kind", "")) != kind:
            continue
        ports = block.get("ports") or {}
        counts.append(sum(1 for name in ports if fnmatch.fnmatchcase(str(name), pattern)))
    return counts


def _core_port_pairs(manifest: dict[str, Any]) -> list[tuple[int, int]]:
    """Input and output port counts for every ``freeform_core`` block in the manifest."""
    pairs: list[tuple[int, int]] = []
    for block in manifest.get("blocks") or []:
        if not isinstance(block, dict) or str(block.get("kind", "")) != CORE_KIND:
            continue
        ports = block.get("ports") or {}
        inputs = sum(
            1 for name in ports if fnmatch.fnmatchcase(str(name), LANE_PORT_PATTERN)
        )
        outputs = sum(
            1 for name in ports if fnmatch.fnmatchcase(str(name), CORE_OUT_PORT_PATTERN)
        )
        pairs.append((inputs, outputs))
    return pairs


def _core_ports_cover(manifest: dict[str, Any], lanes: int) -> bool:
    """True when every core block has ``lanes`` ports in both directions."""
    pairs = _core_port_pairs(manifest)
    return bool(pairs) and all(pair == (lanes, lanes) for pair in pairs)


def _core_em_solved(manifest: dict[str, Any]) -> bool:
    """True when every core block carries the ``em_verified`` status."""
    statuses = [
        str(block.get("status", ""))
        for block in manifest.get("blocks") or []
        if isinstance(block, dict) and str(block.get("kind", "")) == CORE_KIND
    ]
    return bool(statuses) and all(status == "em_verified" for status in statuses)


def _manifest_bounds(manifest: dict[str, Any]) -> tuple[float, float] | None:
    """The manifest's drawn width and height in um, or ``None`` when unreadable."""
    bounds = manifest.get("bounds_um") or {}
    if not isinstance(bounds, dict):
        return None
    try:
        return float(bounds["width"]), float(bounds["height"])
    except (KeyError, TypeError, ValueError):
        return None


def _bank_envelope_um(cfg: AcceleratorConfig, option: ScaleOption) -> tuple[float, float]:
    """The die width and height a bank's own envelope arithmetic gives."""
    from . import layout as layout_module

    envelope = layout_module.die_envelope_um(_scaled(cfg, option))
    return float(envelope["width_um"]), float(envelope["height_um"])


def _die(cfg: AcceleratorConfig) -> tuple[float, int]:
    """Drawn die area in mm2, and the dies a 200 mm wafer holds, from the floorplan.

    Imported here, not at module scope: ``pta throughput`` should not pull in a geometry
    library to multiply a width by a height, and the arithmetic is the same either way.
    """
    from . import layout as layout_module

    envelope = layout_module.die_envelope_um(cfg)
    width_mm = envelope["width_um"] / 1000.0
    height_mm = envelope["height_um"] / 1000.0
    return width_mm * height_mm, layout_module.dies_per_wafer(width_mm, height_mm)


def _check(name: str, passes: bool, detail: str) -> dict[str, Any]:
    return {"check": name, "passes": bool(passes), "detail": detail}


def _lane_bank_for_margin(
    cfg: AcceleratorConfig,
    option: ScaleOption,
    required: float,
    reference: dict[str, Any],
    card: ThroughputCard,
) -> dict[str, Any] | None:
    """The smallest lane count that clears ``required`` on both figures, moving only lanes.

    Lanes are the one lever that buys throughput and efficiency together, so the smallest
    lane bank a margin asks for is a number the model can find rather than a number someone
    picked. Throughput rises as the square of the lane count and power rises with it more
    slowly, so a bank that clears the margin is not the only one: every wider bank clears it
    too. That makes the answer a bisection over the lane counts instead of a walk — seven
    evaluations to the scan's thirty-five, and the same number, because the predicate is
    monotonic in the lane count. Every figure it returns is the one the scan returned.
    """
    probe = replace(option, overrides={"N": 1})
    evaluated: dict[int, dict[str, Any]] = {}

    def probe_at(lanes: int) -> dict[str, Any]:
        """The corner's figures at ``lanes``, and whether they clear the margin there."""
        if lanes not in evaluated:
            scaled = _scaled(cfg, replace(probe, overrides={"N": lanes}))
            result = metrics_module.evaluate(scaled, variation=False)
            macs = float(result["macs_per_symbol"]) * float(result["baud_ghz"]) * 1e9 / 1e12
            efficiency = macs / float(result["power_w"]["total"])
            evaluated[lanes] = {
                "clears": bool(
                    macs / reference["tops"] >= required
                    and (
                        efficiency / reference["tops_per_w"]
                        if reference["tops_per_w"]
                        else 0.0
                    )
                    >= required
                ),
                "scaled": scaled,
                "report": result,
                "macs": macs,
                "efficiency": efficiency,
            }
        return evaluated[lanes]

    # The widest bank decides whether any answer exists at all; below it the predicate is a
    # step, so the first count that clears is a bisection away.
    if not probe_at(LANE_SEARCH_LIMIT)["clears"]:
        return None
    low, high = 1, LANE_SEARCH_LIMIT
    best = LANE_SEARCH_LIMIT
    while low <= high:
        middle = (low + high) // 2
        if probe_at(middle)["clears"]:
            best, high = middle, middle - 1
        else:
            low = middle + 1
    found = probe_at(best)
    area_mm2, _ = _die(found["scaled"])
    power_w = float(found["report"]["power_w"]["total"])
    return {
        "lanes": best,
        "tops_ratio": found["macs"] / reference["tops"],
        "tops_per_w_ratio": (
            found["efficiency"] / reference["tops_per_w"]
            if reference["tops_per_w"]
            else 0.0
        ),
        "area_mm2": area_mm2,
        "power_w": power_w,
        "within_limits": bool(
            power_w <= card.power_limit_w and area_mm2 <= card.area_limit_mm2
        ),
        "search_limit": LANE_SEARCH_LIMIT,
        "model": f"{MODEL_MARK} at the assumed {float(found['report']['baud_ghz']):.0f} GBd",
    }


def _sweep_target(
    cfg: AcceleratorConfig,
    option: ScaleOption,
    required: float,
    reference: dict[str, Any],
    card: ThroughputCard,
    range_: AssumptionRange,
) -> dict[str, Any]:
    """Every corner of the assumed range, and the bank that holds the margin at all of them.

    The margin is a claim about a part, and the efficiency behind it rests on two terms the
    card only assumes. The bank returned here is the one the hardest corner needs, which is
    the one that holds the claim everywhere the card says those terms could sit; a bank that
    clears the nominal guess alone is a claim about one estimate, not about the part.
    """
    corners: list[dict[str, Any]] = []
    banks: list[dict[str, Any] | None] = []
    for laser_wpe in range_.laser_wpe:
        for trim_budget_mw in range_.trim_budget_mw:
            bank = _lane_bank_for_margin(
                replace(cfg, laser_wpe=laser_wpe, trim_budget_mw=trim_budget_mw),
                option,
                required,
                reference,
                card,
            )
            held = bank is not None and bank["within_limits"]
            corners.append(
                {
                    "laser_wpe": laser_wpe,
                    "trim_budget_mw": trim_budget_mw,
                    "lanes": None if bank is None else bank["lanes"],
                    "tops_ratio": None if bank is None else bank["tops_ratio"],
                    "tops_per_w_ratio": None if bank is None else bank["tops_per_w_ratio"],
                    "within_limits": bool(held),
                }
            )
            banks.append(bank if held else None)
    held_indexes = [index for index, bank in enumerate(banks) if bank is not None]
    # A corner that is short of lanes is the harder one, and a tie is broken by the terms
    # themselves: the lowest wall-plug and the highest trim are the hardest guess, so a bank
    # that holds where every corner needs the same count still names the corner the card
    # calls the worst rather than whichever corner the list happens to start with.
    hardest_index = max(
        held_indexes,
        key=lambda index: (
            corners[index]["lanes"],
            -corners[index]["laser_wpe"],
            corners[index]["trim_budget_mw"],
        ),
        default=None,
    )
    easiest_index = min(
        held_indexes,
        key=lambda index: (
            corners[index]["lanes"],
            -corners[index]["laser_wpe"],
            corners[index]["trim_budget_mw"],
        ),
        default=None,
    )
    card_lanes = int(option.overrides["N"])
    covered = [index for index in held_indexes if corners[index]["lanes"] <= card_lanes]
    complete = len(held_indexes) == len(corners)
    lane_bank = None
    if complete and hardest_index is not None:
        hardest = corners[hardest_index]
        lane_bank = {
            **banks[hardest_index],
            "corner": {
                "laser_wpe": hardest["laser_wpe"],
                "trim_budget_mw": hardest["trim_budget_mw"],
            },
        }
    nominal = next(
        (
            corner
            for corner in corners
            if corner["laser_wpe"] == float(cfg.laser_wpe)
            and corner["trim_budget_mw"] == float(cfg.trim_budget_mw)
        ),
        None,
    )
    return {
        "name": option.name,
        "margin": option.margin,
        "required_ratio": required,
        "card_lanes": card_lanes,
        "lanes_min": None if easiest_index is None else corners[easiest_index]["lanes"],
        "lanes_max": None if hardest_index is None else corners[hardest_index]["lanes"],
        "required_lanes": None if lane_bank is None else lane_bank["lanes"],
        "lane_bank": lane_bank,
        "easiest": None if easiest_index is None else corners[easiest_index],
        "hardest": None if hardest_index is None else corners[hardest_index],
        "nominal": nominal,
        "covered_corners": len(covered),
        "corner_count": len(corners),
        "covers_every_corner": bool(corners and len(covered) == len(corners)),
        "corners": corners,
        "model": f"{MODEL_MARK} from metrics.evaluate at each corner, not a measurement",
    }


def _row(cfg: AcceleratorConfig, option: ScaleOption, baseline_tops: float) -> dict[str, Any]:
    """One option evaluated by the model, with every figure marked for what it is."""
    scaled = _scaled(cfg, option)
    report = metrics_module.evaluate(scaled, variation=False)
    area_mm2, dies = _die(scaled)
    baud = float(report["baud_ghz"])
    return {
        "name": option.name,
        "lever": option.lever,
        "why": option.why,
        "needs": option.needs,
        "overrides": dict(option.overrides),
        "N": int(report["N"]),
        "K": int(report["K"]),
        "baud_ghz": baud,
        "tops": float(report["tops"]),
        "tops_mac": float(report["macs_per_symbol"]) * baud * 1e9 / 1e12,
        "tops_per_w": float(report["tops_per_w"]),
        "energy_per_mac_fj": float(report["energy_per_mac_fj"]),
        "enob_bits": float(report["enob_bits"]),
        "power_w": dict(report["power_w"]),
        "area_mm2": area_mm2,
        "dies_per_200mm_wafer": dies,
        "gain_tops_x": float(report["tops"]) / baseline_tops if baseline_tops else None,
        "model": f"{MODEL_MARK} at the assumed {baud:.0f} GBd; not a measurement",
    }


def report(
    card: ThroughputCard,
    cfg: AcceleratorConfig,
    metrics: dict[str, Any] | None = None,
    manifest: dict[str, Any] | None = None,
    *,
    core_drc: dict[str, Any] | None = None,
    deck_drc: dict[str, Any] | None = None,
    deck_lvs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate every option and hold the card to the numbers: baseline, floorplan, levers,
    baud, limits, best, marks.

    ``metrics`` is the build's ``metrics.json`` payload when it is there. The baseline
    option is the build's own config, so its figures have to match that file: a baseline
    that drifts from the artifact would make every gain in the table wrong by the drift.

    ``manifest`` is the build's ``layout_manifest.json`` when it is there, and it is the
    one the EM plan reads. The baseline row is the build's own die, so its area and its
    lane and line counts have to be the drawn ones, or this report and
    ``configs/em_solve_plan.yaml`` would describe two different chips.

    ``core_drc``, ``deck_drc`` and ``deck_lvs`` are the build's core DRC, electrical
    deck DRC and electrical LVS reports. A bank counts as drawn only when all three
    passed, along with the manifest's chip DRC, core EM status, ports and bounds.
    """
    baseline = next(option for option in card.options if option.lever == "baseline")
    base_scaled = _scaled(cfg, baseline)
    base_report = metrics_module.evaluate(base_scaled, variation=False)
    base_area, base_dies = _die(base_scaled)
    base_tops = float(base_report["tops"])
    baseline_row = _row(cfg, baseline, base_tops)
    rows = [baseline_row] + [
        _row(cfg, option, base_tops)
        for option in card.options
        if option.lever != "baseline"
    ]
    by_name = {row["name"]: row for row in rows}

    # -- baseline: the comparison column is the build, and metrics.json agrees ---------
    baseline_problems = []
    pairs = (
        (("tops",), baseline_row["tops"], "tops"),
        (("power_w", "total"), baseline_row["power_w"]["total"], "power_w.total"),
    )
    if metrics is not None:
        for path, ours, label in pairs:
            artifact: Any = metrics
            for step in path:
                artifact = artifact.get(step) if isinstance(artifact, dict) else None
            if artifact is None:
                baseline_problems.append(f"metrics.json has no {label}")
            elif abs(float(artifact) - float(ours)) > 1e-9:
                baseline_problems.append(
                    f"metrics.json says {float(artifact):.4f} {label} and the baseline option "
                    f"gives {float(ours):.4f}"
                )
        source = "and metrics.json agrees"
    else:
        source = "and metrics.json was not read"
    baseline_check = _check(
        "baseline",
        not baseline_problems,
        "; ".join(baseline_problems[:3])
        if baseline_problems
        else f"the baseline is the build's own config: {base_tops:.1f} TOPS, "
        f"{baseline_row['power_w']['total']:.2f} W, {base_area:.2f} mm2, {base_dies} dies, "
        f"{source}",
    )

    # -- floorplan: the baseline row is the die the layout drew, ports included ---------
    # `configs/em_solve_plan.yaml` is held to this same manifest, so the two cards share one
    # die here or the lane count in the plan and the lane count in this table can differ.
    floorplan: dict[str, Any] = {
        "width_mm": None,
        "height_mm": None,
        "area_mm2": None,
        "dies_per_200mm_wafer": None,
        "lanes": None,
        "lines": None,
    }
    floorplan_problems = []
    if manifest is None:
        floorplan_detail = (
            "the layout manifest was not read, so the baseline die is the model's own "
            f"{base_area:.2f} mm2 and {base_dies} dies and not a drawn die"
        )
    else:
        bounds = manifest.get("bounds_um") or {}
        drawn_width_um = drawn_height_um = None
        if isinstance(bounds, dict):
            try:
                drawn_width_um = float(bounds["width"])
                drawn_height_um = float(bounds["height"])
            except (KeyError, TypeError, ValueError):
                drawn_width_um = drawn_height_um = None
        if drawn_width_um is None or drawn_height_um is None:
            floorplan_problems.append(
                "the layout manifest has no bounds_um width and height, so its die cannot "
                "be compared with the baseline's"
            )
        else:
            from . import layout as layout_module

            width_mm = drawn_width_um / 1000.0
            height_mm = drawn_height_um / 1000.0
            area_mm2 = width_mm * height_mm
            dies = layout_module.dies_per_wafer(width_mm, height_mm)
            floorplan.update(
                {
                    "width_mm": width_mm,
                    "height_mm": height_mm,
                    "area_mm2": area_mm2,
                    "dies_per_200mm_wafer": dies,
                }
            )
            if abs(area_mm2 - base_area) > 1e-6 * max(1.0, area_mm2):
                floorplan_problems.append(
                    f"the layout drew {area_mm2:.4f} mm2 and the baseline row is "
                    f"{base_area:.4f} mm2; the die envelope and the drawing disagree"
                )
            if dies != base_dies:
                floorplan_problems.append(
                    f"the layout's die holds {dies} per wafer and the baseline row says "
                    f"{base_dies}"
                )
        for label, kind, pattern, ours in (
            ("lanes", CORE_KIND, LANE_PORT_PATTERN, baseline_row["N"]),
            ("lines", MUX_KIND, LINE_PORT_PATTERN, baseline_row["K"]),
        ):
            counts = _port_counts(manifest, kind, pattern)
            if not counts:
                floorplan_problems.append(
                    f"the layout manifest has no {kind} block, so its {label} cannot be "
                    f"counted against the baseline row's {int(ours)}"
                )
            elif len(set(counts)) > 1:
                floorplan_problems.append(
                    f"the layout's {kind} blocks disagree on {label}: {sorted(set(counts))}, "
                    f"so one number cannot stand for the drawing"
                )
            else:
                floorplan[label] = counts[0]
                if counts[0] != int(ours):
                    floorplan_problems.append(
                        f"the layout draws {counts[0]} {label} on its {kind} block and the "
                        f"baseline row has {int(ours)}; the card and the drawing disagree"
                    )
        if floorplan_problems:
            floorplan_detail = "; ".join(floorplan_problems[:3])
        else:
            floorplan_detail = (
                f"the baseline die is the layout's own: {floorplan['width_mm']:.2f} x "
                f"{floorplan['height_mm']:.2f} mm, {floorplan['area_mm2']:.2f} mm2, "
                f"{floorplan['dies_per_200mm_wafer']} dies, with "
                f"{floorplan['lanes']} lane(s) and {floorplan['lines']} line(s) drawn"
            )
    floorplan_check = _check("floorplan", not floorplan_problems, floorplan_detail)

    # -- build: is a target's bank a die the layout drew, or arithmetic? ----------------
    # The field check holds a target to a published part's figures and the floorplan check
    # holds the baseline to the drawn die. Neither says whether a target's own lane bank
    # was ever drawn: a bank the chip has not grown to is `die_envelope_um` arithmetic, and
    # its ratios describe a part the tree would still have to build. This check names the
    # stages that would make it one, so "31 lanes" reads as the model number it is with its
    # next step beside it.
    core_acceptance = _core_step_acceptance()
    # The layout and manifest lines are not wording chosen here: they restate the
    # facts the floorplan check and the build check already compare. The layout line
    # names the die envelope and the port patterns the floorplan check counts; the
    # manifest line adds the observations the build check needs before a bank counts
    # as drawn: both core port directions, the bank bounds, the EM core status and the
    # `drc` `passes` flag.
    acceptance_lines = {
        "core": core_acceptance,
        "layout": (
            "a `layout_manifest.json` whose `bounds_um` is the bank's "
            f"`die_envelope_um` die, whose {CORE_KIND} block has the bank's "
            f"`{LANE_PORT_PATTERN}` and `{CORE_OUT_PORT_PATTERN}` lane ports and "
            f"whose {MUX_KIND} block has the build's `{LINE_PORT_PATTERN}` line ports"
        ),
        "manifest": (
            f"a `layout_manifest.json` whose {CORE_KIND} block has the bank's "
            f"`{LANE_PORT_PATTERN}` and `{CORE_OUT_PORT_PATTERN}` lane ports and an "
            f"`em_verified` status, whose {MUX_KIND} block has the build's "
            f"`{LINE_PORT_PATTERN}` line ports, whose `bounds_um` matches the bank's "
            "die envelope, and whose `drc` `passes` is true, with core DRC and the "
            "electrical deck's DRC and LVS passing"
        ),
    }
    chip_drc_passes = (
        None if manifest is None else bool((manifest.get("drc") or {}).get("passes"))
    )
    core_drc_passes = None if core_drc is None else bool(core_drc.get("passes"))
    deck_drc_passes = None if deck_drc is None else bool(deck_drc.get("passes"))
    deck_lvs_passes = None if deck_lvs is None else bool(deck_lvs.get("passes"))
    core_em_solved = None if manifest is None else _core_em_solved(manifest)
    build: dict[str, Any] = {
        "drawn": {
            "lanes": floorplan["lanes"],
            "lines": floorplan["lines"],
            "core_em_solved": core_em_solved,
            "chip_drc_passes": chip_drc_passes,
            "core_drc_passes": core_drc_passes,
            "deck_drc_passes": deck_drc_passes,
            "deck_lvs_passes": deck_lvs_passes,
        },
        "steps": [
            {
                "step": name,
                "needs": needs,
                "acceptance": acceptance_lines.get(name, acceptance),
                "decided_by": BUILD_STEP_SOURCES[name],
            }
            for name, needs, acceptance in BUILD_STEPS
        ],
        "targets": [],
        "options": [],
    }
    build_problems: list[str] = []
    manifest_bounds = _manifest_bounds(manifest) if manifest is not None else None
    for option in card.options:
        row = by_name[option.name]
        lanes, lines = int(row["N"]), int(row["K"])
        expected_width, expected_height = _bank_envelope_um(cfg, option)
        bounds_match = bool(
            manifest_bounds is not None
            and abs(manifest_bounds[0] - expected_width)
            <= 1e-6 * max(1.0, expected_width)
            and abs(manifest_bounds[1] - expected_height)
            <= 1e-6 * max(1.0, expected_height)
        )
        ports_match = bool(
            manifest is not None
            and _core_ports_cover(manifest, lanes)
            and floorplan["lines"] == lines
        )
        drawn = bool(
            ports_match
            and bounds_match
            and core_em_solved is True
            and chip_drc_passes is True
            and core_drc_passes is True
            and deck_drc_passes is True
            and deck_lvs_passes is True
        )
        steps = [] if drawn else [name for name, _, _ in BUILD_STEPS]
        # Every option says whether the layout draws its bank, not only the targets: a
        # non-target option that moves the lane count is `die_envelope_um` arithmetic too
        # until the drawing has that many lanes on those lines, its bounds match the bank,
        # its core is EM-solved and all three DRC reports passed.
        build["options"].append(
            {
                "name": option.name,
                "lever": option.lever,
                "lanes": lanes,
                "lines": lines,
                "drawn": drawn,
                "steps": steps,
            }
        )
        if option.lever != TARGET_LEVER:
            continue
        build["targets"].append(
            {
                "name": option.name,
                "lanes": lanes,
                "lines": lines,
                "drawn": drawn,
                "steps": steps,
            }
        )
        if drawn:
            continue
        # A drawing that carries the bank's ports but fails any other condition is not a
        # build either: the ports say the bank was drawn, the bounds, core solve and DRC
        # reports say whether the drawing and the solved core behind it can be built.
        if manifest is not None and ports_match:
            reasons: list[str] = []
            if not bounds_match:
                if manifest_bounds is None:
                    reasons.append("its `bounds_um` is missing")
                else:
                    reasons.append(
                        f"its bounds {manifest_bounds[0]:.3f} x {manifest_bounds[1]:.3f} um "
                        f"do not match the {lanes}-lane bank's {expected_width:.3f} x "
                        f"{expected_height:.3f} um die envelope"
                    )
            if core_em_solved is not True:
                reasons.append("its freeform core is not EM-solved")
            if chip_drc_passes is not True:
                reasons.append("its chip DRC did not pass")
            if core_drc_passes is not True:
                reasons.append("its core DRC did not pass")
            if deck_drc_passes is not True:
                reasons.append("its electrical deck DRC did not pass")
            if deck_lvs_passes is not True:
                reasons.append("its electrical deck LVS did not pass")
            build_problems.append(
                f"the layout draws {lanes} lanes on {lines} lines and {option.name} is "
                "not a built bank yet: " + "; ".join(reasons)
            )
    analytic = [entry for entry in build["targets"] if not entry["drawn"]]
    # The non-target options at another lane count get the same verdict beside the targets.
    undrawn_options = [
        entry
        for entry in build["options"]
        if entry["lever"] != TARGET_LEVER and not entry["drawn"]
    ]
    option_detail = ""
    if undrawn_options:
        option_detail = (
            "; options at another lane count are not drawn either: "
            + ", ".join(
                f"{entry['name']} at {entry['lanes']} lanes" for entry in undrawn_options
            )
        )
    if build_problems:
        build_detail = "; ".join(build_problems[:3])
    elif not analytic:
        build_detail = (
            f"every target bank is the drawn die: {floorplan['lanes']} lanes and "
            f"{floorplan['lines']} lines, core EM-solved, core DRC, chip DRC and "
            "electrical deck DRC/LVS passed" + option_detail
        )
    else:
        banks = ", ".join(
            f"{entry['name']} at {entry['lanes']} lanes on {entry['lines']} lines"
            for entry in analytic
        )
        if floorplan["lanes"] is None:
            drawn = "no layout manifest was read"
        else:
            drawn = (
                f"the layout draws {floorplan['lanes']} lanes and "
                f"{floorplan['lines']} lines"
            )
        build_detail = (
            f"{drawn}, so these target banks are `die_envelope_um` arithmetic, not a "
            f"build: {banks}; each needs "
            + "; ".join(needs for _, needs, _ in BUILD_STEPS)
            + option_detail
        )
    build_check = _check("build", not build_problems, build_detail)

    # -- ports: does a bank's port row fit the region the core is solved in? -----------
    # Throughput rises as the square of the lane count without asking whether that many
    # ports fit: the ports sit at `port_pitch`, and each outer port needs
    # `port_edge_margin_um` clear to the design edge, so a bank needs
    # (lanes - 1) * `port_pitch` + 2 * `port_edge_margin_um` of region height. The drawn
    # build's four lanes fit the golden 20 um region; the 31-lane Lightmatter bank needs
    # 124 um (configs/pta_31lane.yaml sets design_ly 124 um for it), and the 35- and
    # 40-lane banks need 140 and 160 um, so their numbers describe a solve the golden
    # region cannot host until it grows. This check states the requirement for every
    # target bank and fails a drawing whose own port row cannot fit the region with that
    # margin.
    ports: dict[str, Any] = {
        "port_pitch_um": float(cfg.port_pitch),
        "edge_margin_um": float(cfg.port_edge_margin_um),
        "design_ly_um": float(cfg.design_ly),
        "targets": [],
    }
    ports_problems: list[str] = []
    for entry in build["targets"]:
        span_um = (entry["lanes"] - 1) * float(cfg.port_pitch)
        margin_um = float(cfg.port_edge_margin_um)
        required_um = span_um + 2.0 * margin_um
        fits = required_um <= float(cfg.design_ly)
        ports["targets"].append(
            {
                "name": entry["name"],
                "lanes": entry["lanes"],
                "lines": entry["lines"],
                "span_um": span_um,
                "edge_margin_um": margin_um,
                "required_um": required_um,
                "design_ly_um": float(cfg.design_ly),
                "fits": fits,
                "drawn": entry["drawn"],
            }
        )
        if not fits and entry["drawn"]:
            ports_problems.append(
                f"the layout draws {entry['lanes']} lanes whose port row spans {span_um:g} "
                f"um and needs {margin_um:g} um clear at each edge, {required_um:g} um in "
                f"all against the {float(cfg.design_ly):g} um design_ly; that drawing cannot "
                "hold the row it claims"
            )
    wide = [entry for entry in ports["targets"] if not entry["fits"]]
    if ports_problems:
        ports_detail = "; ".join(ports_problems[:3])
    elif not wide:
        ports_detail = (
            f"every target bank's port row fits the {float(cfg.design_ly):g} um design_ly "
            f"with {float(cfg.port_edge_margin_um):g} um clear at each edge at the "
            f"{float(cfg.port_pitch):g} um port pitch"
        )
    else:
        banks = "; ".join(
            f"{entry['name']}'s {entry['lanes']} lanes span {entry['span_um']:g} um and "
            f"need {entry['required_um']:g} um with edge margin"
            for entry in wide
        )
        ports_detail = (
            f"{banks} at the {float(cfg.port_pitch):g} um port pitch against the "
            f"{float(cfg.design_ly):g} um design_ly, so the region would have to grow before "
            "those banks are drawn"
        )
    ports_check = _check("ports", not ports_problems, ports_detail)


    # -- levers: every lever the card names has an option -----------------------------
    covered = {option.lever for option in card.options}
    missing_levers = [lever for lever in LEVERS if lever not in covered]
    lever_check = _check(
        "levers",
        not missing_levers,
        f"no option moves {missing_levers}; every lever needs one"
        if missing_levers
        else f"{len(LEVERS)} lever(s) covered by "
        f"{sum(1 for option in card.options if option.lever in LEVERS)} option(s): "
        + ", ".join(LEVERS),
    )

    # -- baud: a rate above the assumed one names what would have to be measured ------
    assumed = float(base_report["baud_ghz"])
    baud_problems = []
    for row in rows:
        if row["baud_ghz"] > assumed and not row["needs"]:
            baud_problems.append(
                f"{row['name']} runs at {row['baud_ghz']:.0f} GBd, above the assumed "
                f"{assumed:.0f} GBd, and names nothing that would have to be measured first"
            )
        elif row["baud_ghz"] <= assumed and row["needs"]:
            baud_problems.append(
                f"{row['name']} is at or below the assumed {assumed:.0f} GBd and still asks "
                f"for {row['needs']!r}; that need belongs to a faster option"
            )
    baud_check = _check(
        "baud",
        not baud_problems,
        "; ".join(baud_problems[:3])
        if baud_problems
        else f"every option above the assumed {assumed:.0f} GBd names what has to be measured "
        f"first ({sum(1 for row in rows if row['baud_ghz'] > assumed)} option(s))",
    )

    # -- limits: the best option fits the power and the die the card allows -----------
    for row in rows:
        row["within_limits"] = bool(
            row["power_w"]["total"] <= card.power_limit_w
            and row["area_mm2"] <= card.area_limit_mm2
        )
    best_row = by_name[card.best]
    limit_problems = []
    if best_row["power_w"]["total"] > card.power_limit_w:
        limit_problems.append(
            f"the card's best option {card.best!r} draws "
            f"{best_row['power_w']['total']:.2f} W, over the {card.power_limit_w:.2f} W limit"
        )
    if best_row["area_mm2"] > card.area_limit_mm2:
        limit_problems.append(
            f"the card's best option {card.best!r} is {best_row['area_mm2']:.2f} mm2, over "
            f"the {card.area_limit_mm2:.2f} mm2 limit"
        )
    limit_check = _check(
        "limits",
        not limit_problems,
        "; ".join(limit_problems[:3])
        if limit_problems
        else f"{sum(1 for row in rows if row['within_limits'])} of {len(rows)} option(s) fit "
        f"{card.power_limit_w:.0f} W and {card.area_limit_mm2:.0f} mm2, and the card's best "
        "option is one of them",
    )

    # -- best: the model decides which option wins on TOPS/W --------------------------
    fitting = [row for row in rows if row["within_limits"]]
    if not fitting:
        best_check = _check(
            "best", False, "no option fits the card's limits, so there is nothing to prefer"
        )
    else:
        winner = max(fitting, key=lambda row: row["tops_per_w"])
        if winner["name"] == card.best:
            best_check = _check(
                "best",
                True,
                f"{card.best!r} is the model's own best inside the limits: "
                f"{best_row['tops']:.1f} TOPS at {best_row['tops_per_w']:.2f} TOPS/W and "
                f"{best_row['energy_per_mac_fj']:.0f} fJ/MAC",
            )
        else:
            best_check = _check(
                "best",
                False,
                f"the card calls {card.best!r} best at {best_row['tops_per_w']:.2f} TOPS/W; "
                f"inside the limits the model gives {winner['name']!r} "
                f"{winner['tops_per_w']:.2f} TOPS/W",
            )

    # -- marks: every row carries its rate and the words "model output" ---------------
    mark_problems = [
        f"{row['name']} carries {row['model']!r}"
        for row in rows
        if MODEL_MARK not in str(row.get("model", ""))
        or f"{row['baud_ghz']:.0f} GBd" not in str(row.get("model", ""))
    ]
    mark_check = _check(
        "marks",
        not mark_problems,
        "; ".join(mark_problems[:3])
        if mark_problems
        else f"all {len(rows)} row(s) name their baud rate and say '{MODEL_MARK}'",
    )

    # -- field: each target option against the published part it names ------------------
    # The card's `field` section is the only place this report holds someone else's number.
    # Those numbers are not always counted the way ours are: a vendor quoting FLOPS counts a
    # multiply and an add as two operations, and our TOPS counts one per MAC. Every reference
    # says which it is, and is brought to one operation per MAC before a ratio is taken; the
    # report states the basis, so a reader can see the GPU row was halved rather than wonder.
    field_block: dict[str, Any] = {
        "source": card.field_source,
        "basis": (
            "one operation per multiply-accumulate, on both sides: this model's TOPS counts "
            "a multiply and an add separately, so its figures are halved here, and a "
            "reference that already counts MACs is not"
        ),
        "references": [],
        "targets": [],
    }
    field_problems: list[str] = []
    reference_by_name: dict[str, dict[str, Any]] = {}
    for reference in card.references:
        derived = (
            reference.tops / reference.power_w
            if reference.tops is not None and reference.power_w
            else None
        )
        stated = reference.tops_per_w
        if derived is not None and stated is not None:
            if abs(derived - stated) > 1e-2 * stated:
                field_problems.append(
                    f"reference {reference.name!r} states {stated:.2f} TOPS/W and its "
                    f"{reference.tops:.1f} TOPS over {reference.power_w:.1f} W is "
                    f"{derived:.2f}; one of the two is wrong"
                )
        published_efficiency = float(stated if stated is not None else derived or 0.0)
        per_mac = OPS_PER_MAC[reference.counts]
        entry = {
            "name": reference.name,
            "counts": reference.counts,
            "counts_per_mac": per_mac,
            "tops_published": reference.tops,
            "tops": None if reference.tops is None else reference.tops / per_mac,
            "power_w": reference.power_w,
            "tops_per_w_published": published_efficiency,
            "tops_per_w": published_efficiency / per_mac,
            "tops_per_w_derived": stated is None,
            "note": reference.note,
        }
        reference_by_name[reference.name] = entry
        field_block["references"].append(entry)

    # -- sweep: the margin held across the range of the unmeasured power terms ----------
    # A margin over a measured part is only as good as the two numbers behind the efficiency:
    # the laser wall-plug and the trimmer budget. Both are assumptions, so the card states a
    # range for them and this reports the lane count every corner of that range needs. A
    # target whose lead holds at the card's own guess and nowhere else is then visible here,
    # beside the ratios it was claimed from.
    sweep_block: dict[str, Any] = {
        "source": card.assumptions.source if card.assumptions else "",
        "laser_wpe": list(card.assumptions.laser_wpe) if card.assumptions else [],
        "trim_budget_mw": list(card.assumptions.trim_budget_mw) if card.assumptions else [],
        "targets": [],
    }
    sweep_problems: list[str] = []
    sweep_by_name: dict[str, dict[str, Any]] = {}
    margin_targets = [
        option for option in card.options if option.lever == TARGET_LEVER and option.margin
    ]
    if margin_targets and card.assumptions is None:
        sweep_problems.append(
            f"{', '.join(option.name for option in margin_targets)} state a margin and the card "
            "states no range for the assumptions behind the efficiency, so a lead that rests "
            "on the laser wall-plug or the trimmer budget is not stated"
        )
    for option in margin_targets:
        if card.assumptions is None or set(option.overrides) != {"N"}:
            continue
        reference = reference_by_name.get(option.reference or "")
        if reference is None:
            continue
        required = 1.0 + option.margin
        swept = _sweep_target(cfg, option, required, reference, card, card.assumptions)
        sweep_block["targets"].append(swept)
        sweep_by_name[option.name] = swept
        unreachable = [
            corner
            for corner in swept["corners"]
            if corner["lanes"] is None or not corner["within_limits"]
        ]
        for corner in unreachable[:1]:
            need = (
                f"needs {corner['lanes']} lanes"
                if corner["lanes"] is not None
                else f"no lane count up to {LANE_SEARCH_LIMIT} holds it"
            )
            sweep_problems.append(
                f"{option.name} keeps its {option.margin:.0%} margin only at an assumed "
                f"{corner['laser_wpe']:.0%} laser wall-plug and {corner['trim_budget_mw']:.1f} "
                f"mW trim; at {corner['laser_wpe']:.0%} and {corner['trim_budget_mw']:.1f} mW "
                f"it {need} inside the card's limits"
            )
        # The card's lane count has to hold the margin at every corner the card states, or the
        # lead it claims is a lead at one guess of two numbers nobody has measured.
        if swept["required_lanes"] is not None and swept["card_lanes"] < swept["required_lanes"]:
            hard = swept["hardest"]
            sweep_problems.append(
                f"{option.name} carries {swept['card_lanes']} lanes and its "
                f"{option.margin:.0%} margin needs {swept['required_lanes']} at "
                f"{hard['laser_wpe']:.0%} laser wall-plug and {hard['trim_budget_mw']:.1f} mW "
                f"trim, the hardest corner of the stated range; set N: {swept['required_lanes']}"
            )
    if (
        card.assumptions is not None
        and margin_targets
        and not sweep_problems
        and not sweep_block["targets"]
        and all(set(option.overrides) == {"N"} for option in margin_targets)
    ):
        sweep_problems.append(
            "the card states a margin but the sweep could not read a target option that moves "
            "lanes and nothing else, so no lane count can be reported for it"
        )
    if sweep_problems:
        sweep_detail = "; ".join(sweep_problems[:3])
    elif not sweep_block["targets"]:
        sweep_detail = (
            "the card states no margin over a published part, so there is no lead to hold "
            "across the assumptions"
            if not margin_targets
            else "the card's margin sits on an option that moves more than lanes, so there is "
            "no lane count to search for; the field check names that option"
        )
    else:
        parts = []
        for swept in sweep_block["targets"]:
            if swept["easiest"] is None or swept["hardest"] is None:
                parts.append(f"{swept['name']} clears no corner of the stated range")
                continue
            easy, hard = swept["easiest"], swept["hardest"]
            parts.append(
                f"{swept['name']} keeps its {swept['margin']:.0%} margin from "
                f"{easy['lanes']} lanes at {easy['laser_wpe']:.0%} wall-plug and "
                f"{easy['trim_budget_mw']:.1f} mW trim to {hard['lanes']} lanes at "
                f"{hard['laser_wpe']:.0%} and {hard['trim_budget_mw']:.1f} mW; the "
                f"{swept['card_lanes']} lanes it carries hold it in "
                f"{swept['covered_corners']} of {swept['corner_count']} corners, so it is "
                f"the hardest corner ({hard['laser_wpe']:.0%} wall-plug and "
                f"{hard['trim_budget_mw']:.1f} mW trim) that sets the bank"
            )
        sweep_detail = "; ".join(parts)
    sweep_check = _check("sweep", not sweep_problems, sweep_detail)

    for option in card.options:
        if option.lever != TARGET_LEVER:
            continue
        row = by_name[option.name]
        reference = reference_by_name.get(option.reference or "")
        if reference is None:  # the loader refuses this; keep the report honest anyway
            field_problems.append(
                f"{option.name} names reference {option.reference!r}, which the card's "
                "field section does not describe"
            )
            continue
        # Both sides in MACs: ours through `tops_mac`, the reference through `counts`.
        ours_tops = row["tops_mac"]
        ours_efficiency = ours_tops / row["power_w"]["total"]
        if reference["tops"] is None:
            field_problems.append(
                f"{option.name} names {reference['name']!r}, which states no "
                "throughput; a target is measured against a count, so its reference "
                "has to carry one"
            )
            continue
        tops_ratio = ours_tops / reference["tops"]
        efficiency_ratio = (
            ours_efficiency / reference["tops_per_w"] if reference["tops_per_w"] else 0.0
        )
        over_area = max(0.0, row["area_mm2"] - card.area_limit_mm2)
        over_power = max(0.0, row["power_w"]["total"] - card.power_limit_w)
        # The lead the card asks for. A margin is the card's own answer to a part whose power
        # terms are assumptions: a target that only just clears it would lose the lead to the
        # next estimate, so the card states the lead it claims and the report holds it there.
        required = 1.0 + (option.margin or 0.0)
        clears_tops = tops_ratio >= required
        clears_efficiency = efficiency_ratio >= required
        # The margin is a lead, and the bank that holds it is the model's to find. That bank
        # is the sweep's: it has to hold the margin at every corner of the assumed range, not
        # at the nominal guess alone, so this check and the sweep read one number. Only a
        # target that moves nothing but lanes is searchable; another lever means "the smallest
        # lane count" does not describe the option being set.
        lane_bank = None
        if option.margin is not None:
            if set(option.overrides) != {"N"}:
                field_problems.append(
                    f"{option.name} states a margin and moves {sorted(option.overrides)}; the "
                    "model can only say which lane count clears that margin when lanes are "
                    "the only thing the option moves"
                )
            elif card.assumptions is not None:
                lane_bank = sweep_by_name.get(option.name, {}).get("lane_bank")
        field_block["targets"].append(
            {
                "name": option.name,
                "reference": reference["name"],
                "basis": field_block["basis"],
                "counts": reference["counts"],
                "tops": row["tops"],
                "tops_mac": ours_tops,
                "tops_per_w": row["tops_per_w"],
                "tops_per_w_mac": ours_efficiency,
                "reference_tops": reference["tops"],
                "reference_tops_published": reference["tops_published"],
                "reference_tops_per_w": reference["tops_per_w"],
                "reference_tops_per_w_published": reference["tops_per_w_published"],
                "tops_ratio": tops_ratio,
                "tops_per_w_ratio": efficiency_ratio,
                "margin": option.margin,
                "required_ratio": required,
                "lane_bank": lane_bank,
                "beats_tops": bool(tops_ratio >= 1.0),
                "beats_efficiency": bool(efficiency_ratio >= 1.0),
                "clears_margin": bool(clears_tops and clears_efficiency),
                "meets": bool(tops_ratio >= required and efficiency_ratio >= required),
                "dominated": bool(tops_ratio < 1.0 and efficiency_ratio < 1.0),
                "area_mm2": row["area_mm2"],
                "area_limit_mm2": card.area_limit_mm2,
                "over_area_mm2": over_area,
                "over_power_w": over_power,
                "within_limits": row["within_limits"],
                "model": row["model"],
            }
        )
        # A lane count the model did not pick is a number that goes stale the moment a config
        # field moves. The report names the setting the margin asks for, so a card that has
        # drifted is fixed from this line rather than from a test that failed elsewhere.
        if lane_bank is not None and lane_bank["lanes"] != int(option.overrides["N"]):
            field_problems.append(
                f"{option.name} sets N: {int(option.overrides['N'])} and the smallest lane bank "
                f"that holds {reference['name']!r} by {option.margin:.0%} across the card's "
                f"assumed range is {lane_bank['lanes']} lanes "
                f"({lane_bank['tops_ratio']:.2f}x throughput, "
                f"{lane_bank['tops_per_w_ratio']:.2f}x efficiency at its hardest corner); "
                f"set N: {lane_bank['lanes']}"
            )
        elif (
            option.margin is not None
            and card.assumptions is not None
            and set(option.overrides) == {"N"}
            and lane_bank is None
        ):
            field_problems.append(
                f"{option.name} states a {option.margin:.0%} margin over {reference['name']!r} "
                f"and no lane count up to {LANE_SEARCH_LIMIT} holds it at every corner of the "
                "card's assumed range, so lanes alone do not buy that lead there"
            )
        # A target is a claim about a part it intends to answer. With a margin stated, the
        # claim is the lead, so anything short of it on either figure fails. Without one, being
        # behind on one figure is a trade worth reading and being behind on both answers
        # nothing. Both ratios are printed either way.
        if option.margin is not None:
            short = []
            if not clears_tops:
                short.append(
                    f"throughput {tops_ratio:.2f}x ({ours_tops:.1f} against "
                    f"{reference['tops']:.1f} MAC/s)"
                )
            if not clears_efficiency:
                short.append(
                    f"efficiency {efficiency_ratio:.2f}x ({ours_efficiency:.2f} against "
                    f"{reference['tops_per_w']:.2f} MAC/W)"
                )
            if short:
                field_problems.append(
                    f"{option.name} states a {option.margin:.0%} margin over "
                    f"{reference['name']!r} and misses it on " + " and ".join(short)
                )
        elif tops_ratio < 1.0 and efficiency_ratio < 1.0:
            field_problems.append(
                f"{option.name} is behind {reference['name']!r} on both counts: "
                f"{tops_ratio:.2f}x its throughput ({ours_tops:.1f} against "
                f"{reference['tops']:.1f} MAC/s) and {efficiency_ratio:.2f}x its efficiency "
                f"({ours_efficiency:.2f} against {reference['tops_per_w']:.2f} MAC/W)"
            )

    if field_problems:
        field_detail = "; ".join(field_problems[:3])
    elif not field_block["targets"]:
        field_detail = (
            "the card names no target option, so nothing is measured against the published "
            "field this report exists for"
        )
        field_problems.append(field_detail)
    else:
        parts = []
        for target in field_block["targets"]:
            line = (
                f"{target['name']} is {target['tops_ratio']:.2f}x {target['reference']} on "
                f"throughput and {target['tops_per_w_ratio']:.2f}x on efficiency, in MACs"
            )
            if target["margin"] is not None:
                line += (
                    f", clear of the {target['margin']:.0%} margin the card asks for on both "
                    "figures"
                )
            if target["lane_bank"] is not None:
                line += (
                    f", and {target['lane_bank']['lanes']} lanes is the smallest bank that "
                    "holds it at every corner of the card's assumed range"
                )
            if target["counts"] != "mac":
                line += (
                    f" (the {target['reference']} figure counts {target['counts']}, so its "
                    f"{target['reference_tops_published']:.0f} is "
                    f"{target['reference_tops']:.0f} MAC/s)"
                )
            if target["over_area_mm2"] > 0.0:
                line += (
                    f", and its die is {target['over_area_mm2']:.1f} mm2 over the "
                    f"{card.area_limit_mm2:.0f} mm2 limit"
                )
            elif target["over_power_w"] > 0.0:
                line += (
                    f", and it draws {target['over_power_w']:.1f} W over the "
                    f"{card.power_limit_w:.0f} W limit"
                )
            else:
                line += ", inside both limits"
            parts.append(line)
        field_detail = "; ".join(parts)
    field_check = _check("field", not field_problems, field_detail)

    checks = [
        baseline_check,
        floorplan_check,
        build_check,
        ports_check,
        lever_check,
        baud_check,
        limit_check,
        best_check,
        mark_check,
        field_check,
        sweep_check,
    ]
    failures = [check for check in checks if not check["passes"]]
    return {
        "card": card.name,
        "status": card.status,
        "source": card.source,
        "figures": f"every figure is a {MODEL_MARK} from metrics.evaluate at the option's "
        f"own baud rate, not a measurement: no part of this chip exists",
        "assumed_baud_ghz": assumed,
        "limits": {"power_w": card.power_limit_w, "area_mm2": card.area_limit_mm2},
        "baseline": {
            "name": baseline.name,
            "tops": base_tops,
            "power_w": baseline_row["power_w"],
            "tops_per_w": baseline_row["tops_per_w"],
            "area_mm2": base_area,
            "dies_per_200mm_wafer": base_dies,
        },
        "floorplan": floorplan,
        "build": build,
        "ports": ports,
        "counts": {
            "options": len(rows),
            "levers": len(LEVERS),
            "within_limits": sum(1 for row in rows if row["within_limits"]),
            "above_assumed_baud": sum(1 for row in rows if row["baud_ghz"] > assumed),
        },
        "best": card.best,
        "best_row": best_row,
        "field": field_block,
        "sweep": sweep_block,
        "options": rows,
        "checks": checks,
        "failures": failures,
        "passes": not failures,
    }


@dataclass(frozen=True)
class ThroughputResult:
    """The report and the file it was written to."""

    report: dict[str, Any]
    report_path: Path


def _write(payload: dict[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    return target


def _load_json(path: str | Path) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ThroughputError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ThroughputError(f"{path} is not a JSON object")
    return payload


def run(
    cfg: AcceleratorConfig,
    card_path: str | Path | None = None,
    metrics_path: str | Path | None = None,
    metrics: dict[str, Any] | None = None,
    manifest_path: str | Path | None = None,
) -> ThroughputResult:
    """Evaluate the card's options and check them, writing ``throughput_report.json``.

    ``metrics`` is the payload the pipeline has just computed. Without it the build's
    ``metrics.json`` is read when it is there, so `pta throughput` on its own still holds
    the baseline to the artifact rather than to a fresh evaluation of the same config.
    The layout manifest and the core DRC and electrical deck DRC/LVS reports are read the
    same way, so a bank counts as drawn only on the build's own reports.
    """
    card = load_card(card_path)
    payload = metrics
    if payload is None:
        metrics_file = Path(metrics_path) if metrics_path is not None else cfg.path("metrics")
        payload = _load_json(metrics_file) if metrics_file.is_file() else None
    manifest_file = Path(manifest_path) if manifest_path is not None else cfg.path("layout")
    manifest = _load_json(manifest_file) if manifest_file.is_file() else None
    core_drc_file = cfg.path("drc_core")
    core_drc = _load_json(core_drc_file) if core_drc_file.is_file() else None
    deck_drc_file = cfg.path("deck_drc")
    deck_drc = _load_json(deck_drc_file) if deck_drc_file.is_file() else None
    deck_lvs_file = cfg.path("deck_lvs")
    deck_lvs = _load_json(deck_lvs_file) if deck_lvs_file.is_file() else None
    result = report(
        card,
        cfg,
        payload,
        manifest,
        core_drc=core_drc,
        deck_drc=deck_drc,
        deck_lvs=deck_lvs,
    )
    return ThroughputResult(report=result, report_path=_write(result, cfg.path("scaling")))


def summarize(payload: dict[str, Any]) -> str:
    """One line for the CLI: the option count, the best one and the failures."""
    verdict = "PASS" if payload["passes"] else "FAIL"
    counts = payload["counts"]
    best = payload["best_row"]
    return (
        f"{verdict} throughput options ({payload['status']}) at the assumed "
        f"{payload['assumed_baud_ghz']:.0f} GBd: {counts['options']} option(s), "
        f"{counts['within_limits']} inside the limits, best {payload['best']} at "
        f"{best['tops']:.1f} TOPS and {best['tops_per_w']:.2f} TOPS/W "
        f"(model outputs), {len(payload['failures'])} failed check(s)"
    )
