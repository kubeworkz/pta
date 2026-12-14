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
  with a margin moves nothing but the lane count, the check also searches for the smallest
  lane bank that clears that margin and reports it: a card whose lane count has gone stale
  is then told the setting it should carry, instead of a test elsewhere failing with it.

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

#: The block kinds whose port count *is* the lane count and the line count. They are the
#: kinds ``configs/em_solve_plan.yaml`` orders, so a rename shows up here as a failure
#: rather than as a report that quietly stopped looking.
CORE_KIND = "freeform_core"
MUX_KIND = "wdm_mux"
LANE_PORT_PATTERN = "IN_*"
LINE_PORT_PATTERN = "CH_IN_*"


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
    tops: float
    power_w: float | None
    tops_per_w: float | None
    counts: str
    note: str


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
            if power_w is None and tops_per_w is None:
                raise ThroughputError(
                    f"{where} states neither power_w nor tops_per_w; one of them is how "
                    "the efficiency is read"
                )
            references.append(
                FieldReference(
                    name=name,
                    tops=_number(entry, "tops", where),
                    power_w=None if power_w is None else _number(entry, "power_w", where),
                    tops_per_w=(
                        None if tops_per_w is None else _number(entry, "tops_per_w", where)
                    ),
                    counts=counts,
                    note=str(entry.get("note", "")).strip(),
                )
            )
        field_names = {reference.name for reference in references}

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
    picked. The search starts from one lane and stops at the first count that clears both
    figures, so the answer is the smallest one and not merely a working one.
    """
    probe = replace(option, overrides={"N": 1})
    for lanes in range(1, LANE_SEARCH_LIMIT + 1):
        probe = replace(probe, overrides={"N": lanes})
        scaled = _scaled(cfg, probe)
        evaluated = metrics_module.evaluate(scaled, variation=False)
        macs = float(evaluated["macs_per_symbol"]) * float(evaluated["baud_ghz"]) * 1e9 / 1e12
        efficiency = macs / float(evaluated["power_w"]["total"])
        tops_ratio = macs / reference["tops"]
        efficiency_ratio = efficiency / reference["tops_per_w"] if reference["tops_per_w"] else 0.0
        if tops_ratio >= required and efficiency_ratio >= required:
            area_mm2, _ = _die(scaled)
            power_w = float(evaluated["power_w"]["total"])
            return {
                "lanes": lanes,
                "tops_ratio": tops_ratio,
                "tops_per_w_ratio": efficiency_ratio,
                "area_mm2": area_mm2,
                "power_w": power_w,
                "within_limits": bool(
                    power_w <= card.power_limit_w and area_mm2 <= card.area_limit_mm2
                ),
                "search_limit": LANE_SEARCH_LIMIT,
                "model": f"{MODEL_MARK} at the assumed {float(evaluated['baud_ghz']):.0f} GBd",
            }
    return None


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
        derived = reference.tops / reference.power_w if reference.power_w else None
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
            "tops": reference.tops / per_mac,
            "power_w": reference.power_w,
            "tops_per_w_published": published_efficiency,
            "tops_per_w": published_efficiency / per_mac,
            "tops_per_w_derived": stated is None,
            "note": reference.note,
        }
        reference_by_name[reference.name] = entry
        field_block["references"].append(entry)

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
        # The margin is a lead, and the lane count that buys it is the model's to find. Only
        # a target that moves nothing but lanes is searchable: with another lever in the
        # overrides, "the smallest lane count" would not describe the option being set.
        lane_bank = None
        if option.margin is not None:
            if set(option.overrides) == {"N"}:
                lane_bank = _lane_bank_for_margin(cfg, option, required, reference, card)
            else:
                field_problems.append(
                    f"{option.name} states a margin and moves {sorted(option.overrides)}; the "
                    "model can only say which lane count clears that margin when lanes are "
                    "the only thing the option moves"
                )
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
                f"that clears {reference['name']!r} by {option.margin:.0%} is "
                f"{lane_bank['lanes']} lanes ({lane_bank['tops_ratio']:.2f}x throughput, "
                f"{lane_bank['tops_per_w_ratio']:.2f}x efficiency); set N: {lane_bank['lanes']}"
            )
        elif option.margin is not None and set(option.overrides) == {"N"} and lane_bank is None:
            field_problems.append(
                f"{option.name} states a {option.margin:.0%} margin over {reference['name']!r} "
                f"and no lane count up to {LANE_SEARCH_LIMIT} clears it on both figures, so "
                "lanes alone do not buy that lead"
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
                    f", and {target['lane_bank']['lanes']} lanes is the smallest bank the "
                    "model finds at that margin"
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
        lever_check,
        baud_check,
        limit_check,
        best_check,
        mark_check,
        field_check,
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
        "counts": {
            "options": len(rows),
            "levers": len(LEVERS),
            "within_limits": sum(1 for row in rows if row["within_limits"]),
            "above_assumed_baud": sum(1 for row in rows if row["baud_ghz"] > assumed),
        },
        "best": card.best,
        "best_row": best_row,
        "field": field_block,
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
    The layout manifest is read the same way, and it is the manifest `pta em-plan` reads.
    """
    card = load_card(card_path)
    payload = metrics
    if payload is None:
        metrics_file = Path(metrics_path) if metrics_path is not None else cfg.path("metrics")
        payload = _load_json(metrics_file) if metrics_file.is_file() else None
    manifest_file = Path(manifest_path) if manifest_path is not None else cfg.path("layout")
    manifest = _load_json(manifest_file) if manifest_file.is_file() else None
    result = report(card, cfg, payload, manifest)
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
