"""The throughput options have to fail on the mistake they name, like the other reports.

Each test takes the shipped card, changes one thing, and holds the report to it: a card
that states a figure of its own, an override it may not move, a baseline that is not the
build, a lever with no option, a rate above the assumed one with nothing named first, a
need on an option that runs at the assumed rate, a best option the model disagrees with,
and a best option over the card's own limit. The finding has to name the option or the
lever, not just raise a count.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import yaml

import pytest

from pta import throughput as throughput_module
from pta.config import AcceleratorConfig, load_config


def _payload() -> dict:
    return yaml.safe_load(throughput_module.CARD_PATH.read_text(encoding="utf-8"))


def _write(tmp_path, payload: dict):
    path = tmp_path / "throughput_options.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _option(payload: dict, name: str) -> dict:
    return next(option for option in payload["options"] if option["name"] == name)


def _failed(payload) -> set[str]:
    return {check["check"] for check in payload["failures"]}


def _detail(payload, name: str) -> str:
    return next(check["detail"] for check in payload["failures"] if check["check"] == name)


def test_the_shipped_card_passes_on_the_build():
    """The build as it stands: eight options over six levers, and the model picks the best."""
    cfg = AcceleratorConfig()
    payload = throughput_module.report(throughput_module.load_card(), cfg)
    assert payload["passes"], payload["failures"]
    assert payload["status"] == "local"
    assert payload["assumed_baud_ghz"] == cfg.baud_ghz
    assert payload["best"] == "lanes_32"
    assert payload["counts"]["options"] == len(throughput_module.load_card().options)
    assert "model output" in throughput_module.summarize(payload)


def test_every_row_marks_its_own_baud_rate():
    """A row at 100 GBd has to say 100 GBd, or the figure reads as the build's 25 GBd."""
    payload = throughput_module.report(throughput_module.load_card(), AcceleratorConfig())
    row = next(option for option in payload["options"] if option["name"] == "baud_100")
    assert row["baud_ghz"] == 100.0
    assert "100 GBd" in row["model"]
    assert "model output" in row["model"]
    assert "model output" in payload["figures"]
    for option in payload["options"]:
        assert f"{option['baud_ghz']:.0f} GBd" in option["model"]


def test_the_card_prose_states_no_figure_the_report_computes():
    """A reason that quotes a gain or a die count drifts when a config field moves.

    The report exists to compute those numbers, so the card argues for an option without
    repeating them: a `why` line that said "about 11x" would be wrong after the next
    change to the laser or the electrode length, and nothing would notice. The units the
    model reports are the tell, and the option's own inputs (a lane count, a rate, a
    length) are what the prose may name, and a word like ENOB with no number beside it
    is a requirement, not a figure.
    """
    computed_units = ("\u00d7", "TOPS", "mm2", "fJ", "dies")
    card = throughput_module.load_card()
    for option in card.options:
        for field in (option.why, option.needs or ""):
            for unit in computed_units:
                assert unit not in field, (
                    f"options.{option.name} states {unit!r} in a reason: {field!r}. The "
                    "report computes that figure; the card must not restate it"
                )


def test_the_card_may_not_state_a_figure_the_model_produces(tmp_path):
    """A hand-written TOPS in the card would print beside computed numbers as if equal."""
    payload = _payload()
    _option(payload, "lanes_8")["tops"] = 25.6
    with pytest.raises(throughput_module.ThroughputError, match="model produces") as caught:
        throughput_module.load_card(_write(tmp_path, payload))
    assert "'tops'" in str(caught.value)


def test_an_override_the_card_may_not_move_is_refused(tmp_path):
    """The card moves design and link fields; a field it does not list could be anything."""
    payload = _payload()
    _option(payload, "lanes_8")["overrides"]["core_loss_db"] = 0.2
    with pytest.raises(throughput_module.ThroughputError, match="may not move") as caught:
        throughput_module.load_card(_write(tmp_path, payload))
    assert "core_loss_db" in str(caught.value)


def test_a_baseline_with_overrides_is_refused(tmp_path):
    """The baseline is the comparison column: it has to be the build, not a variant of it."""
    payload = _payload()
    _option(payload, "baseline")["overrides"] = {"N": 8}
    with pytest.raises(throughput_module.ThroughputError, match="baseline"):
        throughput_module.load_card(_write(tmp_path, payload))


def test_a_lever_with_no_option_fails():
    """Dropping the laser option leaves one lever nobody looked at, and the report says so."""
    card = throughput_module.load_card()
    kept = tuple(option for option in card.options if option.lever != "laser")
    thinner = throughput_module.ThroughputCard(
        name=card.name,
        status=card.status,
        source=card.source,
        power_limit_w=card.power_limit_w,
        area_limit_mm2=card.area_limit_mm2,
        best=card.best,
        options=kept,
    )
    payload = throughput_module.report(thinner, AcceleratorConfig())
    assert "levers" in _failed(payload)
    assert "laser" in _detail(payload, "levers")


def test_a_rate_above_the_assumed_one_with_no_need_fails(tmp_path):
    """40 GBd is four times what the model assumes nothing measured; the option must say so."""
    payload = _payload()
    _option(payload, "lanes_16_baud_40").pop("needs")
    card = throughput_module.load_card(_write(tmp_path, payload))
    report = throughput_module.report(card, AcceleratorConfig())
    assert "baud" in _failed(report)
    assert "lanes_16_baud_40" in _detail(report, "baud")


def test_a_need_on_an_option_at_the_assumed_rate_fails(tmp_path):
    """A 25 GBd option asks for nothing the build has not already assumed."""
    payload = _payload()
    _option(payload, "lanes_8")["needs"] = "a measured modulator bandwidth at 25 GBd"
    card = throughput_module.load_card(_write(tmp_path, payload))
    report = throughput_module.report(card, AcceleratorConfig())
    assert "baud" in _failed(report)
    assert "lanes_8" in _detail(report, "baud")


def test_a_best_option_the_model_disagrees_with_fails():
    """The ranking is the model's: a card that calls a lower TOPS/W option best is stale."""
    card = throughput_module.load_card()
    wrong = throughput_module.ThroughputCard(
        name=card.name,
        status=card.status,
        source=card.source,
        power_limit_w=card.power_limit_w,
        area_limit_mm2=card.area_limit_mm2,
        best="lanes_8",
        options=card.options,
    )
    payload = throughput_module.report(wrong, AcceleratorConfig())
    assert "best" in _failed(payload)
    assert "lanes_32" in _detail(payload, "best")


def test_a_best_option_over_a_limit_fails():
    """The best option has to fit the die the card allows: 505 mm2 against a 400 mm2 limit."""
    card = throughput_module.load_card()
    tight = throughput_module.ThroughputCard(
        name=card.name,
        status=card.status,
        source=card.source,
        power_limit_w=card.power_limit_w,
        area_limit_mm2=400.0,
        best=card.best,
        options=card.options,
    )
    payload = throughput_module.report(tight, AcceleratorConfig())
    assert "limits" in _failed(payload)
    assert "lanes_32" in _detail(payload, "limits")


def test_a_baseline_that_drifts_from_metrics_json_fails():
    """The baseline is held to the artifact: a stale metrics.json makes every gain wrong."""
    payload = throughput_module.report(throughput_module.load_card(), AcceleratorConfig())
    artifact = {
        "tops": payload["baseline"]["tops"] + 1.0,
        "power_w": payload["baseline"]["power_w"],
    }
    drifted = throughput_module.report(
        throughput_module.load_card(), AcceleratorConfig(), artifact
    )
    assert _failed(drifted) == {"baseline"}
    assert "tops" in _detail(drifted, "baseline")


def _manifest(cfg, lanes=None, lines=None, height_um=None, em_solved=True) -> dict:
    """A layout manifest shaped like the build's: bounds from the envelope, ports per block."""
    from pta import layout as layout_module

    lanes = cfg.N if lanes is None else lanes
    lines = len(cfg.wavelengths_um) if lines is None else lines
    scaled = cfg
    if lanes != cfg.N:
        scaled = replace(scaled, N=lanes)
    if lines != len(cfg.wavelengths_um):
        scaled = replace(scaled, wavelengths_um=throughput_module._comb(cfg, lines))
    envelope = layout_module.die_envelope_um(scaled)
    height = envelope["height_um"] if height_um is None else height_um
    return {
        "bounds_um": {"width": envelope["width_um"], "height": height},
        "blocks": [
            {
                "kind": "freeform_core",
                "status": "em_verified" if em_solved else "analytic",
                "ports": {f"IN_{index}": {} for index in range(lanes)}
                | {f"OUT_{index}": {} for index in range(lanes)},
            },
            {
                "kind": "wdm_mux",
                "ports": {f"CH_IN_{index}": {} for index in range(lines)}
                | {"BUS_OUT": {}},
            },
        ],
    }


def _drc_reports(core=True, deck_drc=True, deck_lvs=True) -> dict:
    """The three DRC/LVS reports a drawn bank needs, each passing unless changed."""
    return {
        "core_drc": {"passes": core},
        "deck_drc": {"passes": deck_drc},
        "deck_lvs": {"passes": deck_lvs},
    }


def test_the_baseline_die_is_the_die_the_layout_drew():
    """`configs/em_solve_plan.yaml` is held to the manifest, so this table must be too.

    The plan's port patterns and this report's lane and line counts describe one chip only
    if both read the same manifest. Without this check the area limit could be checked
    against an envelope the drawing never agreed to, and the plan could order solves for a
    core of a different width.
    """
    from pta import layout as layout_module

    cfg = AcceleratorConfig()
    envelope = layout_module.die_envelope_um(cfg)
    payload = throughput_module.report(
        throughput_module.load_card(), cfg, None, _manifest(cfg)
    )
    assert payload["passes"], payload["failures"]
    assert payload["floorplan"]["lanes"] == cfg.N
    assert payload["floorplan"]["lines"] == len(cfg.wavelengths_um)
    assert payload["floorplan"]["area_mm2"] == pytest.approx(
        envelope["width_um"] * envelope["height_um"] / 1e6, rel=1e-9
    )


def test_a_die_the_layout_did_not_draw_fails_floorplan():
    """A taller drawn die moves the area the card's limit is checked against."""
    cfg = AcceleratorConfig()
    payload = throughput_module.report(
        throughput_module.load_card(), cfg, None, _manifest(cfg, height_um=4000.0)
    )
    assert _failed(payload) == {"floorplan"}
    assert "mm2" in _detail(payload, "floorplan")


def test_a_lane_count_the_layout_does_not_draw_fails_floorplan():
    """The plan counts its ports from the manifest; a card with another lane count drifts."""
    cfg = AcceleratorConfig()
    payload = throughput_module.report(
        throughput_module.load_card(), cfg, None, _manifest(cfg, lanes=cfg.N - 1)
    )
    assert _failed(payload) == {"floorplan"}
    assert "lanes" in _detail(payload, "floorplan")


def test_run_holds_the_baseline_to_the_manifest_it_finds(tmp_path):
    """`pta all` has the manifest on disk, so the check reads the drawn die, not nothing."""
    cfg = AcceleratorConfig(artifacts_dir=tmp_path / "artifacts")
    cfg.path("layout").parent.mkdir(parents=True, exist_ok=True)
    cfg.path("layout").write_text(json.dumps(_manifest(cfg)), encoding="utf-8")
    first = throughput_module.run(cfg)
    assert first.report["passes"], first.report["failures"]
    assert first.report["floorplan"]["lanes"] == cfg.N
    # A manifest whose die is not the one the model costs has to fail on its own.
    cfg.path("layout").write_text(
        json.dumps(_manifest(cfg, lanes=2)), encoding="utf-8"
    )
    second = throughput_module.run(cfg)
    assert _failed(second.report) == {"floorplan"}


def test_run_reads_the_three_drc_reports_before_marking_a_bank_drawn(tmp_path):
    """run() loads core DRC, deck DRC and deck LVS; the bank is drawn only if all pass."""
    cfg = AcceleratorConfig(artifacts_dir=tmp_path / "artifacts")
    cfg.path("layout").parent.mkdir(parents=True, exist_ok=True)
    manifest = _manifest(cfg)
    manifest["drc"] = {"passes": True}
    cfg.path("layout").write_text(json.dumps(manifest), encoding="utf-8")
    reports = ("drc_core", "deck_drc", "deck_lvs")
    for artifact in reports:
        cfg.path(artifact).write_text(json.dumps({"passes": True}), encoding="utf-8")

    passed = throughput_module.run(cfg)
    assert passed.report["passes"], passed.report["failures"]
    baseline = next(
        entry for entry in passed.report["build"]["options"] if entry["name"] == "baseline"
    )
    assert baseline["drawn"] is True

    for failing in reports:
        for artifact in reports:
            cfg.path(artifact).write_text(
                json.dumps({"passes": artifact == failing}), encoding="utf-8"
            )
        failed = throughput_module.run(cfg)
        baseline = next(
            entry for entry in failed.report["build"]["options"] if entry["name"] == "baseline"
        )
        assert baseline["drawn"] is False


def test_the_build_check_names_what_an_undrawn_target_bank_needs():
    """A target bank the layout did not draw is arithmetic, and the report says what is missing.

    The lightmatter target's 31 lanes are the model's `die_envelope_um` number: the drawn
    die has four lanes, no core has been solved for thirty-one, and no DRC has run on a
    chip of that width. The check keeps that from reading as a build: the bank is not
    drawn, and the stages that would make it one are the tree's own.
    """
    payload = throughput_module.report(throughput_module.load_card(), AcceleratorConfig())
    check = next(entry for entry in payload["checks"] if entry["check"] == "build")
    assert check["passes"] is True
    assert "lightmatter_target at 31 lanes on 3 lines" in check["detail"]
    assert "`die_envelope_um` arithmetic" in check["detail"]
    for step in (
        "`pta import-em`",
        "`layout.build_chip`",
        "`drc.check_gds`",
        "the electrical deck's DRC and LVS",
        "`layout_manifest.json`",
    ):
        assert step in check["detail"], f"the build check does not name {step}"

    targets = {entry["name"]: entry for entry in payload["build"]["targets"]}
    assert set(targets) == {"compatible", "lightmatter_target", "gpu_league"}
    bank = targets["lightmatter_target"]
    assert (bank["lanes"], bank["lines"]) == (31, 3)
    assert bank["drawn"] is False
    assert bank["steps"] == [
        name for name, _, _ in throughput_module.BUILD_STEPS
    ]
    assert payload["build"]["drawn"]["lanes"] is None  # no manifest was read here


def test_every_build_step_carries_the_line_it_is_accepted_on():
    """A stage with no acceptance is a note: each step in the plan states its own pass.

    The core solve's line is not copied here: it is the freeform core's acceptance in
    `configs/em_solve_plan.yaml`, read when the report is built, so a reworded plan card
    moves the throughput report with it. Each DRC step accepts on a pass with no errors.
    The layout and manifest lines are held to the facts the floorplan and build checks
    decide: the layout line names the bounds and port patterns the floorplan check
    compares, and the manifest line adds the `drc` `passes` flag the build check needs
    before a bank counts as drawn. `decided_by` names the source beside every line.
    """
    from pta import em_plan as em_plan_module

    cfg = AcceleratorConfig()
    payload = throughput_module.report(throughput_module.load_card(), cfg)
    steps = payload["build"]["steps"]
    assert [entry["step"] for entry in steps] == [
        name for name, _, _ in throughput_module.BUILD_STEPS
    ]
    by_name = {entry["step"]: entry for entry in steps}
    plan = em_plan_module.load_card()
    core = next(
        step for step in plan.steps if step.kind == throughput_module.CORE_KIND
    )
    assert by_name["core"]["acceptance"] == core.acceptance
    for name in ("core_drc", "chip_drc"):
        assert "no errors" in by_name[name]["acceptance"], (
            f"the {name} step does not accept on a pass with no errors"
        )
    for entry in steps:
        assert entry["acceptance"].strip(), f"{entry['step']} has no acceptance line"
        assert entry["decided_by"] == throughput_module.BUILD_STEP_SOURCES[entry["step"]]

    # The line is read from the plan card, not restated: a changed card changes the step.
    assert core.acceptance == (
        "Reciprocal to 1e-9, passive (largest singular value below 1.0), the "
        "per-port amplitudes and phases compared with the target kernel at every "
        "comb line, and grid-converged from 20 to 30 px/um: peak strength within "
        "+/-20%, mean lane ratio within +/-15%, and a lane-order change only when "
        "the swapped lane ratio is within 0.05 of the old second lane."
    )
    assert by_name["core"]["needs"] in next(
        check["detail"] for check in payload["checks"] if check["check"] == "build"
    )

    # Layout and manifest lines restate the floorplan and build checks' own facts.
    assert by_name["core"]["decided_by"] == "configs/em_solve_plan.yaml (freeform_core step)"
    assert by_name["layout"]["decided_by"] == "floorplan"
    assert by_name["manifest"]["decided_by"] == "build"
    assert by_name["core_drc"]["decided_by"] == "drc.check_gds"
    assert by_name["chip_drc"]["decided_by"] == "drc.check_gds"

    layout_line = by_name["layout"]["acceptance"]
    for fact in (
        "bounds_um",
        "die_envelope_um",
        throughput_module.CORE_KIND,
        throughput_module.MUX_KIND,
        throughput_module.LANE_PORT_PATTERN,
        throughput_module.CORE_OUT_PORT_PATTERN,
        throughput_module.LINE_PORT_PATTERN,
    ):
        assert fact in layout_line, f"the layout line does not name the fact {fact!r}"
    manifest_line = by_name["manifest"]["acceptance"]
    for fact in (
        throughput_module.CORE_KIND,
        throughput_module.MUX_KIND,
        throughput_module.LANE_PORT_PATTERN,
        throughput_module.CORE_OUT_PORT_PATTERN,
        throughput_module.LINE_PORT_PATTERN,
        "bounds_um",
        "em_verified",
        "`drc`",
        "`passes`",
        "core DRC",
        "electrical deck",
    ):
        assert fact in manifest_line, f"the manifest line does not name the fact {fact!r}"

    # Each fact the lines name is one the floorplan or build check actually decides.
    manifest = _manifest(cfg, lanes=31, lines=3)
    manifest["drc"] = {"passes": True}
    drawn = throughput_module.report(
        throughput_module.load_card(), cfg, None, manifest, **_drc_reports()
    )
    bank = next(
        entry for entry in drawn["build"]["targets"] if entry["name"] == "lightmatter_target"
    )
    assert bank["drawn"] is True, "the build check does not decide the manifest line's facts"

    # A core with one lane port fewer leaves the bank undrawn: the build check decides
    # the bank from the port pattern the manifest line names.
    short = _manifest(cfg, lanes=30, lines=3)
    short["drc"] = {"passes": True}
    undrawn = throughput_module.report(
        throughput_module.load_card(), cfg, None, short, **_drc_reports()
    )
    bank = next(
        entry for entry in undrawn["build"]["targets"] if entry["name"] == "lightmatter_target"
    )
    assert bank["drawn"] is False
    assert "build" not in _failed(undrawn)

    # A failed chip DRC fails the build check, which is the manifest line's `passes` fact.
    manifest["drc"] = {"passes": False}
    failed = throughput_module.report(
        throughput_module.load_card(), cfg, None, manifest, **_drc_reports()
    )
    assert "build" in _failed(failed)

    # The floorplan check decides the layout line's bounds and port counts: a die of
    # another area, or a core with another lane count than the baseline, fails it.
    tall = _manifest(cfg, lanes=cfg.N, lines=cfg.K, height_um=4000.0)
    assert "floorplan" in _failed(
        throughput_module.report(throughput_module.load_card(), cfg, None, tall)
    )
    narrow = _manifest(cfg, lanes=cfg.N - 1, lines=cfg.K)
    assert "floorplan" in _failed(
        throughput_module.report(throughput_module.load_card(), cfg, None, narrow)
    )


def test_the_build_check_says_whether_the_layout_draws_every_option():
    """Every option the card offers, not only the targets, says whether the die is drawn.

    The lane count is the squared lever, so a non-target option like `lanes_32` or
    `comb_16` asks for a bank the layout has not drawn just as a target bank does. The
    build block lists every option with its lanes, lines, drawn verdict and steps; the
    target options keep their own list and agree with it entry for entry.
    """
    cfg = AcceleratorConfig()
    card = throughput_module.load_card()
    manifest = _manifest(cfg)
    manifest["drc"] = {"passes": True}
    payload = throughput_module.report(card, cfg, None, manifest, **_drc_reports())
    build = payload["build"]
    options = build["options"]
    assert [entry["name"] for entry in options] == [option.name for option in card.options]
    by_name = {entry["name"]: entry for entry in options}
    assert by_name["baseline"]["drawn"] is True
    assert by_name["baseline"]["steps"] == []
    check = next(entry for entry in payload["checks"] if entry["check"] == "build")
    step_names = [name for name, _, _ in throughput_module.BUILD_STEPS]
    movers = {
        "lanes_8": 8,
        "lanes_16_baud_40": 16,
        "lanes_32": 32,
        "comb_16": 16,
        "baud_100": 16,
        "laser_40": 16,
        "modulator_10mm": 16,
    }
    for name, lanes in movers.items():
        entry = by_name[name]
        assert entry["lever"] != "target"
        assert entry["lanes"] == lanes
        assert entry["drawn"] is False
        assert entry["steps"] == step_names
        assert f"{name} at {lanes} lanes" in check["detail"], (
            f"the build check detail does not say that {name} is not drawn"
        )
    for target in build["targets"]:
        entry = by_name[target["name"]]
        assert entry["lever"] == "target"
        assert (
            entry["lanes"],
            entry["lines"],
            entry["drawn"],
            entry["steps"],
        ) == (
            target["lanes"],
            target["lines"],
            target["drawn"],
            target["steps"],
        )

    # A manifest that draws an option's bank says so, exactly as for a target bank.
    drawn_manifest = _manifest(cfg, lanes=8, lines=8)
    drawn_manifest["drc"] = {"passes": True}
    drawn = throughput_module.report(card, cfg, None, drawn_manifest, **_drc_reports())
    entry = next(item for item in drawn["build"]["options"] if item["name"] == "lanes_8")
    assert entry["drawn"] is True
    assert entry["steps"] == []
    assert "lanes_8 at 8 lanes" not in next(
        item["detail"] for item in drawn["checks"] if item["check"] == "build"
    )

    # With no manifest, no option is drawn, baseline included.
    bare = throughput_module.report(card, cfg)
    assert all(not item["drawn"] for item in bare["build"]["options"])
    assert "no layout manifest was read" in next(
        item["detail"] for item in bare["checks"] if item["check"] == "build"
    )


def test_a_core_block_with_only_in_ports_does_not_count_as_drawn():
    """Both IN_* and OUT_* core ports are needed before a manifest draws a bank."""
    cfg = AcceleratorConfig()
    manifest = _manifest(cfg, lanes=31, lines=3)
    manifest["drc"] = {"passes": True}
    core_block = next(
        block for block in manifest["blocks"] if block["kind"] == "freeform_core"
    )
    core_block["ports"] = {
        name: value
        for name, value in core_block["ports"].items()
        if not name.startswith("OUT_")
    }

    payload = throughput_module.report(
        throughput_module.load_card(), cfg, None, manifest, **_drc_reports()
    )

    bank = next(
        entry for entry in payload["build"]["targets"] if entry["name"] == "lightmatter_target"
    )
    assert bank["drawn"] is False


def test_a_bank_needs_an_em_solved_core_to_count_as_drawn():
    """A manifest label that is not em_verified leaves the bank undrawn and fails build."""
    cfg = AcceleratorConfig()
    manifest = _manifest(cfg, lanes=31, lines=3, em_solved=False)
    manifest["drc"] = {"passes": True}

    payload = throughput_module.report(
        throughput_module.load_card(), cfg, None, manifest, **_drc_reports()
    )

    bank = next(
        entry for entry in payload["build"]["targets"] if entry["name"] == "lightmatter_target"
    )
    assert bank["drawn"] is False
    assert "build" in _failed(payload)
    assert "not EM-solved" in _detail(payload, "build")


def test_a_bank_needs_bounds_that_match_the_bank_to_count_as_drawn():
    """Ports on a die of the wrong bounds are not the target bank's drawing."""
    cfg = AcceleratorConfig()
    manifest = _manifest(cfg, lanes=31, lines=3, height_um=4000.0)
    manifest["drc"] = {"passes": True}

    payload = throughput_module.report(
        throughput_module.load_card(), cfg, None, manifest, **_drc_reports()
    )

    bank = next(
        entry for entry in payload["build"]["targets"] if entry["name"] == "lightmatter_target"
    )
    assert bank["drawn"] is False
    assert "build" in _failed(payload)
    assert "die envelope" in _detail(payload, "build")


@pytest.mark.parametrize(
    "override, message",
    [
        ({"core": False}, "core DRC did not pass"),
        ({"deck_drc": False}, "electrical deck DRC did not pass"),
        ({"deck_lvs": False}, "electrical deck LVS did not pass"),
    ],
)
def test_a_bank_needs_core_drc_and_the_electrical_deck_to_count_as_drawn(override, message):
    """A failed core DRC, deck DRC or deck LVS leaves the bank undrawn."""
    cfg = AcceleratorConfig()
    manifest = _manifest(cfg, lanes=31, lines=3)
    manifest["drc"] = {"passes": True}

    payload = throughput_module.report(
        throughput_module.load_card(), cfg, None, manifest, **_drc_reports(**override)
    )

    bank = next(
        entry for entry in payload["build"]["targets"] if entry["name"] == "lightmatter_target"
    )
    assert bank["drawn"] is False
    assert "build" in _failed(payload)
    assert message in _detail(payload, "build")


def test_a_target_bank_without_drc_reports_is_not_drawn():
    """A matching manifest cannot count a bank drawn without its DRC reports."""
    cfg = AcceleratorConfig()
    manifest = _manifest(cfg, lanes=31, lines=3)
    manifest["drc"] = {"passes": True}

    payload = throughput_module.report(throughput_module.load_card(), cfg, None, manifest)

    bank = next(
        entry for entry in payload["build"]["targets"] if entry["name"] == "lightmatter_target"
    )
    assert bank["drawn"] is False
    assert "build" in _failed(payload)
    assert "core DRC did not pass" in _detail(payload, "build")


def test_a_target_bank_is_drawn_only_when_the_manifest_carries_it_and_its_drc_passes():
    """The check flips to drawn on a manifest with the bank's ports and a passed chip DRC.

    A bank the layout did draw needs no steps: the report says the die is the drawing's.
    A drawing that carries the ports but whose chip DRC failed is not a build either, and
    the check names that rather than calling the bank drawn.
    """
    cfg = AcceleratorConfig()
    manifest = _manifest(cfg, lanes=31, lines=3)
    manifest["drc"] = {"passes": True}
    payload = throughput_module.report(
        throughput_module.load_card(), cfg, None, manifest, **_drc_reports()
    )
    bank = next(
        entry for entry in payload["build"]["targets"] if entry["name"] == "lightmatter_target"
    )
    assert bank["drawn"] is True
    assert bank["steps"] == []
    assert "build" not in _failed(payload)

    manifest["drc"] = {"passes": False}
    payload = throughput_module.report(
        throughput_module.load_card(), cfg, None, manifest, **_drc_reports()
    )
    assert "build" in _failed(payload)
    assert "chip DRC did not pass" in _detail(payload, "build")


def _section_6() -> str:
    """§6 of the comparison writeup: the table and the prose the field section quotes."""
    text = (throughput_module.REPO_ROOT / "docs" / "gpu-pta-integration.md").read_text(
        encoding="utf-8"
    )
    start = text.index("## 6.")
    return text[start : text.index("## Confirming the speed")]


def _figure(section: str, pattern: str) -> float:
    match = re.search(pattern, section)
    assert match is not None, f"docs/gpu-pta-integration.md no longer states {pattern!r}"
    return float(match.group(1))


def test_the_field_section_quotes_the_documented_figures():
    """The card copies someone else's numbers, so a copy that drifts from §6 has to fail.

    The field check compares the model with these figures; if the card quoted a stale or
    mistyped one, every target would be measured against the wrong part and nothing would
    say so. This reads the table and the prose of §6 itself and holds the card to them.
    """
    section = _section_6()
    card = throughput_module.load_card()
    references = {reference.name: reference for reference in card.references}

    # Each pattern keys off the rival row's own label: the PTA rows name the parts they
    # answer, so a bare `Lightmatter[^|]*` would read the model's row instead of the rival's.
    lightmatter = references["lightmatter"]
    assert lightmatter.tops == _figure(section, r"\| Lightmatter[^|]*\| ([\d.]+) TOPS")
    assert lightmatter.power_w == _figure(section, r"by ([\d.]+) W \(78 W electrical")
    assert lightmatter.tops == _figure(section, r"its ([\d.]+) TOPS")
    assert round(lightmatter.tops / lightmatter.power_w, 2) == _figure(
        section, r"\| Lightmatter[^|]*\| [^|]*\| ([\d.]+) TOPS/W"
    )

    pace = references["pace"]
    assert pace.tops == _figure(section, r"\| Lightelligence PACE[^|]*\| ([\d.]+) TOPS")
    assert pace.tops_per_w == _figure(
        section, r"\| Lightelligence PACE[^|]*\| [^|]*\| ([\d.]+) TOPS/W"
    )
    assert pace.power_w is None  # §6 states no watts for this part, only the ratio

    h100 = references["h100"]
    assert h100.tops == _figure(section, r"H100[^|]*\| ([\d.]+) TFLOPS")
    assert h100.power_w == _figure(section, r"by the ([\d.]+) W TDP")
    assert h100.tops / h100.power_w == pytest.approx(
        _figure(section, r"about ([\d.]+) TFLOPS/W"), abs=0.02
    )


def test_the_targets_are_measured_against_the_published_field():
    """Both sides are counted in MACs, and the report says which basis it used.

    This model's TOPS counts a multiply and an add as two operations, the GPU vendors'
    FLOPS convention; a photonic paper's TOPS counts one operation per MAC. The field check
    halves ours and leaves theirs alone, so the two figures can be compared one-to-one.
    """
    cfg = AcceleratorConfig()
    payload = throughput_module.report(throughput_module.load_card(), cfg)
    targets = {entry["name"]: entry for entry in payload["field"]["targets"]}
    assert set(targets) == {"compatible", "lightmatter_target", "gpu_league"}
    assert "multiply-accumulate" in payload["field"]["basis"]

    compatible = targets["compatible"]
    assert compatible["reference"] == "pace"
    assert compatible["tops_mac"] == pytest.approx(compatible["tops"] / 2.0)
    assert compatible["tops_ratio"] == pytest.approx(compatible["tops_mac"] / 8.19)
    # It answers the part it names on both figures by the margin the card states, or it is
    # not a target for that part: a lead of a few per cent would not survive the next
    # estimate of the laser wall-plug or the trimmer budget.
    assert compatible["margin"] == pytest.approx(0.10)
    assert compatible["required_ratio"] == pytest.approx(1.10)
    assert compatible["beats_tops"] is True
    assert compatible["beats_efficiency"] is True
    assert compatible["clears_margin"] is True
    assert compatible["meets"] is True
    assert compatible["tops_ratio"] >= compatible["required_ratio"]
    assert compatible["tops_per_w_ratio"] >= compatible["required_ratio"]
    assert compatible["dominated"] is False
    assert compatible["within_limits"] is True

    # The faster measured part, on the same lane-only lever: the card's lane count is the
    # bank the sweep found, and both figures clear the card's margin there.
    lightmatter = targets["lightmatter_target"]
    assert lightmatter["reference"] == "lightmatter"
    assert lightmatter["margin"] == pytest.approx(0.10)
    assert lightmatter["clears_margin"] is True
    assert lightmatter["meets"] is True
    assert lightmatter["within_limits"] is True
    assert lightmatter["lane_bank"] is not None
    carried = next(
        option
        for option in throughput_module.load_card().options
        if option.name == "lightmatter_target"
    )
    assert carried.overrides == {"N": lightmatter["lane_bank"]["lanes"]}
    assert lightmatter["lane_bank"]["corner"] == {
        "laser_wpe": min(payload["sweep"]["laser_wpe"]),
        "trim_budget_mw": max(payload["sweep"]["trim_budget_mw"]),
    }
    swept_lm = next(
        entry
        for entry in payload["sweep"]["targets"]
        if entry["name"] == "lightmatter_target"
    )
    assert swept_lm["required_lanes"] == lightmatter["lane_bank"]["lanes"]
    assert swept_lm["covers_every_corner"] is True

    # The GPU figure is a FLOPS count, so it is halved before the ratio: the 1.04x this
    # comparison always had, now stated on one basis.
    league = targets["gpu_league"]
    assert league["reference_tops_published"] == pytest.approx(989.0)
    assert league["reference_tops"] == pytest.approx(989.0 / 2.0)
    assert league["tops_ratio"] == pytest.approx(league["tops_mac"] / (989.0 / 2.0))
    assert league["meets"] is True
    assert league["within_limits"] is False
    assert league["over_area_mm2"] > 0.0
    # A target outside the limits cannot be the card's best, however efficient it is.
    assert payload["best"] == "lanes_32"


def test_the_compatible_target_is_the_lane_bank_the_report_finds():
    """The card's `N` is the bank the report found, and it is the smallest that holds the range.

    The card does not pick a lane count and let a test complain about it later. The report
    searches every corner of the assumed range, states the bank the hardest corner needs, and
    fails the card when its own `N` is not that number, naming the setting to use. This holds
    the two checks together: the field check's bank is the sweep's, one lane fewer misses the
    margin at the hardest corner, and the card carries exactly that number.
    """
    from pta import metrics as metrics_module

    cfg = AcceleratorConfig()
    payload = throughput_module.report(throughput_module.load_card(), cfg)
    assert payload["passes"], payload["failures"]
    target = next(
        entry for entry in payload["field"]["targets"] if entry["name"] == "compatible"
    )
    bank = target["lane_bank"]
    assert bank is not None and "model output" in bank["model"]
    option = next(
        entry
        for entry in throughput_module.load_card().options
        if entry.name == "compatible"
    )
    assert option.overrides == {"N": bank["lanes"]}
    required = 1.0 + option.margin
    assert bank["tops_ratio"] >= required
    assert bank["tops_per_w_ratio"] >= required
    assert option.needs is None  # nothing it claims sits behind an unmeasured gate

    # Both checks read one number: the field check's bank is the bank the sweep found, and it
    # is the hardest corner of the range that sets it.
    swept = next(
        entry for entry in payload["sweep"]["targets"] if entry["name"] == "compatible"
    )
    assert swept["required_lanes"] == bank["lanes"]
    assert swept["hardest"]["lanes"] == bank["lanes"]
    assert swept["covers_every_corner"] is True
    assert swept["covered_corners"] == swept["corner_count"]

    # One lane fewer has to miss the margin where it is hardest, or the number is not the
    # smallest bank that holds the whole stated range.
    pace = next(
        reference
        for reference in throughput_module.load_card().references
        if reference.name == "pace"
    )
    per_mac = throughput_module.OPS_PER_MAC[pace.counts]
    required_tops = required * pace.tops / per_mac
    required_efficiency = required * (pace.tops_per_w or 0.0) / per_mac
    corner = bank["corner"]
    smaller = metrics_module.evaluate(
        AcceleratorConfig(
            **{
                **cfg.to_dict(),
                "N": bank["lanes"] - 1,
                "laser_wpe": corner["laser_wpe"],
                "trim_budget_mw": corner["trim_budget_mw"],
            }
        ),
        variation=False,
    )
    smaller_macs = smaller["macs_per_symbol"] * cfg.baud_ghz * 1e9 / 1e12
    assert smaller_macs >= required_tops  # throughput is clear either way
    assert smaller_macs / smaller["power_w"]["total"] < required_efficiency


def test_a_stale_lane_count_names_the_setting_it_should_be(tmp_path):
    """A card change moves the lane count a margin needs; the report should say which one.

    The number is the model's to find, so a card that carries an older one is not a mystery
    for whoever reads the failed build: the finding states the bank that clears the margin
    and the override to write, and the same number appears in the passing line.
    """
    cfg = AcceleratorConfig()
    found = next(
        entry["lane_bank"]["lanes"]
        for entry in throughput_module.report(throughput_module.load_card(), cfg)["field"][
            "targets"
        ]
        if entry["name"] == "compatible"
    )
    payload = _payload()
    stale = found - 4
    _option(payload, "compatible")["overrides"]["N"] = stale
    report = throughput_module.report(
        throughput_module.load_card(_write(tmp_path, payload)), cfg
    )
    # Both checks name the same setting: the stale card fails the field check and the sweep.
    assert _failed(report) == {"field", "sweep"}
    assert f"set N: {found}" in _detail(report, "field")
    assert f"set N: {found}" in _detail(report, "sweep")
    assert f"N: {stale}" in _detail(report, "field")


def test_a_margin_on_an_option_that_moves_more_than_lanes_fails_field(tmp_path):
    """A margin is a lead lanes can be searched for; another lever makes that question unclear."""
    payload = _payload()
    _option(payload, "compatible")["overrides"]["K"] = 8
    card = throughput_module.load_card(_write(tmp_path, payload))
    report = throughput_module.report(card, AcceleratorConfig())
    assert _failed(report) == {"field"}
    assert "K" in _detail(report, "field")


def test_the_sweep_reports_the_lane_count_every_corner_needs():
    """The margin rests on two assumptions, so the report says what each guess of them costs.

    The card states a range for the laser wall-plug and the trimmer budget. This holds the
    report to covering every corner of it and to stating the smallest bank each corner needs,
    so a card whose margin only survives the nominal guess is a line in the report: the lane
    count it carries covers some corners and not others, and the check says how many.
    """
    cfg = AcceleratorConfig()
    payload = throughput_module.report(throughput_module.load_card(), cfg)
    range_ = throughput_module.load_card().assumptions
    assert range_ is not None
    # The range has to bracket the model's own values, or the sweep avoids the guess it is
    # meant to test.
    assert min(range_.laser_wpe) < cfg.laser_wpe < max(range_.laser_wpe)
    assert min(range_.trim_budget_mw) < cfg.trim_budget_mw < max(range_.trim_budget_mw)

    sweep = payload["sweep"]
    assert sweep["laser_wpe"] == list(range_.laser_wpe)
    target = next(entry for entry in sweep["targets"] if entry["name"] == "compatible")
    assert target["corner_count"] == len(range_.laser_wpe) * len(range_.trim_budget_mw)
    assert len(target["corners"]) == target["corner_count"]
    # Every corner needs a lane count, and the count moves with the assumptions.
    assert all(isinstance(corner["lanes"], int) for corner in target["corners"])
    assert target["lanes_min"] < target["lanes_max"]
    assert target["card_lanes"] == next(
        option.overrides["N"]
        for option in throughput_module.load_card().options
        if option.name == "compatible"
    )
    # The card's own lane count covers the whole range, and that is what the sweep demands.
    assert target["required_lanes"] == target["card_lanes"]
    assert target["covered_corners"] == target["corner_count"]
    assert "corners" in next(
        check["detail"] for check in payload["checks"] if check["check"] == "sweep"
    )


def test_the_bisection_finds_the_same_bank_as_a_scan():
    """The lane count is bisected now, so a test holds it to the scan it replaced.

    Lanes are the one lever that buys throughput and efficiency together, so once a bank
    clears the margin every wider bank clears it too, and the first count that clears can be
    bisected instead of walked. That argument is the only thing standing between the report
    and a wrong lane count: this walks every corner and holds the bisection to the walk.
    """
    from pta import metrics as metrics_module

    cfg = AcceleratorConfig()
    card = throughput_module.load_card()
    option = next(entry for entry in card.options if entry.name == "compatible")
    reference = next(entry for entry in card.references if entry.name == "pace")
    per_mac = throughput_module.OPS_PER_MAC[reference.counts]
    required_tops = (1.0 + option.margin) * reference.tops / per_mac
    required_efficiency = (1.0 + option.margin) * (reference.tops_per_w or 0.0) / per_mac
    swept = next(
        entry
        for entry in throughput_module.report(card, cfg)["sweep"]["targets"]
        if entry["name"] == "compatible"
    )
    walked = []
    for corner in swept["corners"]:
        for lanes in range(1, throughput_module.LANE_SEARCH_LIMIT + 1):
            evaluated = metrics_module.evaluate(
                AcceleratorConfig(
                    **{
                        **cfg.to_dict(),
                        "N": lanes,
                        "laser_wpe": corner["laser_wpe"],
                        "trim_budget_mw": corner["trim_budget_mw"],
                    }
                ),
                variation=False,
            )
            macs = evaluated["macs_per_symbol"] * cfg.baud_ghz * 1e9 / 1e12
            if (
                macs >= required_tops
                and macs / evaluated["power_w"]["total"] >= required_efficiency
            ):
                walked.append(lanes)
                break
    assert walked == [corner["lanes"] for corner in swept["corners"]]
    assert swept["required_lanes"] == max(walked)


def test_a_margin_with_no_stated_range_fails_the_sweep(tmp_path):
    """A margin over assumptions with no range is the card's guess presented as the answer."""
    payload = _payload()
    payload.pop("assumptions")
    card = throughput_module.load_card(_write(tmp_path, payload))
    report = throughput_module.report(card, AcceleratorConfig())
    assert _failed(report) == {"sweep"}
    assert "compatible" in _detail(report, "sweep")


def test_a_corner_the_margin_cannot_reach_fails_the_sweep(tmp_path):
    """A guess of the assumptions no lane count answers is a margin that does not hold there."""
    payload = _payload()
    payload["assumptions"]["laser_wpe"] = [0.01, 0.20]
    card = throughput_module.load_card(_write(tmp_path, payload))
    report = throughput_module.report(card, AcceleratorConfig())
    assert "sweep" in _failed(report)
    assert "field" in _failed(report)  # no bank holds the margin there either
    detail = _detail(report, "sweep")
    assert "1%" in detail
    assert "no lane count" in detail


def test_a_range_with_one_value_is_refused(tmp_path):
    """One value is the card's guess: a sweep of one corner tests nothing."""
    payload = _payload()
    payload["assumptions"]["trim_budget_mw"] = [2.5]
    with pytest.raises(throughput_module.ThroughputError, match="at least two values"):
        throughput_module.load_card(_write(tmp_path, payload))


def test_a_target_short_of_its_stated_margin_fails_field(tmp_path):
    """A margin the option does not hold on both figures is the card claiming a lead it lacks."""
    payload = _payload()
    _option(payload, "compatible")["margin"] = 0.50
    card = throughput_module.load_card(_write(tmp_path, payload))
    report = throughput_module.report(card, AcceleratorConfig())
    assert "field" in _failed(report)
    detail = _detail(report, "field")
    assert "compatible" in detail
    assert "50%" in detail


def test_a_margin_on_a_non_target_option_is_refused(tmp_path):
    """A lever option is not held to a published part, so it has no lead to claim."""
    payload = _payload()
    _option(payload, "lanes_8")["margin"] = 0.10
    with pytest.raises(throughput_module.ThroughputError, match="only a target"):
        throughput_module.load_card(_write(tmp_path, payload))


def test_a_card_with_no_target_fails_the_field_check_only():
    """One owner per requirement: no target is the field check's finding, not the levers'."""
    card = throughput_module.load_card()
    kept = tuple(
        option for option in card.options if option.lever != throughput_module.TARGET_LEVER
    )
    thinner = throughput_module.ThroughputCard(
        name=card.name,
        status=card.status,
        source=card.source,
        power_limit_w=card.power_limit_w,
        area_limit_mm2=card.area_limit_mm2,
        best=card.best,
        options=kept,
        references=card.references,
        field_source=card.field_source,
    )
    payload = throughput_module.report(thinner, AcceleratorConfig())
    assert _failed(payload) == {"field"}
    assert "target" in _detail(payload, "field")


def test_a_target_behind_a_part_on_both_counts_fails_field(tmp_path):
    """A target that is slower and less efficient than its part answers nothing."""
    payload = _payload()
    payload["field"]["references"].append(
        {"name": "unattainable", "counts": "mac", "tops": 300000.0, "tops_per_w": 4000.0}
    )
    # No margin, so the rule under test is the one for a target that claims no lead.
    _option(payload, "compatible").pop("margin")
    _option(payload, "compatible")["reference"] = "unattainable"
    card = throughput_module.load_card(_write(tmp_path, payload))
    report = throughput_module.report(card, AcceleratorConfig())
    assert "field" in _failed(report)
    detail = _detail(report, "field")
    assert "compatible" in detail
    assert "unattainable" in detail
    assert "both counts" in detail


def test_a_reference_ratio_that_disagrees_with_its_watts_fails_field(tmp_path):
    """A quoted ratio sits beside its own watts in the card, so the division is checked."""
    payload = _payload()
    reference = next(
        entry for entry in payload["field"]["references"] if entry["name"] == "h100"
    )
    reference["tops_per_w"] = 2.0
    card = throughput_module.load_card(_write(tmp_path, payload))
    report = throughput_module.report(card, AcceleratorConfig())
    assert "field" in _failed(report)
    assert "h100" in _detail(report, "field")


def test_a_target_with_no_reference_is_refused(tmp_path):
    """A target with nothing to be measured against is a goal without a number."""
    payload = _payload()
    _option(payload, "gpu_league").pop("reference")
    with pytest.raises(throughput_module.ThroughputError, match="names no reference"):
        throughput_module.load_card(_write(tmp_path, payload))


def test_only_a_target_may_name_a_published_part(tmp_path):
    """The other options move a lever; a reference on one of them would mean nothing."""
    payload = _payload()
    _option(payload, "lanes_8")["reference"] = "lightmatter"
    with pytest.raises(throughput_module.ThroughputError, match="only a target"):
        throughput_module.load_card(_write(tmp_path, payload))


def test_a_best_name_that_is_not_an_option_is_refused(tmp_path):
    """`best` points at an option; a name that is not one leaves the report with no best."""
    payload = _payload()
    payload["best"] = "lanes_64"
    with pytest.raises(throughput_module.ThroughputError, match="lanes_64"):
        throughput_module.load_card(_write(tmp_path, payload))


def test_run_writes_the_report_and_holds_it_to_the_artifact(tmp_path):
    """`pta all` writes the file the bundle packs, and the heavy read is the artifact's."""
    cfg = AcceleratorConfig(artifacts_dir=tmp_path / "artifacts")
    cfg.path("metrics").parent.mkdir(parents=True, exist_ok=True)
    first = throughput_module.run(cfg)
    assert first.report["passes"], first.report["failures"]
    assert cfg.path("scaling").is_file()
    # The pipeline has just computed metrics; this is the same payload as a file.
    cfg.path("metrics").write_text(json.dumps(first.report["baseline"]), encoding="utf-8")
    second = throughput_module.run(cfg)
    assert second.report["passes"], second.report["failures"]
def test_the_ports_check_names_the_region_a_target_bank_would_need():
    """Lanes sit at `port_pitch`, and outer ports need `port_edge_margin_um` clear.

    The golden build's 20 um `design_ly` holds its four lanes. The lightmatter target's
    31 lanes span 120 um at the 4 um port pitch and need 2 um clear at each edge, 124 um;
    the compatible and gpu_league targets span 136 and 156 um and need 140 and 160 um, so
    the golden region would have to grow before it draws them. `configs/pta_31lane.yaml`
    grows it to 124 um for the 31-lane bank. The check states that requirement for every
    target bank and fails a drawing whose own port row cannot fit with the margin.
    """
    payload = throughput_module.report(throughput_module.load_card(), AcceleratorConfig())
    check = next(entry for entry in payload["checks"] if entry["check"] == "ports")
    assert check["passes"] is True
    assert "lightmatter_target's 31 lanes span 120 um and need 124 um" in check["detail"]
    assert "compatible's 35 lanes span 136 um" in check["detail"]
    assert "gpu_league's 40 lanes span 156 um" in check["detail"]
    assert "140 um" in check["detail"]
    assert "160 um" in check["detail"]
    assert "would have to grow" in check["detail"]
    assert payload["ports"]["edge_margin_um"] == pytest.approx(2.0)
    assert payload["ports"]["design_ly_um"] == pytest.approx(20.0)

    targets = {entry["name"]: entry for entry in payload["ports"]["targets"]}
    target = targets["lightmatter_target"]
    assert target["span_um"] == pytest.approx(120.0)
    assert target["edge_margin_um"] == pytest.approx(2.0)
    assert target["required_um"] == pytest.approx(124.0)
    assert target["design_ly_um"] == pytest.approx(20.0)
    assert target["fits"] is False
    assert targets["compatible"]["required_um"] == pytest.approx(140.0)
    assert targets["gpu_league"]["required_um"] == pytest.approx(160.0)
    assert all(entry["fits"] is False for entry in targets.values())

    # The 31-lane config grows the region to 124 um, where the Lightmatter row fits.
    cfg31 = load_config(Path(__file__).resolve().parents[1] / "configs" / "pta_31lane.yaml")
    payload31 = throughput_module.report(throughput_module.load_card(), cfg31)
    lightmatter31 = next(
        entry
        for entry in payload31["ports"]["targets"]
        if entry["name"] == "lightmatter_target"
    )
    assert lightmatter31["design_ly_um"] == pytest.approx(124.0)
    assert lightmatter31["fits"] is True
    assert next(
        entry for entry in payload31["checks"] if entry["check"] == "ports"
    )["passes"] is True

    # A manifest that claims a 35-lane bank cannot hold its port row in the golden region.
    cfg = AcceleratorConfig()
    manifest = _manifest(cfg, lanes=35, lines=3)
    manifest["drc"] = {"passes": True}
    payload = throughput_module.report(
        throughput_module.load_card(), cfg, None, manifest, **_drc_reports()
    )
    assert "ports" in _failed(payload)
    assert "cannot hold the row it claims" in _detail(payload, "ports")


def test_the_ports_check_requires_edge_margin_beyond_the_port_span():
    """A region exactly as tall as the 31-lane port row still fails the ports check.

    The span alone is 120 um; the check adds 2 um of edge margin at each end, so a region
    at 120 um leaves the outer port rows on the boundary and refuses the drawing.
    """
    cfg = AcceleratorConfig(design_ly=120.0)
    manifest = _manifest(cfg, lanes=31, lines=3)
    manifest["drc"] = {"passes": True}
    payload = throughput_module.report(
        throughput_module.load_card(), cfg, None, manifest, **_drc_reports()
    )
    assert "ports" in _failed(payload)
    assert "edge" in _detail(payload, "ports")
    target = next(
        entry for entry in payload["ports"]["targets"] if entry["name"] == "lightmatter_target"
    )
    assert target["span_um"] == pytest.approx(120.0)
    assert target["edge_margin_um"] == pytest.approx(2.0)
    assert target["required_um"] == pytest.approx(124.0)
    assert target["fits"] is False


def test_the_lightmatter_bank_outer_stubs_land_in_the_surrogate():
    """The grown design_ly puts every 31-lane port in front of surrogate material.

    The surrogate forces a boundary block only in rows that touch a port's width band.
    At the 31-lane config's 124 um design_ly the outer IN_0/OUT_0 and IN_30/OUT_30 rows
    touch lattice blocks, so every access stub lands within `stub_landing_max_um`.
    """
    import gdstk

    from pta import blocks, core, polygons

    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "pta_31lane.yaml")
    density = core.surrogate_density(cfg)
    boundaries = polygons.density_to_polygons(density, cfg)
    islands = [gdstk.Polygon(points) for points in boundaries]
    for index in range(cfg.N):
        y = cfg.port_y(index)
        for side, port_name in ((-1.0, f"IN_{index}"), (1.0, f"OUT_{index}")):
            assert blocks.port_joins(
                cfg, islands, y, side, port_name, cfg.stub_landing_max_um
            ), f"{port_name} at y={y:g} finds no surrogate island"
