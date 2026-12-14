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

import yaml

import pytest

from pta import throughput as throughput_module
from pta.config import AcceleratorConfig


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


def _manifest(cfg, lanes=None, lines=None, height_um=None) -> dict:
    """A layout manifest shaped like the build's: bounds from the envelope, ports per block."""
    from pta import layout as layout_module

    envelope = layout_module.die_envelope_um(cfg)
    lanes = cfg.N if lanes is None else lanes
    lines = len(cfg.wavelengths_um) if lines is None else lines
    height = envelope["height_um"] if height_um is None else height_um
    return {
        "bounds_um": {"width": envelope["width_um"], "height": height},
        "blocks": [
            {
                "kind": "freeform_core",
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
