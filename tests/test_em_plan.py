"""The solve plan has to fail on the mistake it names, like the reports it orders.

Each test builds the same small manifest and evidence report — the four kinds the build
places, all still models — and then hands the plan one thing changed: a kind it does not
plan, a rank gap, a coverage list that disagrees with the block labels, a port pattern that
names nothing, a solver the evidence card would not accept, a step with no acceptance line,
or a top-ranked step the evidence already calls solved. The finding has to name the kind or
the number, not just raise a count.
"""

from __future__ import annotations

import yaml

import pytest

from pta import cells as cells_module
from pta import em_plan as em_plan_module


def _block(name: str, kind: str, ports: list[str]) -> dict:
    return {
        "name": name,
        "kind": kind,
        "status": "analytic",
        "ports": {port: {"center": [0.0, 0.0], "direction": 0.0} for port in ports},
    }


def _manifest(extra: list[dict] | None = None) -> dict:
    """One block of each kind the build places, as the layout manifest describes them."""
    blocks = [
        _block("FREEFORM_CORE", "freeform_core", [f"IN_{i}" for i in range(4)] + [f"OUT_{i}" for i in range(4)]),
        _block("WDM_MUX_L0", "wdm_mux", ["CH_IN_0", "CH_IN_1", "CH_IN_2", "BUS_OUT"]),
        _block("HOMODYNE_HYBRID_L0", "homodyne_hybrid", ["SIG_IN", "LO_IN", "PD_POS", "PD_NEG"]),
        _block("MZM_L0_C0", "tfln_mzm", ["OPT_IN", "OPT_OUT"]),
    ]
    blocks.extend(extra or [])
    return {"blocks": blocks}


def _evidence(solved: list[str] | None = None, labels: dict[str, str] | None = None) -> dict:
    """The evidence report, with each block's label as the pipeline would write it."""
    solved = list(solved or [])
    labels = labels or {}
    rows = []
    for block in _manifest()["blocks"]:
        kind = block["kind"]
        status = labels.get(kind, "em_verified" if kind in solved else "analytic")
        rows.append({"name": block["name"], "kind": kind, "status": status, "evidence": None})
    return {
        "passes": True,
        "coverage": {"solved_kinds": solved, "gaps": []},
        "blocks": rows,
    }


def _card(tmp_path, **changes):
    """The shipped card with some entries changed, written beside the test's files."""
    payload = yaml.safe_load(em_plan_module.CARD_PATH.read_text(encoding="utf-8"))
    for key, value in changes.items():
        payload[key] = value
    path = tmp_path / "em_solve_plan.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _failed(payload) -> set[str]:
    return {check["check"] for check in payload["failures"]}


def test_the_shipped_plan_passes_on_the_four_kinds():
    """The build as it stands: four kinds, none solved, so the plan is a total order."""
    payload = em_plan_module.report(
        em_plan_module.load_card(), _manifest(), _evidence()
    )
    assert payload["passes"], payload["failures"]
    assert payload["status"] == "local"
    assert payload["order"] == ["wdm_mux", "homodyne_hybrid", "tfln_mzm", "freeform_core"]
    assert payload["counts"] == {"kinds": 4, "steps": 4, "open": 4, "solved": 0}
    assert "wdm_mux" in em_plan_module.summarize(payload)


def test_a_kind_the_plan_does_not_name_fails():
    """A block the plan has no step for is work with no order and no acceptance line."""
    extra = [_block("LO_SPLITTER", "lo_splitter", ["IN", "OUT_0"])]
    payload = em_plan_module.report(
        em_plan_module.load_card(), _manifest(extra), _evidence()
    )
    assert "kinds" in _failed(payload)
    assert "lo_splitter" in next(
        check["detail"] for check in payload["failures"] if check["check"] == "kinds"
    )


def test_a_rank_gap_is_refused_by_the_card(tmp_path):
    """1, 2, 4, 5 is not an order: the third step would have no rank a reader can follow."""
    payload = yaml.safe_load(em_plan_module.CARD_PATH.read_text(encoding="utf-8"))
    for step, rank in zip(payload["steps"], (1, 2, 4, 5)):
        step["rank"] = rank
    path = tmp_path / "em_solve_plan.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(em_plan_module.SolvePlanError, match="ranks its steps"):
        em_plan_module.load_card(path)


def test_a_coverage_list_that_disagrees_with_the_labels_fails():
    """The plan reads the coverage list, so the list has to be the block labels' summary."""
    evidence = _evidence(solved=[], labels={"wdm_mux": "analytic"})
    evidence["coverage"]["solved_kinds"] = ["wdm_mux"]
    payload = em_plan_module.report(em_plan_module.load_card(), _manifest(), evidence)
    assert "evidence" in _failed(payload)
    assert "wdm_mux" in next(
        check["detail"] for check in payload["failures"] if check["check"] == "evidence"
    )


def test_a_port_pattern_that_names_nothing_fails(tmp_path):
    """A monitor the plan asks for has to be a port of the block it is planned on."""
    payload = yaml.safe_load(em_plan_module.CARD_PATH.read_text(encoding="utf-8"))
    mux = next(step for step in payload["steps"] if step["kind"] == "wdm_mux")
    mux["ports"] = ["CH_IN_*", "DROP"]
    path = tmp_path / "em_solve_plan.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    report = em_plan_module.report(em_plan_module.load_card(path), _manifest(), _evidence())
    assert "ports" in _failed(report)
    detail = next(check["detail"] for check in report["failures"] if check["check"] == "ports")
    assert "'DROP'" in detail or "BUS_OUT" in detail


def test_a_solver_the_evidence_card_refuses_is_refused_here(tmp_path):
    """A plan on a solver `pta em-blocks` would never accept plans work that cannot count."""
    payload = yaml.safe_load(em_plan_module.CARD_PATH.read_text(encoding="utf-8"))
    payload["steps"][0]["solver"] = "lumerical"
    path = tmp_path / "em_solve_plan.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(em_plan_module.SolvePlanError, match="evidence card") as caught:
        em_plan_module.load_card(path)
    assert "configs/em_blocks.yaml" in str(caught.value)


def test_the_accepted_solvers_are_read_from_the_evidence_card(tmp_path):
    """One list for both reports: a narrower evidence card narrows what the plan accepts.

    The plan names no solver list of its own, so a change to
    `configs/em_blocks.yaml` reaches it. Here the evidence card accepts only `meep`, and
    the shipped plan's `tidy3d` steps no longer pass: a second, hard-coded list would keep
    accepting them and the two reports would disagree.
    """
    evidence = yaml.safe_load(
        em_plan_module.em_blocks_module.CARD_PATH.read_text(encoding="utf-8")
    )
    evidence["solver_backends"] = ["meep"]
    evidence_path = tmp_path / "em_blocks.yaml"
    evidence_path.write_text(yaml.safe_dump(evidence, sort_keys=False), encoding="utf-8")

    with pytest.raises(em_plan_module.SolvePlanError, match="meep") as caught:
        em_plan_module.load_card(evidence_card_path=evidence_path)
    assert "'tidy3d'" in str(caught.value)


def test_a_step_with_no_acceptance_line_is_refused(tmp_path):
    """A step that does not say what its solve has to show is a note, not a plan."""
    payload = yaml.safe_load(em_plan_module.CARD_PATH.read_text(encoding="utf-8"))
    payload["steps"][1]["acceptance"] = "  "
    path = tmp_path / "em_solve_plan.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(em_plan_module.SolvePlanError, match="acceptance"):
        em_plan_module.load_card(path)


def test_a_top_step_the_evidence_calls_solved_fails():
    """A plan whose first item is finished is stale, and must be reordered, not read as work."""
    payload = em_plan_module.report(
        em_plan_module.load_card(), _manifest(), _evidence(solved=["wdm_mux"])
    )
    assert _failed(payload) == {"first"}
    assert "wdm_mux" in payload["failures"][0]["detail"]
    assert payload["order"] == ["homodyne_hybrid", "tfln_mzm", "freeform_core"]


def test_the_plan_names_every_kind_the_cell_library_places():
    """One build, two cards: a cell kind with no step could never be solved first."""
    library = cells_module.load_card()
    plan = em_plan_module.load_card()
    kinds = {cell.kind for cell in library.cells}
    assert kinds == {step.kind for step in plan.steps}, (
        f"the cell library places {sorted(kinds)}; the plan names "
        f"{sorted(step.kind for step in plan.steps)}"
    )
