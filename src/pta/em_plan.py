"""The order an EM solve should replace the analytic block models in, and what each needs.

``em_block_report.json`` says which block kinds are still models. It does not say what to
do first, why, or what a solve has to show before the label may move. Without that, a
"0 of 4 kinds solve-backed" line is a number with no plan behind it.

``pta em-plan`` reads ``configs/em_solve_plan.yaml``, the layout manifest and that evidence
report, and checks the plan against them:

* **kinds** — every kind the build places has a step, and every step is a kind the build
  places, so the plan covers the drawing and nothing else.
* **ranks** — the ranks are 1..n with no gap or repeat, so "first" means one thing.
* **evidence** — the evidence report's solved-kinds list is the labels on its own blocks,
  so a stale or hand-edited coverage list cannot make the plan rank finished work.
* **ports** — the port patterns of each step name ports of every block of that kind, and
  together cover them, so the plan's monitors are the block's own ports.
* **needs** — each step names a solver the evidence card accepts, a reason and an
  acceptance line: a step with no acceptance is a note, not a plan.
* **first** — the top-ranked step is open. A plan whose first item is already solved is
  stale and has to be reordered, which is reported rather than read as progress.

The solvers a step may name are the ones ``configs/em_blocks.yaml`` accepts, read through that
card's loader rather than listed here: a plan written for a backend the evidence report would
refuse would order work that can never count, and two copies of the list could drift apart.

``status: local`` travels with the report: the order, the reasons and the acceptance
lines are ours. A foundry's solve plan replaces the card.
"""

from __future__ import annotations

import fnmatch
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from . import em_blocks as em_blocks_module
from .config import AcceleratorConfig

#: The shipped card. Resolved against the repository, not the working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
CARD_PATH = REPO_ROOT / "configs" / "em_solve_plan.yaml"


class SolvePlanError(ValueError):
    """The card, the manifest or the evidence report cannot be read as this module needs."""


@dataclass(frozen=True)
class SolveStep:
    """One kind to solve: where it ranks, why, on what ports and to what acceptance."""

    rank: int
    kind: str
    reason: str
    solver: str
    ports: tuple[str, ...]
    acceptance: str


@dataclass(frozen=True)
class SolvePlanCard:
    """The parsed card: the order a foundry's own plan would replace."""

    name: str
    status: str
    source: str
    solvers: tuple[str, ...]
    steps: tuple[SolveStep, ...]


def _text(entry: dict[str, Any], key: str, where: str) -> str:
    """A non-empty string from the card, or a failure that names the entry."""
    value = entry.get(key)
    if not isinstance(value, str) or not value.strip():
        raise SolvePlanError(f"{where}.{key} must be a non-empty string, got {value!r}")
    return value.strip()


def load_card(
    path: str | Path | None = None,
    evidence_card_path: str | Path | None = None,
) -> SolvePlanCard:
    """Read and check the card.

    A step that names no reason, no solver or no acceptance line is refused here: the
    report's whole purpose is that each step can be argued with, and a blank field is the
    one thing it cannot report on.

    The accepted solvers come from the evidence card (``configs/em_blocks.yaml``), so the
    plan and ``pta em-blocks`` answer to one list. ``evidence_card_path`` points that read
    at another card, which is how the tests move the vocabulary.
    """
    try:
        solvers = em_blocks_module.load_card(evidence_card_path).solver_backends
    except em_blocks_module.EmBlockError as exc:
        raise SolvePlanError(f"evidence card unreadable: {exc}") from exc
    card_path = CARD_PATH if path is None else Path(path)
    if not card_path.is_file():
        raise SolvePlanError(f"EM solve plan card not found: {card_path}")
    try:
        payload = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise SolvePlanError(f"card {card_path} is not valid YAML: {exc}") from exc
    if not isinstance(payload, dict):
        raise SolvePlanError(f"card {card_path} is not a mapping")

    try:
        entries = payload["steps"]
        if not isinstance(entries, list) or not entries:
            raise SolvePlanError("steps must be a non-empty list")
        steps = []
        for entry in entries:
            if not isinstance(entry, dict):
                raise SolvePlanError("every step must be a mapping")
            kind = _text(entry, "kind", "step")
            where = f"steps.{kind}"
            rank = entry["rank"]
            if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
                raise SolvePlanError(f"{where}.rank must be a positive whole number, got {rank!r}")
            patterns = entry["ports"]
            if not isinstance(patterns, list) or not patterns:
                raise SolvePlanError(f"{where}.ports must be a non-empty list of patterns")
            steps.append(
                SolveStep(
                    rank=rank,
                    kind=kind,
                    reason=_text(entry, "reason", where),
                    solver=_text(entry, "solver", where),
                    ports=tuple(str(pattern) for pattern in patterns),
                    acceptance=_text(entry, "acceptance", where),
                )
            )
        parsed = SolvePlanCard(
            name=str(payload["name"]),
            status=str(payload["status"]),
            source=str(payload.get("source", "")),
            solvers=solvers,
            steps=tuple(steps),
        )
    except KeyError as exc:
        raise SolvePlanError(f"card {card_path} has no {exc.args[0]!r} entry") from exc

    kinds = [step.kind for step in parsed.steps]
    if len(set(kinds)) != len(kinds):
        raise SolvePlanError(f"card {card_path} plans one kind twice: {sorted(kinds)}")
    ranks = [step.rank for step in parsed.steps]
    if sorted(ranks) != list(range(1, len(ranks) + 1)):
        raise SolvePlanError(
            f"card {card_path} ranks its steps {sorted(ranks)}; 1..{len(ranks)} with no gap "
            "or repeat is what makes the order readable"
        )
    for step in parsed.steps:
        if step.solver not in parsed.solvers:
            raise SolvePlanError(
                f"steps.{step.kind}.solver is {step.solver!r}; the evidence card "
                f"(configs/em_blocks.yaml) accepts {list(parsed.solvers)}"
            )
    return parsed


def _load_json(path: str | Path) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SolvePlanError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise SolvePlanError(f"{path} is not a JSON object")
    return payload


def _check(name: str, passes: bool, detail: str) -> dict[str, Any]:
    return {"check": name, "passes": bool(passes), "detail": detail}


def _matches(pattern: str, ports: list[str]) -> list[str]:
    return [name for name in ports if fnmatch.fnmatchcase(name, pattern)]


def report(
    card: SolvePlanCard,
    manifest: dict[str, Any],
    evidence: dict[str, Any],
) -> dict[str, Any]:
    """The plan against the build and the evidence: kinds, ranks, status, ports, needs, first."""
    blocks = [block for block in (manifest.get("blocks") or []) if isinstance(block, dict)]
    ports_by_kind: dict[str, list[str]] = {}
    blocks_by_kind: dict[str, int] = {}
    for block in blocks:
        kind = str(block.get("kind", ""))
        blocks_by_kind[kind] = blocks_by_kind.get(kind, 0) + 1
        ports_by_kind.setdefault(kind, sorted((block.get("ports") or {}).keys()))
    coverage = evidence.get("coverage") or {}
    solved = sorted(str(kind) for kind in (coverage.get("solved_kinds") or []))

    rows = []
    for step in sorted(card.steps, key=lambda item: item.rank):
        rows.append(
            {
                "rank": step.rank,
                "kind": step.kind,
                "status": "done" if step.kind in solved else "open",
                "blocks": blocks_by_kind.get(step.kind, 0),
                "solver": step.solver,
                "ports": list(step.ports),
                "reason": step.reason,
                "acceptance": step.acceptance,
            }
        )

    # -- kinds: every kind the build places has a step, and every step is one ----------
    placed = set(blocks_by_kind)
    planned = {step.kind for step in card.steps}
    missing = sorted(placed - planned)
    stale = sorted(planned - placed)
    kind_problems = [
        f"the build places {kind} and the plan has no step for it" for kind in missing
    ] + [f"the plan has a step for {kind}, which the build does not place" for kind in stale]
    kind_check = _check(
        "kinds",
        not kind_problems,
        "; ".join(kind_problems[:3])
        if kind_problems
        else f"{len(planned)} kind(s) placed and planned: " + ", ".join(sorted(planned)),
    )

    # -- ranks: 1..n, so "first" has one meaning --------------------------------------
    ranks = sorted(step.rank for step in card.steps)
    rank_check = _check(
        "ranks",
        ranks == list(range(1, len(ranks) + 1)),
        f"ranks are {ranks}; the plan needs 1..{len(ranks)}"
        if ranks != list(range(1, len(ranks) + 1))
        else f"ranks 1..{len(ranks)} with no gap or repeat",
    )

    # -- evidence: the report's coverage is the labels on its own blocks ----------------
    # The plan's open/done state is read from that coverage list, so this check guards the
    # source: a hand-edited or stale report could claim a kind solved while every block of
    # it still says analytic, and the plan would then rank work that was never done.
    labels_by_kind: dict[str, set[str]] = {}
    for block in evidence.get("blocks") or []:
        if isinstance(block, dict):
            labels_by_kind.setdefault(str(block.get("kind", "")), set()).add(
                str(block.get("status", ""))
            )
    evidence_problems = []
    for kind, labels in sorted(labels_by_kind.items()):
        if "em_verified" in labels and kind not in solved:
            evidence_problems.append(
                f"{kind} has an em_verified block, and the coverage list does not name it"
            )
        elif "em_verified" not in labels and kind in solved:
            evidence_problems.append(
                f"the coverage list names {kind} solved, and none of its blocks is em_verified"
            )
    evidence_check = _check(
        "evidence",
        not evidence_problems,
        "; ".join(evidence_problems[:3])
        if evidence_problems
        else f"{len(solved)} of {len(labels_by_kind)} kind(s) solved, and the block labels "
        "in the evidence report agree",
    )

    # -- ports: each pattern names the block's ports, and the patterns cover them -----
    port_problems = []
    for step in card.steps:
        block_ports = ports_by_kind.get(step.kind)
        if block_ports is None:
            continue
        uncovered = [
            name
            for name in block_ports
            if not any(fnmatch.fnmatchcase(name, pattern) for pattern in step.ports)
        ]
        if uncovered:
            port_problems.append(
                f"{step.kind}: the plan's patterns {list(step.ports)} do not name "
                f"{uncovered}"
            )
        for pattern in step.ports:
            if not _matches(pattern, block_ports):
                port_problems.append(
                    f"{step.kind}: pattern {pattern!r} matches none of its ports "
                    f"{block_ports}"
                )
    port_check = _check(
        "ports",
        not port_problems,
        "; ".join(port_problems[:3])
        if port_problems
        else "every step's patterns name and cover the ports of every block of its kind "
        f"({len(card.steps)} step(s))",
    )

    # -- needs: a solver the evidence card accepts, and an acceptance line ------------
    needs_problems = [
        f"steps.{step.kind}.solver is {step.solver!r}, which the evidence card does not accept: "
        f"{list(card.solvers)}"
        for step in card.steps
        if step.solver not in card.solvers
    ]
    needs_check = _check(
        "needs",
        not needs_problems,
        "; ".join(needs_problems[:3])
        if needs_problems
        else f"{len(card.steps)} step(s), each with a solver, a reason and an acceptance line",
    )

    # -- first: the top of the plan is open ------------------------------------------
    first = next((step for step in card.steps if step.rank == 1), None)
    if first is None:
        first_detail = "the plan has no rank 1 step"
        first_ok = False
    elif first.kind in solved:
        first_detail = (
            f"rank 1 is {first.kind!r}, and the evidence report already counts it as solved; "
            "reorder the plan so the top step is the work still open"
        )
        first_ok = False
    else:
        first_detail = (
            f"rank 1 is {first.kind!r}, and the evidence report counts it as a model, so the "
            "top of the plan is work still open"
        )
        first_ok = True
    first_check = _check("first", first_ok, first_detail)

    checks = [kind_check, rank_check, evidence_check, port_check, needs_check, first_check]
    failures = [check for check in checks if not check["passes"]]
    order = [row["kind"] for row in rows if row["status"] == "open"]
    return {
        "card": card.name,
        "status": card.status,
        "source": card.source,
        "evidence_npz": evidence.get("core_npz"),
        "counts": {
            "kinds": len(planned),
            "steps": len(card.steps),
            "open": len(order),
            "solved": len(solved),
        },
        "order": order,
        "solved": solved,
        "plan": rows,
        "checks": checks,
        "failures": failures,
        "passes": not failures,
    }


@dataclass(frozen=True)
class SolvePlanResult:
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
    manifest_path: str | Path | None = None,
    evidence_path: str | Path | None = None,
    evidence_card_path: str | Path | None = None,
) -> SolvePlanResult:
    """Order this build's EM work and check the order, writing ``em_solve_plan_report.json``."""
    card = load_card(card_path, evidence_card_path)
    manifest_file = Path(manifest_path) if manifest_path is not None else cfg.path("layout")
    evidence_file = Path(evidence_path) if evidence_path is not None else cfg.path("em_blocks")
    if not manifest_file.is_file():
        raise SolvePlanError(f"layout manifest not found: {manifest_file}; run `pta all` first")
    if not evidence_file.is_file():
        raise SolvePlanError(
            f"evidence report not found: {evidence_file}; run `pta em-blocks` first"
        )
    payload = report(card, _load_json(manifest_file), _load_json(evidence_file))
    return SolvePlanResult(
        report=payload, report_path=_write(payload, cfg.path("em_plan"))
    )


def summarize(payload: dict[str, Any]) -> str:
    """One line for the CLI: the order, the open count and the failures."""
    verdict = "PASS" if payload["passes"] else "FAIL"
    counts = payload["counts"]
    order = ", ".join(payload["order"]) if payload["order"] else "nothing open"
    return (
        f"{verdict} EM solve plan ({payload['status']}): {counts['open']} of "
        f"{counts['kinds']} kind(s) open, ranked {order}, "
        f"{len(payload['failures'])} failed check(s)"
    )
