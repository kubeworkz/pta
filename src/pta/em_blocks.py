"""Which block models in the build came from an EM solve, and which are still models.

A fab signs off on a solvable claim. Every block in the chip carries a status: `analytic`
(a model someone wrote down), `em_verified` (an extraction from an electromagnetic solve)
or `unverified` (an artifact with no backend string at all). The status lives in
``layout_manifest.json``, but nothing held it to an artifact: a label could be raised in
the manifest and the build still reported itself as solved.

``pta em-blocks`` reads ``configs/em_blocks.yaml``, the layout manifest, the core and mux
S-matrices and the chip S-matrix, and checks the labels against what produced them:

* **blocks** — the manifest names blocks, and every block's kind is one the card knows.
* **labels** — every block's status is in the card's vocabulary.
* **evidence** — a block labelled ``em_verified`` has an artifact behind it: the card names
  the file for its kind, the file exists, and its backend string is a solver's.
* **matrix** — the core S-matrix reads as this build's core: one square matrix per comb
  line, sized by the port count the core block names, in ``IN_i``/``OUT_i`` order.
* **physics** — that matrix is reciprocal and passive, so it is a block a circuit solve can
  use, not just an array.
* **consistency** — the manifest's per-kind status and the core block's status are the ones
  its backend produces, so no label is raised by hand.
* **chip** — ``chip_smatrix.npz`` was solved from the same core backend the manifest names,
  so the report describes the matrix the build actually carries.

``status: local`` travels with the report, as it does for the frame, the deck and the cell
library: the labels and the tolerances are ours, and no foundry has seen them. The report
says which labels are backed; it does not say a solve is right, which is what an EM expert
reads from the extraction itself.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .config import ARTIFACTS, AcceleratorConfig

#: The shipped card. Resolved against the repository, not the working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
CARD_PATH = REPO_ROOT / "configs" / "em_blocks.yaml"

#: The labels the manifest's status strings come from (`layout.core_status`, the block
#: descriptions, the per-kind summary). A card that drops one cannot describe this build.
_REQUIRED_LABELS = ("analytic", "em_verified", "unverified")


class EmBlockError(ValueError):
    """The card, the manifest or an S-matrix cannot be read as this module needs them."""


@dataclass(frozen=True)
class EmBlockCard:
    """The parsed card: the vocabulary and the evidence table a PDK's own would replace."""

    name: str
    status: str
    source: str
    labels: tuple[str, ...]
    solver_backends: tuple[str, ...]
    evidence: dict[str, str | None]
    reciprocity_tol: float
    passivity_max: float


def _number(value: Any, where: str, *, positive: bool = True) -> float:
    """A number from the card, or a failure that names the entry."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EmBlockError(f"{where} must be a number, got {value!r}")
    if positive and value <= 0.0:
        raise EmBlockError(f"{where} must be a positive number, got {value!r}")
    if not positive and value < 0.0:
        raise EmBlockError(f"{where} must not be negative, got {value!r}")
    return float(value)


def _names(value: Any, where: str) -> tuple[str, ...]:
    """A non-empty list of distinct strings from the card."""
    if not isinstance(value, list) or not value:
        raise EmBlockError(f"{where} must be a non-empty list")
    names = tuple(str(item) for item in value)
    if len(set(names)) != len(names):
        raise EmBlockError(f"{where} names one entry twice: {sorted(names)}")
    return names


def load_card(path: str | Path | None = None) -> EmBlockCard:
    """Read and check the card.

    A missing or half-filled card is an error, never a quiet default: the vocabulary is the
    claim, and a report written against a guessed one says nothing about the build.
    """
    card_path = CARD_PATH if path is None else Path(path)
    if not card_path.is_file():
        raise EmBlockError(f"EM block card not found: {card_path}")
    try:
        payload = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise EmBlockError(f"card {card_path} is not valid YAML: {exc}") from exc
    if not isinstance(payload, dict):
        raise EmBlockError(f"card {card_path} is not a mapping")

    try:
        labels = _names(payload["labels"], "labels")
        missing = [label for label in _REQUIRED_LABELS if label not in labels]
        if missing:
            raise EmBlockError(
                f"labels must carry every status the manifest writes; missing {missing}"
            )
        solver_backends = _names(payload["solver_backends"], "solver_backends")
        raw_evidence = payload["evidence"]
        if not isinstance(raw_evidence, dict) or not raw_evidence:
            raise EmBlockError("evidence must be a non-empty mapping of kind to artifact")
        evidence: dict[str, str | None] = {}
        for kind, artifact in raw_evidence.items():
            if artifact is None:
                evidence[str(kind)] = None
                continue
            name = str(artifact)
            if name not in ARTIFACTS:
                raise EmBlockError(
                    f"evidence.{kind} names {name!r}, which is not an artifact this build "
                    f"writes: {sorted(ARTIFACTS)}"
                )
            evidence[str(kind)] = name
        parsed = EmBlockCard(
            name=str(payload["name"]),
            status=str(payload["status"]),
            source=str(payload.get("source", "")),
            labels=labels,
            solver_backends=solver_backends,
            evidence=evidence,
            reciprocity_tol=_number(
                payload["reciprocity_tol"], "reciprocity_tol", positive=False
            ),
            passivity_max=_number(payload["passivity_max"], "passivity_max"),
        )
    except KeyError as exc:
        raise EmBlockError(f"card {card_path} has no {exc.args[0]!r} entry") from exc
    return parsed


def _load_json(path: str | Path) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise EmBlockError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise EmBlockError(f"{path} is not a JSON object")
    return payload


def _read_core(path: str | Path) -> tuple[np.ndarray | None, str | None, str]:
    """The stored core matrix and its backend string, or a problem line naming the file."""
    file = Path(path)
    if not file.is_file():
        return None, None, f"no core S-matrix at {file}; run `pta all` first"
    try:
        data = np.load(file)
        matrix = np.asarray(data["s_matrix"], dtype=complex)
        backend = str(np.asarray(data["backend"]).item())
    except Exception as exc:  # not a zip, a key missing, a non-numeric array, ...
        return None, None, f"{file} is not a core S-matrix: {exc}"
    return matrix, backend, ""


def _read_mux(path: str | Path | None) -> tuple[np.ndarray | None, str | None, str, str]:
    """The stored mux matrix, backend and scope, or a problem line naming the file."""
    if path is None:
        return None, None, "", "no mux S-matrix path was given"
    file = Path(path)
    if not file.is_file():
        return None, None, "", f"no mux S-matrix at {file}; run `pta import-mux` first"
    try:
        data = np.load(file, allow_pickle=False)
        matrix = np.asarray(data["s_matrix"], dtype=complex)
        ports = [str(name) for name in data["ports"]]
        freqs = np.asarray(data["freqs_hz"], dtype=float)
        backend = (
            str(np.asarray(data["backend"]).item())
            if "backend" in data
            else "unknown"
        )
        scope = (
            str(np.asarray(data["model_scope"]).item())
            if "model_scope" in data
            else ""
        )
    except Exception as exc:  # not a zip, a key missing, a non-numeric array, ...
        return None, None, "", f"{file} is not a mux S-matrix: {exc}"
    if matrix.ndim != 3 or matrix.shape[1] != matrix.shape[2]:
        return None, None, "", f"{file} is not a mux S-matrix: matrix shape {matrix.shape}"
    if matrix.shape[0] != freqs.shape[0] or matrix.shape[1] != len(ports):
        return None, None, "", (
            f"{file} is not a mux S-matrix: matrix {matrix.shape} for {freqs.shape[0]} "
            f"line(s) and {len(ports)} port(s)"
        )
    expected = [f"CH_IN_{k}" for k in range(max(0, len(ports) - 1))] + ["BUS_OUT"]
    if ports != expected:
        return None, None, "", f"{file} names mux ports {ports}, expected {expected}"
    if not np.all(np.isfinite(matrix)):
        return None, None, "", f"{file} contains non-finite mux amplitudes"
    return matrix, backend, scope, ""


def _status_for(backend: str) -> str:
    """The label a backend string produces, from the same rule the manifest uses."""
    from .layout import backend_status

    return backend_status(backend)


def _check(name: str, passes: bool, detail: str) -> dict[str, Any]:
    return {"check": name, "passes": bool(passes), "detail": detail}


def _ports(block: dict[str, Any]) -> tuple[list[str], list[str]]:
    """The input and output port names of a core block, in index order."""
    names = list((block.get("ports") or {}).keys())
    inputs = sorted((name for name in names if name.startswith("IN_")), key=lambda n: int(n[3:]))
    outputs = sorted((name for name in names if name.startswith("OUT_")), key=lambda n: int(n[4:]))
    return inputs, outputs


def report(
    card: EmBlockCard,
    manifest: dict[str, Any],
    core_path: str | Path,
    chip_path: str | Path,
    mux_path: str | Path | None = None,
) -> dict[str, Any]:
    """The labels against the artifacts: blocks, labels, evidence, matrix, physics, chip."""
    blocks = [block for block in (manifest.get("blocks") or []) if isinstance(block, dict)]
    rows = [
        {
            "name": str(block.get("name", "")),
            "kind": str(block.get("kind", "")),
            "status": str(block.get("status", "")),
            "evidence": card.evidence.get(str(block.get("kind", ""))),
        }
        for block in blocks
    ]
    matrix, backend, core_problem = _read_core(core_path)
    mux_matrix, mux_backend, mux_scope, mux_problem = _read_mux(mux_path)

    # -- blocks: the manifest names blocks, and the card knows their kinds ------------
    block_problems: list[str] = []
    if not blocks:
        block_problems.append("the layout manifest lists no block")
    for row in rows:
        if not row["name"] or not row["kind"]:
            block_problems.append(f"a block has no name or no kind: {row}")
        elif row["kind"] not in card.evidence:
            block_problems.append(
                f"{row['name']} is a {row['kind']!r}, which the card does not name; "
                f"known kinds: {sorted(card.evidence)}"
            )
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["kind"]] = counts.get(row["kind"], 0) + 1
    block_check = _check(
        "blocks",
        not block_problems,
        "; ".join(block_problems[:3])
        if block_problems
        else f"{len(rows)} block(s) of {len(counts)} kind(s): "
        + ", ".join(f"{kind} x{count}" for kind, count in sorted(counts.items())),
    )

    # -- labels: every status is in the card's vocabulary ---------------------------
    label_problems = [
        f"{row['name']} is {row['status']!r}; the card allows {list(card.labels)}"
        for row in rows
        if row["status"] not in card.labels
    ]
    label_check = _check(
        "labels",
        not label_problems,
        "; ".join(label_problems[:3])
        if label_problems
        else "every status is one the card names: "
        + ", ".join(
            f"{label} x{sum(1 for row in rows if row['status'] == label)}"
            for label in card.labels
            if any(row["status"] == label for row in rows)
        ),
    )

    # -- evidence: a solve label has an artifact behind it --------------------------
    claims = [row for row in rows if row["status"] == "em_verified"]
    evidence_problems: list[str] = []
    backed: list[str] = []
    for row in claims:
        artifact = row["evidence"]
        if artifact is None:
            evidence_problems.append(
                f"{row['name']} ({row['kind']}) claims em_verified, and the card names no "
                "artifact that proves a solve for that kind"
            )
            continue
        if artifact == "core_npz":
            if matrix is None:
                evidence_problems.append(
                    f"{row['name']} claims em_verified and {core_problem}"
                )
            elif backend not in card.solver_backends:
                evidence_problems.append(
                    f"{row['name']} claims em_verified; {artifact} records backend "
                    f"{backend!r}, not one of {list(card.solver_backends)}"
                )
            else:
                backed.append(f"{row['name']} from {artifact} (backend {backend!r})")
        elif artifact == "mux_npz":
            if mux_matrix is None:
                evidence_problems.append(
                    f"{row['name']} claims em_verified and {mux_problem}"
                )
            elif mux_backend not in card.solver_backends:
                evidence_problems.append(
                    f"{row['name']} claims em_verified; {artifact} records backend "
                    f"{mux_backend!r}, not one of {list(card.solver_backends)}"
                )
            else:
                note = f", scope: {mux_scope}" if mux_scope else ""
                backed.append(
                    f"{row['name']} from {artifact} (backend {mux_backend!r}{note})"
                )
        else:
            evidence_problems.append(
                f"{row['name']} claims em_verified, and {artifact!r} has no evidence rule "
                "in this report"
            )
    if claims and not evidence_problems:
        evidence_detail = f"{len(claims)} block(s) claim a solve, each with its artifact: " + (
            ", ".join(backed)
        )
    elif evidence_problems:
        evidence_detail = "; ".join(evidence_problems[:3])
    else:
        evidence_detail = (
            f"no block claims a solve: {len(rows)} block(s) labelled "
            + ", ".join(sorted({row["status"] for row in rows}))
        )
    evidence_check = _check("evidence", not evidence_problems, evidence_detail)

    # -- matrix: the core S-matrix reads as this build's core -----------------------
    core_block = next((block for block in blocks if block.get("kind") == "freeform_core"), None)
    matrix_problems: list[str] = []
    inputs, outputs = _ports(core_block) if core_block is not None else ([], [])
    if core_block is None:
        matrix_problems.append("the manifest has no freeform_core block to size the matrix")
    if matrix is not None and core_block is not None:
        if matrix.ndim != 3 or matrix.shape[1] != matrix.shape[2]:
            matrix_problems.append(
                f"the core S-matrix is {matrix.shape}; one square matrix per line is expected"
            )
        elif matrix.shape[1] != 2 * len(inputs) or matrix.shape[1] == 0:
            matrix_problems.append(
                f"the core S-matrix is {matrix.shape[1]} x {matrix.shape[2]}, and the block "
                f"names {len(inputs)} input(s) and {len(outputs)} output(s)"
            )
        elif len(inputs) != len(outputs):
            matrix_problems.append(
                f"the block names {len(inputs)} input(s) and {len(outputs)} output(s)"
            )
        else:
            wanted = [f"IN_{index}" for index in range(len(inputs))] + [
                f"OUT_{index}" for index in range(len(outputs))
            ]
            if inputs + outputs != wanted:
                matrix_problems.append(
                    f"the block's ports are {inputs + outputs}; a core names {wanted}"
                )
    if mux_matrix is not None:
        mux_blocks = [block for block in blocks if block.get("kind") == "wdm_mux"]
        if not mux_blocks:
            matrix_problems.append("a mux S-matrix is present and the manifest has no wdm_mux block")
        for block in mux_blocks:
            names = list((block.get("ports") or {}).keys())
            if mux_matrix.shape[1] != len(names):
                matrix_problems.append(
                    f"the mux S-matrix is {mux_matrix.shape[1]} x {mux_matrix.shape[2]}, "
                    f"and {block.get('name')} names {len(names)} port(s)"
                )
    if matrix is None and core_problem:
        matrix_problems.append(core_problem)
    matrix_check = _check(
        "matrix",
        not matrix_problems,
        "; ".join(matrix_problems[:3])
        if matrix_problems
        else f"{matrix.shape[0]} line(s) of {matrix.shape[1]} x {matrix.shape[2]}, "
        f"{len(inputs)} input(s) and {len(outputs)} output(s) as the core block names them",
    )

    # -- physics: the matrix is reciprocal and passive -----------------------------
    physics_problems: list[str] = []
    asymmetry = None
    gain = None
    mux_asymmetry = None
    mux_gain = None
    if matrix is not None and matrix.ndim == 3 and matrix.shape[1] == matrix.shape[2]:
        asymmetry = float(np.max(np.abs(matrix - matrix.transpose(0, 2, 1))))
        if asymmetry > card.reciprocity_tol:
            physics_problems.append(
                f"the core S-matrix differs from its transpose by {asymmetry:.3e}; the card "
                f"allows {card.reciprocity_tol:.0e}"
            )
        if matrix.shape[1]:
            gain = float(np.max(np.linalg.svd(matrix, compute_uv=False)))
            if gain > card.passivity_max:
                physics_problems.append(
                    f"the core S-matrix amplifies: largest singular value {gain:.3f}, the "
                    f"card allows {card.passivity_max:.3f}"
                )
    elif core_problem:
        physics_problems.append(core_problem)
    if mux_matrix is not None and mux_matrix.ndim == 3 and mux_matrix.shape[1] == mux_matrix.shape[2]:
        mux_asymmetry = float(np.max(np.abs(mux_matrix - mux_matrix.transpose(0, 2, 1))))
        if mux_asymmetry > card.reciprocity_tol:
            physics_problems.append(
                f"the mux S-matrix differs from its transpose by {mux_asymmetry:.3e}; the "
                f"card allows {card.reciprocity_tol:.0e}"
            )
        if mux_matrix.shape[1]:
            mux_gain = float(np.max(np.linalg.svd(mux_matrix, compute_uv=False)))
            if mux_gain > card.passivity_max:
                physics_problems.append(
                    f"the mux S-matrix amplifies: largest singular value {mux_gain:.3f}, "
                    f"the card allows {card.passivity_max:.3f}"
                )
    physics_detail = (
        "; ".join(physics_problems[:3])
        if physics_problems
        else f"reciprocal to {asymmetry:.1e} (card {card.reciprocity_tol:.0e}), passivity "
        f"{gain:.3f} (card <= {card.passivity_max:.2f})"
    )
    if not physics_problems and mux_asymmetry is not None and mux_gain is not None:
        physics_detail += f"; mux reciprocal to {mux_asymmetry:.1e}, passivity {mux_gain:.3f}"
    physics_check = _check("physics", not physics_problems, physics_detail)

    # -- consistency: the labels are the ones the backend produces -----------------
    consistency_problems: list[str] = []
    model_status = manifest.get("model_status") or {}
    for kind in counts:
        if kind not in model_status:
            consistency_problems.append(f"{kind} has no entry in model_status")
            continue
        statuses = {row["status"] for row in rows if row["kind"] == kind}
        if statuses != {str(model_status[kind])}:
            consistency_problems.append(
                f"model_status says {kind} is {model_status[kind]!r}; its blocks say "
                f"{sorted(statuses)}"
            )
    core_status = None
    if backend is None:
        consistency_problems.append(core_problem or "the core S-matrix records no backend")
    else:
        core_status = _status_for(backend)
        named = str(manifest.get("core_backend", ""))
        if named != backend:
            consistency_problems.append(
                f"the manifest names core backend {named!r}; the S-matrix records {backend!r}"
            )
        if core_block is not None and str(core_block.get("status")) != core_status:
            consistency_problems.append(
                f"the core block is {core_block.get('status')!r}; backend {backend!r} makes "
                f"it {core_status!r}"
            )
        if model_status.get("freeform_core", core_status) != core_status:
            consistency_problems.append(
                f"model_status says the core is {model_status.get('freeform_core')!r}; "
                f"backend {backend!r} makes it {core_status!r}"
            )
    mux_status = None
    if mux_matrix is not None and mux_backend is not None:
        mux_status = _status_for(mux_backend)
        if model_status.get("wdm_mux", mux_status) != mux_status:
            consistency_problems.append(
                f"model_status says the mux is {model_status.get('wdm_mux')!r}; "
                f"backend {mux_backend!r} makes it {mux_status!r}"
            )
        for block in blocks:
            if block.get("kind") == "wdm_mux" and str(block.get("status")) != mux_status:
                consistency_problems.append(
                    f"the mux block is {block.get('status')!r}; backend {mux_backend!r} "
                    f"makes it {mux_status!r}"
                )
    consistency_detail = (
        "; ".join(consistency_problems[:3])
        if consistency_problems
        else f"every kind's label is the one its backend produces; the core's is "
        f"{core_status!r}"
        + (f", the mux's is {mux_status!r}" if mux_status is not None else "")
    )
    consistency_check = _check("consistency", not consistency_problems, consistency_detail)

    # -- chip: the chip S-matrix was solved from the same core ---------------------
    chip_problems: list[str] = []
    chip_meta: dict[str, Any] = {}
    chip_file = Path(chip_path)
    if not chip_file.is_file():
        chip_problems.append(f"no chip S-matrix at {chip_file}; run `pta all` first")
    else:
        try:
            raw = np.load(chip_file)["meta"]
            chip_meta = json.loads(str(np.asarray(raw).item()))
        except Exception as exc:  # not a zip, no meta, bad JSON, ...
            chip_problems.append(f"{chip_file} carries no readable meta: {exc}")
        else:
            chip_backend = str(chip_meta.get("core_backend", ""))
            if backend is not None and chip_backend != backend:
                chip_problems.append(
                    f"{chip_file.name} was solved from core backend {chip_backend!r}; the "
                    f"core S-matrix records {backend!r}"
                )
    chip_check = _check(
        "chip",
        not chip_problems,
        "; ".join(chip_problems[:3])
        if chip_problems
        else f"{chip_file.name} solved from core backend "
        f"{str(chip_meta.get('core_backend', ''))!r}, as the manifest names it",
    )

    checks = [
        block_check,
        label_check,
        evidence_check,
        matrix_check,
        physics_check,
        consistency_check,
        chip_check,
    ]
    failures = [check for check in checks if not check["passes"]]
    solved_kinds = sorted(
        {row["kind"] for row in rows if row["status"] == "em_verified" and row["evidence"]}
    )
    return {
        "card": card.name,
        "status": card.status,
        "source": card.source,
        "core_npz": str(core_path),
        "mux_npz": str(mux_path) if mux_path is not None else None,
        "chip_npz": str(chip_path),
        "core_backend": backend,
        "mux_backend": mux_backend,
        "mux_model_scope": mux_scope or None,
        "counts": {
            "blocks": len(rows),
            "kinds": len(counts),
            "labels": len({row["status"] for row in rows}),
            "claims": len(claims),
            "solved_kinds": len(solved_kinds),
        },
        "coverage": {
            "solved_kinds": solved_kinds,
            "gaps": sorted(kind for kind in counts if kind not in solved_kinds),
        },
        "blocks": rows,
        "checks": checks,
        "failures": failures,
        "passes": not failures,
    }


@dataclass(frozen=True)
class EmBlockResult:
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
    core_path: str | Path | None = None,
    chip_path: str | Path | None = None,
    mux_path: str | Path | None = None,
) -> EmBlockResult:
    """Hold this build's block labels to their artifacts, writing ``em_block_report.json``."""
    card = load_card(card_path)
    manifest_file = Path(manifest_path) if manifest_path is not None else cfg.path("layout")
    if not manifest_file.is_file():
        raise EmBlockError(f"layout manifest not found: {manifest_file}; run `pta all` first")
    core = Path(core_path) if core_path is not None else cfg.path("core_npz")
    chip = Path(chip_path) if chip_path is not None else cfg.path("chip_npz")
    mux = Path(mux_path) if mux_path is not None else cfg.path("mux_npz")
    payload = report(card, _load_json(manifest_file), core, chip, mux_path=mux)
    return EmBlockResult(report=payload, report_path=_write(payload, cfg.path("em_blocks")))


def summarize(payload: dict[str, Any]) -> str:
    """One line for the CLI: the labels backed, the gaps and the failures."""
    counts = payload["counts"]
    verdict = "PASS" if payload["passes"] else "FAIL"
    gaps = payload["coverage"]["gaps"]
    gap_text = f"{len(gaps)} kind(s) still models: {', '.join(gaps)}" if gaps else "no gaps"
    return (
        f"{verdict} EM blocks ({payload['status']}): "
        f"{counts['solved_kinds']}/{counts['kinds']} kind(s) solve-backed, "
        f"{counts['claims']}/{counts['blocks']} block(s) claim a solve, {gap_text}, "
        f"{len(payload['failures'])} failed check(s)"
    )
