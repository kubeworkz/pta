"""Upload the WDM mux Tidy3D simulations as drafts without creating duplicates.

The script checks the target folder for a task with the same name before every
upload:

- one match: reuse that task and do not upload again;
- two or more matches: reject the run before any upload, list the task IDs,
  and leave the folder unchanged;
- no match: upload the simulation as a draft.

Run it with the workspace virtual environment::

    .venv/Scripts/python.exe scripts/upload_t3d_mux_drafts.py

Use ``--dry-run`` to check the folder and show the plan without uploading.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pta.config import load_config  # noqa: E402

DEFAULT_FOLDER = "pta_mux"
DEFAULT_SPECS_DIR = ROOT / "artifacts" / "tidy3d_mux" / "tidy3d"
DEFAULT_MANIFEST = ROOT / "artifacts" / "tidy3d_mux" / "tidy3d_mux_drafts.json"
DEFAULT_COST_ESTIMATE = ROOT / "artifacts" / "tidy3d_mux" / "tidy3d_mux_cost_estimate.json"
LAUNCHES = ("bus", "drop")


class DuplicateTaskError(RuntimeError):
    """Raised when the target folder has more than one task with the same name."""


def task_name(ring: int, launch: str) -> str:
    """Return the upload name for one ring case and launch port."""
    return f"pta_mux_k{ring}_in_{launch}"


def existing_task(tasks: list[Any], name: str) -> Any | None:
    """Return the single task named ``name``, or reject an ambiguous match."""
    matches = [task for task in tasks if getattr(task, "taskName", None) == name]
    if len(matches) > 1:
        ids = ", ".join(sorted(str(task.task_id) for task in matches))
        raise DuplicateTaskError(
            f"folder has {len(matches)} tasks named {name!r} ({ids}); "
            "remove the duplicate before uploading"
        )
    return matches[0] if matches else None


def _load_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"drafts": []}
    return json.loads(path.read_text(encoding="utf-8"))


def _cost_by_case(path: Path) -> dict[tuple[int, str], float]:
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        (int(entry["ring"]), str(entry["launch"])): float(entry["credits"])
        for entry in payload.get("specs", [])
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", default=DEFAULT_FOLDER)
    parser.add_argument("--specs-dir", type=Path, default=DEFAULT_SPECS_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--cost-estimate", type=Path, default=DEFAULT_COST_ESTIMATE)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="check names and show the plan without uploading or writing the manifest",
    )
    args = parser.parse_args(argv)

    cfg = load_config(ROOT / "configs" / "pta.yaml")
    specs: list[tuple[int, str, Path, str]] = []
    for ring in range(cfg.K):
        for launch in LAUNCHES:
            spec = args.specs_dir / f"tidy3d_mux_k{ring}_in_{launch}.json"
            if not spec.is_file():
                raise SystemExit(f"mux simulation spec not found: {spec}")
            specs.append((ring, launch, spec, task_name(ring, launch)))

    from tidy3d.web.core.task_core import Folder

    folder = Folder.get(args.folder, create=False)
    tasks = list(folder.list_tasks() or []) if folder is not None else []

    plans: list[tuple[int, str, Path, str, Any | None]] = []
    try:
        for ring, launch, spec, name in specs:
            plans.append((ring, launch, spec, name, existing_task(tasks, name)))
    except DuplicateTaskError as exc:
        raise SystemExit(f"{args.folder}: {exc}") from exc

    manifest = _load_manifest(args.manifest)
    previous_cost = {
        (int(entry["ring"]), str(entry["launch"])): float(
            entry.get("estimated_flexcredits", 0.0)
        )
        for entry in manifest.get("drafts", [])
        if "ring" in entry and "launch" in entry
    }
    local_cost = _cost_by_case(args.cost_estimate)

    drafts: list[dict[str, Any]] = []
    missing = False
    for ring, launch, spec, name, match in plans:
        if match is not None:
            task_id = str(match.task_id)
            status = getattr(match, "status", None) or "unknown"
            print(f"{name}: reuse {task_id} (status {status})", flush=True)
        else:
            if args.dry_run:
                print(f"{name}: would upload {spec}", flush=True)
                missing = True
                continue
            import tidy3d as td
            from tidy3d import web

            simulation = td.Simulation.model_validate_json(
                spec.read_text(encoding="utf-8")
            )
            simulation.validate_pre_upload()
            task_id = web.upload(
                simulation,
                task_name=name,
                folder_name=args.folder,
                verbose=False,
            )
            print(f"{name}: uploaded {task_id}", flush=True)
        credits = previous_cost.get(
            (ring, launch), local_cost.get((ring, launch), 0.0)
        )
        drafts.append(
            {
                "ring": ring,
                "launch": launch,
                "spec": str(spec.relative_to(ROOT)),
                "task_id": task_id,
                "estimated_flexcredits": credits,
            }
        )

    if args.dry_run:
        if missing:
            print("dry run: no tasks uploaded and manifest unchanged", flush=True)
        else:
            print("dry run: all tasks already exist, nothing to upload", flush=True)
        return 0

    manifest = {
        "drafts": drafts,
        "total_estimated_flexcredits": float(
            sum(entry["estimated_flexcredits"] for entry in drafts)
        ),
    }
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"manifest: {args.manifest} ({len(drafts)} drafts)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
