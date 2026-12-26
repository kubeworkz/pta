"""Portal upload bundle: manifest with checksums plus a single zip archive."""

from __future__ import annotations

import hashlib
import json
import platform
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .config import AcceleratorConfig

UPLOAD_README = """# PTA golden build - portal upload

## Tidy3D

Before the core jobs, upload `tidy3d_validate_straight.json` and run
`python -m pta.validate_straight <downloaded>.hdf5`. A straight guide must show forward
power near 1 and weak backward/reflection power; the full checklist is in
`docs/tidy3d-validation.md`. Only then spend credits on the core runs.

1. `tidy3d_design_spec.json` describes the inverse-design problem (stack, design region,
   comb lines, target matrices, filter and projection schedule). Submit it to the
   inverse-design service to produce the freeform mask.
2. `pta_core.gds` is the freeform core geometry (layer {sin_layer} SiN, layer {tfln_layer}
   TFLN mesa).
3. `tidy3d/tidy3d_verify_in*.json` are complete 3D FDTD simulations of that GDS, one per
   input port. Upload each, export the output-monitor amplitudes as
   `verify_in<i>.npz` (key `amplitudes`, shape `(K, N)`), then run
   `pta import-em --density <mask.npy> --monitors <dir>` to write a reciprocal, passive
   `core_smatrix.npz` carrying the density map. With the downloaded `SimulationData`
   files, `pta import-em --design-data design.hdf5 --verify-data verify_in0.hdf5 ...`
   extracts and imports them in one command.
4. Run `pta all --core artifacts/core_smatrix.npz` and report the Frobenius error against
   the analytic kernel and the worst back-reflection.

## PhotonForge

1. `pta_chip.gds` is the full tapeout layout. Import it as a library and check the layer map
   in `layout_manifest.json`.
2. `chip_smatrix.npz` holds the solved circuit S-matrix at every comb line, with the port
   order listed in the file, for cross-checking the imported layout.
3. `layout_manifest.json` lists every block, its model class and its verification status, so
   the portal can flag blocks that still need an EM sweep.
4. `drc_core.json` and `drc_chip.json` are the polygon-level DRC reports for the SiN and
   TFLN layers.
5. `deck_drc.json` and `deck_lvs.json` are the electrical deck's reports: width, space and
   pad size on the heater and RF layers, and the drawn netlist against the declared one.
   Their `status` field reads `local`: these are our rules, not a foundry deck.
6. `layer_map.json` and `device_list.json` (with `.csv` copies and
   `submission_report.json`) are the two tables a fab asks for: every layer and datatype the
   GDS uses, and every instance with its position, size and port count. The report says
   which checks passed and carries `status: local`.
7. `pta_frame.gds` and `frame_report.json` are the die frame drawn around the design: the
   seal ring, the die edge and the dummy fill, on three layers of their own. The report
   checks the die against a shuttle's field, the ring's closure, the design's clearance,
   the scribe lane and the fill. Its numbers are ours (`status: local`); a shuttle's frame
   card replaces `configs/die_frame.yaml`.
8. `pta_test_structures.gds` and `test_structure_report.json` are the optical test
   structures: ring monitors, cutback loss guides, kerf pairs and four alignment marks on
   one block beside the die. The report checks each structure against its slot and the
   card, the block's layers and its fit in the field. Its numbers are ours
   (`status: local`); a foundry's card replaces `configs/test_structures.yaml`.
9. `pdk_report.json` holds the cell library the layout is built from: `configs/pdk_cells.yaml`
   names each cell kind with its layers, size and ports, and the report checks every device
   against it — its kind, its layers, its size, its ports on metal, the layer map's names and
   that each placement is the cell itself. These cells are ours (`status: local`), not a
   foundry PDK; a PDK replaces the card and the drawing together.
10. `em_block_report.json` holds which block models came from an EM solve and which are
   still models: every block's label is held to the artifact that produced it (the core
   npz's backend string, the per-kind summary, the matrix's port count, reciprocity and
   passivity, and the chip matrix's backend), and the kinds still models are listed as
   gaps. Its numbers are ours (`status: local`); a foundry's card replaces
   `configs/em_blocks.yaml`.
11. `em_solve_plan_report.json` orders the EM work that report leaves open: one ranked
   step per block kind, with the reason for its place, the ports its solve monitors, the
   solver and the acceptance line it has to meet, held to the manifest and the evidence
   report. Its numbers are ours (`status: local`); a foundry's plan replaces
   `configs/em_solve_plan.yaml`.
12. `throughput_report.json` asks what the next TOPS cost: one option per lever
   (lanes, comb lines, baud rate, laser efficiency, electrode length), each
   evaluated by the system model on this build's config, with its power, die
   area and dies per 200 mm wafer. It is held to the report's own checks: the
   baseline row against the build's metrics, every lever covered by an option,
   every option above the assumed rate naming what has to be measured first,
   every figure marked as a model output at its rate, the baseline die and its lane and
   line counts against `layout_manifest.json` (the manifest `em_solve_plan.yaml` is held
   to), and the best option inside the card's power and area limits. Two of the options are
   targets: they name a published part in the card's `field` section, and the report says
   how far each sits from that part in throughput and efficiency and how far its die is
   outside the limits. Both sides are counted in MACs first — this model's TOPS counts a
   multiply and an add separately — and the report names that basis; a target behind its
   part on both figures fails. A target may state the margin it has to hold, which is the
   honest answer when the efficiency rests on a laser wall-plug and a trimmer budget nobody
   has measured; the card states the range those two are swept over, the sweep check reports
   the lane count every corner of it needs to hold that margin, and the card carries the bank
   the hardest corner needs, so the lead is claimed of the part rather than of one guess. A
   card whose lane count has gone stale fails both checks and each names the setting to
   write. Its numbers are ours (`status: local`); a foundry's requirements
   replace `configs/throughput_options.yaml`.
13. GDS import check: with the PTA technology installed, run
   `python scripts/load_gds_photonforge.py artifacts/pta_chip.gds --boundary xy`. It must
   find 46 cells (the top cell `PTA_GOLDEN_BUILD` with 45 references) and 16 chip-edge SiN
   ports (12 `COMB_SIG_IN_*` at x = 0 and 4 `COMB_LO_IN_*` at x = 11889). The 8
   `PD_POS_*`/`PD_NEG_*` manifest ports sit inside the chip on the hybrids. The plain run
   without `--boundary xy` over-reports ports (1844 on the top cell) because it detects raw
   polygon corners, so pass `--boundary xy`. Check the two block files the same way:
   `artifacts/pta_core.gds` holds 1 cell (`FREEFORM_CORE`) with 8 boundary SiN ports (4
   inputs at x = -10.5 and 4 outputs at x = 10.5; the plain run finds 16, with the extra 8
   at the inner stub ends), and `artifacts/lo_splitter.gds` holds 1 cell
   (`LO_MMI_SPLITTER`) with 5 SiN ports (1 input at x = 0 and 4 outputs at x = 160). The
   same 8 core ports appear on the chip cell.

## Sign-off checklist

- [ ] DRC clean on both layers (see `drc_chip.json`)
- [ ] Electrical DRC and LVS clean (see `deck_lvs.json`); the deck is local until the
      foundry's own rule file replaces it
- [ ] Layer map and device list checked (see `submission_report.json`); its layer numbers
      are ours until the foundry's map replaces `configs/layer_map.yaml`
- [ ] Die frame checked (see `frame_report.json`): die fits the shuttle's field, seal ring
      closed, scribe lane and fill drawn; the numbers are ours until a shuttle's card
      replaces `configs/die_frame.yaml`
- [ ] Optical test structures checked (see `test_structure_report.json`): rings, cutbacks,
      kerf pairs and marks drawn beside the die and inside the field; the numbers are ours
      until a foundry's card replaces `configs/test_structures.yaml`
- [ ] Cell library checked (see `pdk_report.json`): every device is its cell's kind, layers,
      size and ports; the cells are ours until a foundry PDK replaces `configs/pdk_cells.yaml`
- [ ] GDS import check clean: `python scripts/load_gds_photonforge.py artifacts/pta_chip.gds
      --boundary xy` finds 46 cells and 16 chip-edge ports; the plain run over-reports ports
      (1844 on the top cell) from raw polygon corners. The same check on
      `artifacts/pta_core.gds` finds 1 cell and 8 boundary ports (16 raw), and on
      `artifacts/lo_splitter.gds` 1 cell and 5 ports
- [ ] Signed MVM relative error below the pass threshold (`verification.json`)
- [ ] Every block label backed by its artifact (see `em_block_report.json`): on this build
      0 of 4 kinds are solve-backed, and the report names the gaps
- [ ] EM solve plan checked (see `em_solve_plan_report.json`): the ranked order covers every
      kind the build places and its top step is still open
- [ ] Throughput options checked (see `throughput_report.json`): every lever has an
      option, the baseline row is the build's own metrics, the figures are the model's at
      each option's rate, the best one fits the card's power and area limits, and the target's
      margin is swept over the stated range of the laser wall-plug and trimmer budget
- [ ] Freeform core S-matrix replaced by the Tidy3D extraction (`core_smatrix.npz`)
- [ ] Mux, MZM and hybrid models replaced by EM/EO sweeps before tapeout
- [ ] Layer map confirmed against the foundry DRM
{pad_note}
"""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _port_pad_note(count: int) -> str:
    """Upload checklist line stating whether the built mask is padded at any port."""
    if count <= 0:
        return "- [ ] No port pads: the built mask matches the solved design at every port"
    return (
        f"- [ ] Padded core: the build padded {count} port(s) of the ingested core, so "
        "the built mask differs from the solved design at those ports; the S-matrix and "
        "MVM are the core's solve, which has no pad"
    )


def _port_pad_count(paths: list[Path]) -> int:
    """``port_pads`` in the packaged ``drc_core.json`` report, or 0 when there is none."""
    for path in paths:
        if path.name != "drc_core.json":
            continue
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return 0
        pads = report.get("port_pads")
        return len(pads) if isinstance(pads, dict) else 0
    return 0


def _arcname(path: Path, artifacts_dir: Path) -> str:
    """Name inside the archive: artifacts in a subdirectory keep that folder.

    ``touchstone/`` holds one file per comb line and must stay a folder, both because the
    names repeat across runs and because the index refers to them relatively. A file
    outside the artifacts directory is packed under its plain name.
    """
    try:
        relative = path.resolve().relative_to(artifacts_dir.resolve())
    except ValueError:
        return path.name
    return path.name if relative.parent == Path(".") else relative.as_posix()


def build_bundle(
    cfg: AcceleratorConfig,
    files: Iterable[str | Path],
    manifest_extra: dict[str, Any] | None = None,
    out_dir: str | Path = "dist",
) -> Path:
    """Write ``portal_manifest.json`` and a zip of every artifact beside it."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    artifacts_dir = Path(cfg.artifacts_dir)
    entries: list[dict[str, Any]] = []
    resolved: list[Path] = []
    packed: list[tuple[Path, str]] = []
    for item in files:
        path = Path(item)
        if not path.exists():
            continue
        resolved.append(path)
        # The manifest entry names the file where the archive holds it, so a reader can
        # find ``touchstone/...`` or ``tidy3d/...`` instead of guessing the folder.
        arcname = _arcname(path, artifacts_dir)
        packed.append((path, arcname))
        entries.append({"name": arcname, "bytes": path.stat().st_size, "sha256": sha256(path)})

    manifest = {
        "schema": "pta.portal_bundle.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "chip": "PTA_GOLDEN_BUILD",
        "configuration": {
            "N": cfg.N,
            "K": cfg.K,
            "wavelengths_nm": [round(w * 1e3, 3) for w in cfg.wavelengths_um],
            "layers": {name: list(layer) for name, layer in cfg.layers.items()},
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "files": entries,
        "total_bytes": sum(entry["bytes"] for entry in entries),
    }
    if manifest_extra:
        manifest.update(manifest_extra)

    manifest_path = out_dir / "portal_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")

    # The bundle summary carries the count so the upload checklist can say the core
    # was padded; ``pta bundle`` has no summary, so read it from the packaged report.
    summary = manifest.get("summary")
    port_pads: int | None = None
    if isinstance(summary, dict) and "port_pads" in summary:
        port_pads = int(summary["port_pads"])
    if port_pads is None:
        port_pads = _port_pad_count(resolved)

    readme_path = out_dir / "README_UPLOAD.md"
    readme_path.write_text(
        UPLOAD_README.format(
            sin_layer=cfg.layer("sin_core"),
            tfln_layer=cfg.layer("tfln_slab"),
            pad_note=_port_pad_note(port_pads),
        ),
        encoding="utf-8",
    )

    bundle_path = out_dir / "pta_portal_bundle.zip"
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, arcname in packed:
            archive.write(path, arcname=arcname)
        archive.write(manifest_path, arcname=manifest_path.name)
        archive.write(readme_path, arcname=readme_path.name)
    return bundle_path
