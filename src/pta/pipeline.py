"""End-to-end pipeline: design -> layout -> verify -> metrics -> portal artifacts."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import gdstk
import numpy as np

from . import (
    bench as bench_module,
    blocks,
    core as core_module,
    deck,
    drc,
    cells as cells_module,
    em_blocks as em_blocks_module,
    em_plan as em_plan_module,
    frame as frame_module,
    submission as submission_module,
    teststruct as teststruct_module,
    io,
    laser_package as laser_package_module,
    laser_tile as laser_tile_module,
    larger_accelerator as larger_accelerator_module,
    larger_layout as larger_layout_module,
    layout,
    metrics,
    module_card as module_card_module,
    pdk,
    polygons,
    smodels,
    t3d,
    throughput as throughput_module,
    verify,
)
from .config import AcceleratorConfig
from .variation import Process
from .weights import weights_match_target


class CoreIngestError(ValueError):
    """The ``--core`` file could not be read or does not describe a usable core."""


class CoreDensityError(CoreIngestError):
    """An ingested core has no density map, so its geometry cannot be built."""


class CoreDesignRegionError(CoreIngestError):
    """An ingested core was solved on a different design region than this config."""


class CoreCombError(CoreIngestError):
    """An ingested core has a different comb-line count than this config."""


class CoreTargetError(CoreIngestError):
    """An ingested core has weights that do not match this config's targets."""


@dataclass
class PipelineResult:
    cfg: AcceleratorConfig
    core: core_module.CoreModel
    layout_result: layout.LayoutResult
    smatrix: Any
    verification: dict[str, Any]
    metrics: dict[str, Any]
    drc_core: dict[str, Any]
    drc_chip: dict[str, Any]
    artifacts: dict[str, Path] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        """Portal summary: geometry, DRC/MVM results and the padded-port count."""
        x0, y0, x1, y1 = self.layout_result.bounds
        return {
            "chip_size_mm": [round((x1 - x0) / 1000.0, 3), round((y1 - y0) / 1000.0, 3)],
            "ports": len(self.layout_result.ports),
            "blocks": len(self.layout_result.blocks),
            "connections": len(self.layout_result.connections),
            "drc_core_passes": self.drc_core["passes"],
            "drc_chip_passes": self.drc_chip["passes"],
            "deck_drc_passes": (self.metrics.get("deck") or {}).get("drc"),
            "deck_lvs_passes": (self.metrics.get("deck") or {}).get("lvs"),
            "port_pads": len(self.drc_core.get("port_pads", {})),
            "mvm_worst_relative_error": self.verification["worst_relative_error"],
            "mvm_passes": self.verification["passes"],
            "tops": self.metrics["tops"],
            "tops_per_w": self.metrics["tops_per_w"],
            "enob_bits": self.metrics["enob_bits"],
        }


def default_inputs(cfg: AcceleratorConfig, seed: int | None = None) -> np.ndarray:
    rng = np.random.default_rng((cfg.seed if seed is None else seed) + 11)
    return rng.uniform(-1.0, 1.0, size=(cfg.N, cfg.K))


def port_pad(cfg: AcceleratorConfig, y: float, side: float) -> list[float]:
    """The pad box (x0, x1, y0, y1) that fuses the port at ``y`` on ``side`` to the pattern.

    It spans ``port_pad_depth_um`` in from the design boundary, the port footprint plus
    ``port_pad_margin_um``, and one ``drc_freeform_um`` band of taper either side so the
    join is never a diagonal neck below the freeform width rule.
    """
    edge = side * 0.5 * cfg.design_lx
    inner = edge - side * cfg.port_pad_depth_um
    half = 0.5 * cfg.wg_width + cfg.port_pad_margin_um + cfg.drc_freeform_um
    return [min(edge, inner), max(edge, inner), y - half, y + half]


def _fill_density(cfg: AcceleratorConfig, density: np.ndarray, box: list[float]) -> None:
    """Set the raw density in ``box`` to 1, on the pixel centres the build grid uses."""
    x0, x1, y0, y1 = box
    i0 = int(np.ceil((x0 + cfg.design_lx / 2.0) / cfg.dl_opt - 0.5))
    i1 = int(np.floor((x1 + cfg.design_lx / 2.0) / cfg.dl_opt - 0.5))
    j0 = int(np.ceil((y0 + cfg.design_ly / 2.0) / cfg.dl_opt - 0.5))
    j1 = int(np.floor((y1 + cfg.design_ly / 2.0) / cfg.dl_opt - 0.5))
    window = density[max(i0, 0):i1 + 1, max(j0, 0):j1 + 1]
    window[...] = np.maximum(window, 1.0)


def _pad_fuses(
    cfg: AcceleratorConfig, density: np.ndarray, box: list[float], tolerance_um: float
) -> bool:
    """Whether the pattern already has material within ``tolerance_um`` of the pad box.

    A pad is a repair of the mask, not new material: it closes a step the threshold cut,
    so the pattern has to reach the box. A pad with no material in reach would be a
    floating island in front of the port, and the build must fail that port instead.
    """
    x0 = min(box[0], box[1]) - tolerance_um
    x1 = max(box[0], box[1]) + tolerance_um
    y0 = box[2] - tolerance_um
    y1 = box[3] + tolerance_um
    i0 = max(int(np.ceil((x0 + cfg.design_lx / 2.0) / cfg.dl_opt - 0.5)), 0)
    i1 = min(int(np.floor((x1 + cfg.design_lx / 2.0) / cfg.dl_opt - 0.5)), cfg.nx - 1)
    j0 = max(int(np.ceil((y0 + cfg.design_ly / 2.0) / cfg.dl_opt - 0.5)), 0)
    j1 = min(int(np.floor((y1 + cfg.design_ly / 2.0) / cfg.dl_opt - 0.5)), cfg.ny - 1)
    if i0 > i1 or j0 > j1:
        return False
    return bool((density[i0 : i1 + 1, j0 : j1 + 1] >= 0.5).any())


def port_pad_repair(
    cfg: AcceleratorConfig, density: np.ndarray, max_extension_um: float
) -> tuple[np.ndarray, dict[str, list[float]]]:
    """Raw density with a pad in front of every port the projected pattern misses.

    The ingest of a solved core can stop short of a port: the step-43 core's IN_0 mouth
    ends 0.26 um below its port band at the boundary and OUT_1 0.18 um below, so no access
    stub can join them and the build fails a floating port. A pad (``port_pad``) fills
    that step and the port then lands on it. The pattern also tapers diagonally into the
    port, and the pad alone left a 114.5 nm neck at the pad's corner that fails the
    freeform rule (it passes at 0.2520 um with the taper band).

    A pad only repairs a mouth the pattern already reaches (``_pad_fuses``, within one
    minimum feature): a pad with no material in reach would be a floating island, and the
    build fails that port in ``blocks._stub_landing`` instead. Only the density changes;
    an ingested core's S-matrix, and so its MVM, is untouched. Every pad is named in the
    core report, the layout manifest and the CLI summary (``port_pad_warnings``).
    """
    density = np.array(density, dtype=float, copy=True)
    patches: dict[str, list[float]] = {}
    limit = float(max_extension_um)
    # The closing in density_to_polygons bridges a sub-feature gap, so a pad may sit its
    # margin, one grid pixel and one minimum feature off the mouth and still fuse with it.
    fuse_um = cfg.port_pad_margin_um + cfg.drc_freeform_um + cfg.dl_opt
    for _ in range(cfg.N):
        islands = [
            gdstk.Polygon(points) for points in polygons.density_to_polygons(density, cfg)
        ]
        missing: list[tuple[str, float, float]] = []
        for index in range(cfg.N):
            y = cfg.port_y(index)
            for side, stem in ((-1.0, "IN"), (1.0, "OUT")):
                name = f"{stem}_{index}"
                if name in patches:
                    continue
                if not blocks.port_joins(cfg, islands, y, side, name, limit):
                    missing.append((name, y, side))
        if not missing:
            break
        padded = False
        for name, y, side in missing:
            box = port_pad(cfg, y, side)
            if not _pad_fuses(cfg, density, box, fuse_um):
                continue
            patches[name] = [float(value) for value in box]
            _fill_density(cfg, density, box)
            padded = True
        if not padded:
            break
    return density, patches


def port_pad_warnings(
    cfg: AcceleratorConfig,
    core,
    patches: dict[str, list[float]],
    max_extension_um: float,
) -> list[str]:
    """What the core report must say about the pads the build applied.

    A pad only exists where the projected pattern did not reach the port within
    ``max_extension_um``. On the analytic surrogate that is the fill's own noise and
    nothing is reported. On an ingested EM-solved core it is the threshold cutting a
    sub-micron step off a taper the solve had: the build repairs the mask and says so,
    because the built geometry then differs from the solved design at that port while the
    core's S-matrix, and so its MVM, stay the solve's. The build reports the list as
    ``drc_core["warnings"]``, the layout manifest's ``warnings`` and the CLI summary, so
    a padded ingested core is visible without opening ``drc_core.json``.
    """
    if core.backend == "analytic":
        return []
    return [
        f"port {name} found no island within {max_extension_um:.1f} um, so the build "
        f"padded the projected mask {cfg.port_pad_depth_um:.2f} um into the design region "
        f"(x {box[0]:+.2f}..{box[1]:+.2f}, y {box[2]:+.2f}..{box[3]:+.2f}); the built "
        "geometry differs from the solved design at this port, and the S-matrix and MVM "
        "are the core's solve, which has no pad"
        for name, box in sorted(patches.items())
    ]


def ingest_core(
    cfg: AcceleratorConfig, core_path: str | Path | None
) -> core_module.CoreModel:
    """Load the ``--core`` file, or build the analytic core when none is given."""
    if core_path is None:
        core = core_module.build_core(cfg)
    else:
        try:
            core = core_module.CoreModel.from_npz(core_path)
        except FileNotFoundError as exc:
            raise CoreIngestError(f"core file not found: {core_path}") from exc
        except Exception as exc:  # malformed npz: bad zip, wrong keys, bad shapes, ...
            raise CoreIngestError(f"cannot read core {core_path}: not a valid npz") from exc
    if core.density is None:
        if core.backend != "analytic":
            raise CoreDensityError(
                f"ingested core {core_path} has no density map: an S-matrix alone cannot "
                "build the layout for a non-analytic core, and the analytic surrogate is "
                "not a substitute for the real geometry. Re-export the core with its "
                "density (CoreModel.save stores it) or run the analytic build."
            )
        core.density = core_module.surrogate_density(cfg)
    if core.density.shape != (cfg.nx, cfg.ny):
        density_x, density_y = core.density.shape
        raise CoreDesignRegionError(
            f"ingested core {core_path} holds a {density_x} x {density_y} density map, but "
            f"this configuration's design region is {cfg.design_lx:g} x {cfg.design_ly:g} um "
            f"on a {cfg.dl_opt:g} um pixel grid ({cfg.nx} x {cfg.ny}); the core was solved "
            "on a different design region, so its ports would not land on this pattern. "
            "Re-export the core for this design region, or pass --set design_lx=... "
            "--set design_ly=... --set dl_opt=... to match the core."
        )
    if core.design_lx is not None and core.design_ly is not None and core.dl_opt is not None:
        solved_region = (core.design_lx, core.design_ly, core.dl_opt)
        this_region = (cfg.design_lx, cfg.design_ly, cfg.dl_opt)
        if not np.allclose(solved_region, this_region, rtol=1e-9, atol=0.0):
            raise CoreDesignRegionError(
                f"ingested core {core_path} was solved on a {core.design_lx:g} x "
                f"{core.design_ly:g} um design region on a {core.dl_opt:g} um pixel grid, "
                f"but this configuration's design region is {cfg.design_lx:g} x "
                f"{cfg.design_ly:g} um on a {cfg.dl_opt:g} um pixel grid; the density maps "
                "have the same shape but cover different areas, so the core's ports would "
                "not land on this pattern. Re-export the core for this design region, or "
                "pass --set design_lx=... --set design_ly=... --set dl_opt=... to match the core."
            )
    if core.K != cfg.K or core.freqs_hz.shape != (core.K,):
        wavelengths = ", ".join(f"{w * 1e3:g} nm" for w in cfg.wavelengths_um)
        raise CoreCombError(
            f"ingested core {core_path} holds {core.K} comb lines on "
            f"{core.freqs_hz.shape[0]} frequencies, but this configuration solves "
            f"{cfg.K} lines ({wavelengths}); the core's S-matrix rows would be "
            "relabelled onto this config's lines, which is not the solve it came from. "
            "Re-export the core for these wavelengths, or pass "
            "--set wavelengths_um=[...] to match the core."
        )
    if core_path is not None:
        if not weights_match_target(core.weights, cfg):
            raise CoreTargetError(
                f"ingested core {core_path} holds target weights that do not match "
                f"this configuration's target matrices (target_mode={cfg.target_mode!r}); "
                "re-export the core for these targets, or use --set target_mode=random "
                "to build the old seed-driven target."
            )
    return core


def port_pad_count(cfg: AcceleratorConfig, core_path: str | Path) -> int:
    """How many ports the build would pad on an ingested core, without building it.

    ``pta metrics --core`` uses this so its printed count is the same number
    ``pta all --core`` records from the layout stage for the same core.
    """
    core = ingest_core(cfg, core_path)
    landing_limit = blocks.stub_landing_limit(cfg, core)
    return len(port_pad_repair(cfg, core.density, landing_limit)[1])


def run_pipeline(
    cfg: AcceleratorConfig,
    inputs: np.ndarray | None = None,
    core_path: str | Path | None = None,
    run_drc: bool = True,
    process: Process | None = None,
) -> PipelineResult:
    """Run every stage and write the portal-ready artifacts into ``cfg.artifacts_dir``.

    ``process`` is the process card the variation margin reads; ``None`` lets the report find
    the repo's own, so a caller that has no opinion gets the shipped assumptions.
    """
    pdk.install(cfg)
    artifacts: dict[str, Path] = {}

    # -- 1. core model -----------------------------------------------------
    core = ingest_core(cfg, core_path)
    artifacts["core_npz"] = core.save(cfg.path("core_npz"))
    landing_limit = blocks.stub_landing_limit(cfg, core)
    density, port_pads = port_pad_repair(cfg, core.density, landing_limit)
    core_report = port_pad_warnings(cfg, core, port_pads, landing_limit)
    polygons_um = polygons.density_to_polygons(density, cfg)
    if not polygons_um:
        raise RuntimeError("the freeform density map produced no polygons")

    # ``ingest_core`` already refused a core on another comb, so its own lines stand.
    freqs_hz = core.freqs_hz
    inputs = default_inputs(cfg) if inputs is None else np.asarray(inputs, dtype=float)

    # -- 2. standalone core GDS + DRC --------------------------------------
    core_repair: dict[str, Any] = {}
    core_component, core_landings = blocks.freeform_core(
        cfg, core, polygons_um, freqs_hz, repair_report=core_repair
    )
    artifacts["core_gds"] = layout.export_gds(core_component, cfg.path("core_gds"))
    drc_core = (
        drc.check_gds(
            artifacts["core_gds"],
            cfg,
            rules="freeform",
            min_width=cfg.drc_freeform_um,
            min_gap=cfg.drc_freeform_um,
            width_method="erosion",
        )
        if run_drc
        else _skipped_drc("core")
    )

    # -- 3. LO splitter component -----------------------------------------
    splitter = blocks.lo_splitter(cfg, "LO_MMI_SPLITTER", cfg.N, freqs_hz)
    artifacts["lo_gds"] = layout.export_gds(splitter, cfg.path("lo_gds"))

    # -- 4. full chip ------------------------------------------------------
    layout_result = layout.build_chip(cfg, core, polygons_um, freqs_hz, warnings=core_report)
    artifacts["chip_gds"] = layout.export_gds(layout_result.component, cfg.path("chip_gds"))
    drc_chip = (
        drc.check_gds(
            artifacts["chip_gds"],
            cfg,
            rules="waveguide",
            exclude_freeform=True,
            expected_components=_expected_nets(cfg, artifacts["chip_gds"]),
            declared_joints=layout_result.declared_joints(),
        )
        if run_drc
        else _skipped_drc("chip")
    )

    drc_core["stub_landing_um"] = core_landings
    drc_core["port_pads"] = port_pads
    drc_core["stub_landing_limit_um"] = landing_limit
    drc_core["warnings"] = list(layout_result.warnings)
    if core_repair.get("disks_added") or core_repair.get("residuals_trimmed"):
        drc_core["mask_repair"] = dict(core_repair)

    layout_payload = layout_result.manifest()
    layout_payload["drc"] = drc_chip
    layout_payload["inputs"] = inputs.tolist()
    layout_payload["core_backend"] = core.backend
    layout_payload["model_status"] = _model_status(layout_result)
    artifacts["layout"] = layout.save_manifest(layout_payload, cfg.path("layout"))
    artifacts["drc_core"] = layout.save_manifest(drc_core, cfg.path("drc_core"))
    artifacts["drc_chip"] = layout.save_manifest(drc_chip, cfg.path("drc_chip"))

    # -- 4b. electrical DRC and LVS ----------------------------------------
    # The chip's optical layers are measured above; this deck is the current-carrying one.
    # It reads the GDS and the manifest just written, so both reports describe this drawing
    # rather than a copy from an earlier run. A failure is recorded, not raised: a pad short
    # is exactly what the deck exists to name, and the run has to finish to report it.
    electrical = deck.run(cfg)
    artifacts["deck_drc"] = electrical.drc_path
    artifacts["deck_lvs"] = electrical.lvs_path

    # -- 4c. submission tables ---------------------------------------------
    # The layer map and the device list are derived from the same GDS and manifest, so they
    # describe this drawing. The checks ride along: a layer no one mapped, or two instances
    # under one name, is reported here rather than by the fab.
    submission = submission_module.run(cfg)
    artifacts.update(submission.paths)

    # -- 4d. die frame ------------------------------------------------------
    # The frame is drawn around the design's own bounds, so it follows the floorplan and
    # the report says whether the die fits a shuttle's field. A frame that does not fit is
    # exactly what this step exists to report, so the run goes on.
    framed = frame_module.run(cfg)
    artifacts["frame_gds"] = framed.gds_path
    artifacts["frame"] = framed.report_path

    # -- 4e. optical test structures ----------------------------------------
    # The ring, cutback, kerf and mark block goes beside the die the frame just drew, so the
    # fit check is against this build's die and not a guessed one. A block that does not fit
    # the field is what the report exists to say, so the run goes on.
    tested = teststruct_module.run(cfg)
    artifacts["test_gds"] = tested.gds_path
    artifacts["test_structures"] = tested.report_path

    # -- 4e2. bench carrier fan-out -----------------------------------------
    # The pad map and test points are read from the manifest just written, so the drawing
    # follows this build's terminals and not a memory of the golden layout. A failed
    # check is recorded in the report, not raised: the run goes on to the circuit solve.
    fanout = bench_module.run(cfg)
    artifacts["bench_gds"] = fanout.gds_path
    artifacts["bench_svg"] = cfg.path("bench_svg")
    artifacts["bench_carrier"] = fanout.report_path

    # -- 4f. cell library ---------------------------------------------------
    # Every device is held to the cell the library card names, so a device drawn at another
    # size or on another layer is reported against the library rather than found by the fab.
    library = cells_module.run(cfg)
    artifacts["pdk"] = library.report_path

    # -- 5. circuit solve --------------------------------------------------
    smatrix = layout_result.component.s_matrix(freqs_hz, show_progress=False)
    artifacts["chip_npz"] = io.save_smatrix(
        cfg.path("chip_npz"),
        smatrix,
        freqs_hz,
        meta={
            "chip": layout_result.component.name,
            "core_backend": core.backend,
            "ports": list(smatrix.ports),
            "N": cfg.N,
            "K": cfg.K,
        },
    )

    # -- 5b. EM block status ------------------------------------------------
    # The labels in the manifest are held to the S-matrices they came from, so a block that
    # claims a solve with no extraction behind it is reported instead of read as sign-off.
    # It runs after the chip solve because the chip's meta is one of the things it checks.
    evidence = em_blocks_module.run(cfg)
    artifacts["em_blocks"] = evidence.report_path

    # -- 5c. EM solve plan --------------------------------------------------
    # The evidence report says how much is still a model; this orders the work, so the
    # "0 of 4" line has a first step instead of only a gap. It reads that report, so the
    # plan and the labels cannot disagree.
    planned = em_plan_module.run(cfg)
    artifacts["em_plan"] = planned.report_path

    # -- 6. verification and system model ----------------------------------
    verification = verify.verify_mvm(smatrix, cfg, core, inputs)
    verification["core_backend"] = core.backend
    artifacts["verify"] = layout.save_manifest(verification, cfg.path("verify"))

    system = metrics.evaluate(cfg, port_pads=len(port_pads), process=process)
    system["verification"] = {
        "worst_relative_error": verification["worst_relative_error"],
        "passes": verification["passes"],
    }
    system["drc"] = {"core": drc_core["passes"], "chip": drc_chip["passes"]}
    system["deck"] = {
        "drc": electrical.drc["passes"],
        "lvs": electrical.lvs["passes"],
        "defects": electrical.drc["count"] + electrical.lvs["count"],
        "status": electrical.drc["status"],
    }
    system["submission"] = {
        "passes": submission.report["passes"],
        "failures": [check["check"] for check in submission.report["failures"]],
        **submission.report["counts"],
    }
    artifacts["metrics"] = layout.save_manifest(system, cfg.path("metrics"))

    # -- 6b. throughput options --------------------------------------------
    # metrics.json says what this build gives; the card says what the next TOPS cost
    # and what they cost in power and die. It reads the payload just computed, so the
    # baseline row is this build and not a copy of it.
    scale = throughput_module.run(cfg, metrics=system)
    artifacts["scaling"] = scale.report_path

    # -- 6c. stage-2 module/card plan --------------------------------------
    # Not a board: this counts the driver, TIA, converter, clock and heater channels,
    # checks the pad count against the manifest just written and compares host memory
    # with local DRAM. The card holds the assumptions; the report is tied to the model.
    module_plan = module_card_module.run(
        cfg, manifest_path=artifacts["layout"], metrics=system
    )
    artifacts["module_card"] = module_plan.report_path

    # -- 6d. stage-3 laser tile and fibre feedthrough ----------------------
    # Reads the tile card, the manifest's optical ports and the cpo link budget,
    # then writes the tile and feedthrough plan into the portal bundle.
    tile_plan = laser_tile_module.run(
        cfg, manifest_path=artifacts["layout"], metrics=system
    )
    artifacts["laser_tile"] = tile_plan.report_path

    # -- 6e. stage-3 package assembly drawing -------------------------------
    # Draws the local tile, feedthrough, fibre routes and package border around the
    # manifest's chip bounds and optical ports, and checks what it drew.
    package = laser_package_module.run(cfg, manifest_path=artifacts["layout"])
    artifacts["laser_package_gds"] = package.gds_path
    artifacts["laser_package_svg"] = package.svg_path
    artifacts["laser_package"] = package.report_path

    # -- 6f. larger accelerator plan -----------------------------------------
    # Plans the next scale (16 lanes, 8 lines, 40 GBd) with an HBM-class memory
    # interface, on-chip LO distribution and tighter thermal control.
    larger_plan = larger_accelerator_module.run(cfg)
    artifacts["larger_accelerator"] = larger_plan.report_path

    # -- 6g. larger accelerator bank layout ---------------------------------
    # Places the 16-lane bank and the on-chip 1x16 LO splitter fan-out with real
    # model cells, then checks the drawn GDS against the plan report.
    larger_layout = larger_layout_module.run(cfg)
    artifacts["larger_layout_gds"] = larger_layout.gds_path
    artifacts["larger_layout_svg"] = larger_layout.svg_path
    artifacts["larger_layout"] = larger_layout.report_path

    # -- 7. Tidy3D hand-off ------------------------------------------------
    artifacts["t3d_design"] = t3d.write_design_spec(cfg, core.weights, cfg.path("t3d_design"))
    verify_specs = t3d.write_verification_specs(cfg, artifacts["core_gds"], Path(cfg.artifacts_dir) / "tidy3d")
    for index, path in enumerate(verify_specs):
        artifacts[f"t3d_verify_in{index}"] = path
    artifacts["t3d_validate"] = t3d.write_straight_validation_spec(
        cfg, Path(cfg.artifacts_dir) / "tidy3d" / "tidy3d_validate_straight.json"
    )

    return PipelineResult(
        cfg=cfg,
        core=core,
        layout_result=layout_result,
        smatrix=smatrix,
        verification=verification,
        metrics=system,
        drc_core=drc_core,
        drc_chip=drc_chip,
        artifacts=artifacts,
    )


def _expected_nets(cfg: AcceleratorConfig, chip_gds: Path) -> dict[str, int]:
    """Connectivity expectation for every drawn cell.

    Every cell on the chip is one connected net except the mux (bus + K rings + K drops)
    and the hybrid (two independent arms). The freeform core is a density map of many
    islands, not a net, so it is excluded from the connectivity rule.
    """
    expected = {name: 1 for name in drc.cell_names(chip_gds, cfg.layer("sin_core"))}
    expected.pop("FREEFORM_CORE", None)
    for index in range(cfg.N):
        expected[f"WDM_MUX_L{index}"] = 2 * cfg.K + 1
        expected[f"HOMODYNE_HYBRID_L{index}"] = 2
    return expected


def _skipped_drc(name: str) -> dict[str, Any]:
    return {"file": name, "passes": None, "skipped": True, "layers": {}}


def _model_status(layout_result: layout.LayoutResult) -> dict[str, str]:
    status: dict[str, str] = {}
    for block in layout_result.blocks:
        status.setdefault(block["kind"], block["status"])
    return status
