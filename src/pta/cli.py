"""Command line interface: ``pta design | layout | verify | metrics | bundle | all``."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

from . import config as config_module


class CliInputError(ValueError):
    """A CLI-supplied config file, override, or inputs file is missing or invalid."""


def _parse_overrides(values: Sequence[str] | None) -> dict[str, Any]:
    known = {item.name for item in fields(config_module.AcceleratorConfig)}
    overrides: dict[str, Any] = {}
    for item in values or ():
        key, separator, raw = item.partition("=")
        if not separator:
            raise CliInputError(f"--set expects key=value, got {item!r}")
        key = key.strip()
        if key not in known:
            raise CliInputError(f"--set {item}: unknown configuration key {key!r}")
        try:
            overrides[key] = yaml.safe_load(raw.strip())
        except yaml.YAMLError as exc:
            raise CliInputError(f"--set value {item!r} is not valid YAML") from exc
    return overrides


def _load_config(path: str | None, overrides: dict[str, Any]) -> config_module.AcceleratorConfig:
    """Load the configuration, turning user-input failures into a CLI error."""
    source = path or "default configuration"
    try:
        config = config_module.load_config(path)
    except FileNotFoundError as exc:
        raise CliInputError(str(exc)) from exc
    except yaml.YAMLError as exc:
        raise CliInputError(f"cannot read config {source}: not valid YAML") from exc
    except OSError as exc:  # directory, permission denied, unreadable file, ...
        raise CliInputError(f"cannot read config {source}: not a readable file") from exc
    except (TypeError, ValueError) as exc:
        raise CliInputError(f"invalid config {source}: {exc}") from exc

    if not overrides:
        return config

    base = config
    for key, value in overrides.items():
        try:
            config = config.with_overrides(**{key: value})
        except (TypeError, ValueError) as exc:
            raise CliInputError(f"--set {key}={value}: {exc}") from exc

    try:
        config.validate()
    except (TypeError, ValueError) as exc:
        # Name a single bad override when there is one; cross-field failures that need the
        # whole set are reported against every override instead of blaming the first.
        for key, value in overrides.items():
            try:
                base.with_overrides(**{key: value}).validate()
            except (TypeError, ValueError):
                raise CliInputError(f"--set {key}={value}: {exc}") from exc
        joined = ", ".join(f"--set {key}={value}" for key, value in overrides.items())
        raise CliInputError(f"{joined}: {exc}") from exc
    return config


def _load_inputs(path: str | None, cfg: config_module.AcceleratorConfig) -> np.ndarray | None:
    if path is None:
        return None
    try:
        data = np.load(path, allow_pickle=False)
        key = "inputs" if "inputs" in data else next(iter(data.files))
        inputs = np.asarray(data[key], dtype=float)
    except FileNotFoundError as exc:
        raise CliInputError(f"inputs file not found: {path}") from exc
    except Exception as exc:  # malformed npz: bad zip, no arrays, non-numeric data, ...
        raise CliInputError(f"cannot read inputs {path}: not a valid npz") from exc
    if inputs.shape != (cfg.N, cfg.K):
        raise CliInputError(f"inputs must have shape {(cfg.N, cfg.K)}, got {inputs.shape}")
    return inputs


def _print_summary(result) -> None:
    summary = result.summary()
    m = result.metrics
    print("")
    print(f"  chip            {summary['chip_size_mm'][0]:.3f} x {summary['chip_size_mm'][1]:.3f} mm")
    print(f"  blocks/ports    {summary['blocks']} / {summary['ports']}")
    print(f"  DRC core/chip   {summary['drc_core_passes']} / {summary['drc_chip_passes']}")
    deck_report = (result.metrics.get("deck") or {})
    if deck_report:
        print(
            f"  DRC/LVS deck    {deck_report['drc']} / {deck_report['lvs']}"
            f"  ({deck_report['defects']} finding(s), deck status {deck_report['status']})"
        )
    submission_report = result.metrics.get("submission") or {}
    if submission_report:
        print(
            f"  submission      {submission_report['passes']}"
            f"  ({submission_report['devices']} device(s),"
            f" {submission_report['layers_drawn']} layer(s) named,"
            f" {len(submission_report['failures'])} failed check(s))"
        )
    core_report = result.drc_core.get("warnings", [])
    if core_report:
        print(f"  port pads       {len(core_report)} on the ingested core")
        for line in core_report:
            print(f"                  {line}")
    print(f"  signed MVM      {summary['mvm_worst_relative_error']*100:.2f} % worst relative error")
    print(
        f"  throughput      {m['tops']:.1f} TOPS at {m['baud_ghz']:.0f} GBd"
        "  (model output at the assumed rate, not a measurement)"
    )
    print(f"  efficiency      {m['tops_per_w']:.2f} TOPS/W  ({m['energy_per_mac_fj']:.1f} fJ/MAC)")
    print(f"  receiver        {m['snr_db']:.1f} dB SNR, {m['enob_bits']:.2f} bits ENOB")
    margin = m.get("variation")
    if margin:
        print(
            f"  variation       {margin['detuning']['rss_sigma_nm']:.2f} nm 1-sigma, trim p99"
            f" {margin['tuning']['p99_mw']:.2f} mW, tuned yield"
            f" {margin['yield']['post_tuning']:.3f}"
        )
        print(f"                  card {margin['assumptions']['source']}")
    print("")
    for line in result.verification["lines"]:
        print(
            f"  {line['wavelength_nm']:.0f} nm | error {line['relative_error']*100:5.2f} % | "
            f"measured {np.array2string(np.asarray(line['measured']), precision=3)}"
        )
    print("")
    for name, path in result.artifacts.items():
        print(f"  {name:16s} {path}")


def _warn_stale_veriloga(directory: Path) -> None:
    """Warn about compiled modules that no longer match their sources.

    An ``.osdi`` carries no provenance, so a binary built from older text looks exactly like
    a current one. The warning never fails the run: the sources are the deliverable and were
    just written, and the binaries are optional.
    """
    from . import veriloga as veriloga_module

    stale = veriloga_module.stale_builds(directory)
    if not stale:
        return
    print(
        f"pta: warning: {len(stale)} compiled module(s) do not match their sources:",
        file=sys.stderr,
    )
    for problem in stale:
        print(f"  {problem}", file=sys.stderr)


def _common_parser() -> argparse.ArgumentParser:
    """Options accepted both before and after the subcommand.

    Defaults are suppressed so that a value given before the subcommand is not clobbered by
    the subparser's default.
    """
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=str, default=argparse.SUPPRESS, help="YAML configuration file")
    common.add_argument(
        "--set",
        action="append",
        default=argparse.SUPPRESS,
        metavar="KEY=VALUE",
        help="override a configuration entry (repeatable)",
    )
    common.add_argument("--out", type=str, default=argparse.SUPPRESS, help="artifacts directory")
    common.add_argument("--inputs", type=str, default=argparse.SUPPRESS, help="npz with an (N, K) input vector")
    common.add_argument(
        "--core",
        type=str,
        default=argparse.SUPPRESS,
        help="npz with a Tidy3D core S-matrix and its density map (required to build the layout)",
    )
    common.add_argument("--seed", type=int, default=argparse.SUPPRESS, help="override the configuration seed")
    common.add_argument("--no-drc", action="store_true", default=argparse.SUPPRESS, help="skip the polygon DRC")
    return common


def _add_process_option(parser: argparse.ArgumentParser) -> None:
    """``--process``: every command that writes a ``variation`` block takes the same card.

    That is every command that runs the pipeline -- ``design``, ``layout``, ``verify``,
    ``metrics`` and ``all`` -- because each of them writes its own ``metrics.json``. The card
    reaches only that block: it never moves geometry, DRC or the circuit solve, which is what
    the help string below says rather than leaving the flag looking like a layout knob.
    """
    parser.add_argument(
        "--process",
        type=str,
        metavar="PATH",
        help=(
            "process card for the metrics.json variation margin; no effect on the geometry "
            "(default: configs/process.yaml at the repository root, whatever the working "
            "directory is)"
        ),
    )


def main(argv: Sequence[str] | None = None) -> int:
    common = _common_parser()
    parser = argparse.ArgumentParser(
        prog="pta",
        description="Coherent frequency-comb photonic tensor accelerator: design, layout, verify, bundle.",
        parents=[common],
    )

    subparsers = parser.add_subparsers(dest="command", required=True)
    all_parser = subparsers.add_parser(
        "all", help="run every stage and build the portal bundle", parents=[common]
    )
    _add_process_option(all_parser)
    # These three run the whole pipeline, ``metrics.json`` included, so they take the card too.
    for name, help_text in (
        ("design", "freeform core model and Tidy3D hand-off"),
        ("layout", "assemble the chip, run DRC and export GDSII"),
        ("verify", "circuit-level signed MVM verification"),
    ):
        _add_process_option(subparsers.add_parser(name, help=help_text, parents=[common]))
    metrics_parser = subparsers.add_parser("metrics", help="TOPS/W, SNR and ENOB", parents=[common])
    metrics_parser.add_argument("--pareto", action="store_true", help="also run the design sweep")
    _add_process_option(metrics_parser)
    bundle_parser = subparsers.add_parser(
        "bundle", help="package existing artifacts for the portals", parents=[common]
    )
    bundle_parser.add_argument(
        "--touchstone",
        action="store_true",
        help="also export the Touchstone files from the existing chip S-matrix and bundle them",
    )
    bundle_parser.add_argument(
        "--veriloga",
        action="store_true",
        help="also write the Verilog-A sources and bundle them with their provenance",
    )
    subparsers.add_parser(
        "touchstone",
        help="write one Touchstone S-parameter file per comb line for an external simulator",
        parents=[common],
    )
    veriloga_parser = subparsers.add_parser(
        "veriloga",
        help="write Verilog-A modules for the chip network, the hybrid and the MZM",
        parents=[common],
    )
    veriloga_parser.add_argument(
        "--compile",
        action="store_true",
        help="compile each module with openvaf and record the source hash beside it",
    )
    veriloga_parser.add_argument(
        "--openvaf",
        default=None,
        help="openvaf executable to use (default: $OPENVAF, then PATH)",
    )
    import_parser = subparsers.add_parser(
        "import-em",
        help="assemble a core S-matrix from Tidy3D density and verify monitors",
        parents=[common],
    )
    import_parser.add_argument(
        "--density",
        default=None,
        help="optimized density map (.npy, or .npz with a 'density' array)",
    )
    import_parser.add_argument(
        "--monitors",
        default=None,
        help="directory with verify_in<i>.npz monitor amplitudes, one per input port",
    )
    import_parser.add_argument(
        "--design-data",
        default=None,
        help="Tidy3D inverse-design SimulationData file carrying the optimized density",
    )
    import_parser.add_argument(
        "--verify-data",
        nargs="+",
        default=None,
        help="Tidy3D verify SimulationData files, one per input port, in input order",
    )
    import_parser.add_argument(
        "--structure-name",
        default=None,
        help="CustomMedium structure holding the density (if the design data has several)",
    )
    import_parser.add_argument(
        "--core-out",
        default=None,
        help="output core npz (default: artifacts/core_smatrix.npz)",
    )
    mux_parser = subparsers.add_parser(
        "import-mux",
        help="assemble a WDM mux S-matrix from Tidy3D monitor results",
        parents=[common],
    )
    mux_parser.add_argument(
        "--monitors",
        default=None,
        help="directory with mux_k<k>_in_drop.npz monitor amplitudes, one per ring",
    )
    mux_parser.add_argument(
        "--drop-data",
        nargs="+",
        default=None,
        help="Tidy3D SimulationData files, one per ring in ring order, drop-bus launch",
    )
    mux_parser.add_argument(
        "--bus-data",
        nargs="+",
        default=None,
        help="optional Tidy3D SimulationData files, one per ring, bus launch for the column check",
    )
    mux_parser.add_argument(
        "--mux-out",
        default=None,
        help="output mux npz (default: artifacts/mux_smatrix.npz)",
    )
    mux_parser.add_argument(
        "--backend",
        default="tidy3d",
        help="solver backend recorded in the mux npz (default: tidy3d)",
    )

    subparsers.add_parser(
        "host-interface",
        help="write the electrical contract the host die must provide, as JSON",
        parents=[common],
    )
    subparsers.add_parser(
        "cpo",
        help="write the co-packaged optical link to the host GPU chiplet, as JSON",
        parents=[common],
    )
    deck_parser = subparsers.add_parser(
        "deck",
        help="run the electrical DRC and LVS deck on the chip GDS",
        parents=[common],
    )
    deck_parser.add_argument(
        "--deck",
        default=None,
        help="deck file (default: configs/electrical_deck.yaml at the repository root)",
    )
    deck_parser.add_argument(
        "--gds", default=None, help="GDS to check (default: the chip GDS in the artifacts folder)"
    )
    deck_parser.add_argument(
        "--manifest",
        default=None,
        help="layout manifest with the declared nets (default: layout_manifest.json)",
    )
    foundry_parser = subparsers.add_parser(
        "foundry-mapping",
        help="validate a filled foundry PDK mapping template against the local cards",
        parents=[common],
    )
    foundry_parser.add_argument("path", help="filled foundry PDK mapping YAML file")
    foundry_parser.add_argument(
        "--map",
        default=None,
        help="local layer map (default: configs/layer_map.yaml at the repository root)",
    )
    foundry_parser.add_argument(
        "--deck",
        default=None,
        help="local electrical deck (default: configs/electrical_deck.yaml at the repository root)",
    )
    submission_parser = subparsers.add_parser(
        "submission",
        help="write the layer map and the device list a fab asks for, and check them",
        parents=[common],
    )
    submission_parser.add_argument(
        "--map",
        default=None,
        help="layer map (default: configs/layer_map.yaml at the repository root)",
    )
    submission_parser.add_argument(
        "--gds", default=None, help="GDS to describe (default: the chip GDS in the artifacts folder)"
    )
    submission_parser.add_argument(
        "--manifest",
        default=None,
        help="layout manifest with the devices (default: layout_manifest.json)",
    )
    frame_parser = subparsers.add_parser(
        "frame",
        help="draw the die frame (seal ring, die edge, fill) and check it",
        parents=[common],
    )
    frame_parser.add_argument(
        "--card",
        default=None,
        help="die frame card (default: configs/die_frame.yaml at the repository root)",
    )
    frame_parser.add_argument(
        "--gds", default=None, help="design GDS to frame (default: the chip GDS)"
    )
    test_parser = subparsers.add_parser(
        "test-structures",
        help="draw the optical test structures (rings, cutbacks, kerf, marks) and check them",
        parents=[common],
    )
    test_parser.add_argument(
        "--card",
        default=None,
        help="test structure card (default: configs/test_structures.yaml at the repository root)",
    )
    test_parser.add_argument(
        "--frame-report",
        default=None,
        help="frame report holding the die box (default: frame_report.json)",
    )
    test_parser.add_argument(
        "--map",
        default=None,
        help="layer map (default: configs/layer_map.yaml at the repository root)",
    )
    bench_parser = subparsers.add_parser(
        "bench-carrier",
        help="draw the bench carrier/probe-card fan-out for the 40 um pads and check it",
        parents=[common],
    )
    bench_parser.add_argument(
        "--card",
        default=None,
        help="bench carrier card (default: configs/bench_carrier.yaml at the repository root)",
    )
    bench_parser.add_argument(
        "--manifest",
        default=None,
        help="layout manifest with the drawn terminals (default: layout_manifest.json)",
    )
    pdk_parser = subparsers.add_parser(
        "pdk",
        help="check the chip's devices against the cell library",
        parents=[common],
    )
    pdk_parser.add_argument(
        "--card",
        default=None,
        help="cell library card (default: configs/pdk_cells.yaml at the repository root)",
    )
    pdk_parser.add_argument(
        "--map",
        default=None,
        help="layer map (default: configs/layer_map.yaml at the repository root)",
    )
    pdk_parser.add_argument(
        "--gds", default=None, help="GDS to check (default: the chip GDS in the artifacts folder)"
    )
    pdk_parser.add_argument(
        "--manifest",
        default=None,
        help="layout manifest with the devices (default: layout_manifest.json)",
    )
    em_parser = subparsers.add_parser(
        "em-blocks",
        help="check which block models came from an EM solve",
        parents=[common],
    )
    em_parser.add_argument(
        "--card",
        default=None,
        help="EM block card (default: configs/em_blocks.yaml at the repository root)",
    )
    em_parser.add_argument(
        "--manifest",
        default=None,
        help="layout manifest with the block statuses (default: layout_manifest.json)",
    )
    em_parser.add_argument(
        "--chip",
        default=None,
        help="chip S-matrix (default: chip_smatrix.npz in the artifacts folder)",
    )
    em_parser.add_argument(
        "--mux",
        default=None,
        help="mux S-matrix (default: mux_smatrix.npz in the artifacts folder)",
    )
    plan_parser = subparsers.add_parser(
        "em-plan",
        help="order the EM solves the build still needs",
        parents=[common],
    )
    plan_parser.add_argument(
        "--card",
        default=None,
        help="EM solve plan card (default: configs/em_solve_plan.yaml at the repository root)",
    )
    plan_parser.add_argument(
        "--manifest",
        default=None,
        help="layout manifest with the block ports (default: layout_manifest.json)",
    )
    plan_parser.add_argument(
        "--evidence",
        default=None,
        help="evidence report the plan is held to (default: em_block_report.json)",
    )
    g6_parser = subparsers.add_parser(
        "g6",
        help="score a core against the 2 %% MVM gate and surrogate agreement",
        parents=[common],
    )
    g6_parser.add_argument(
        "--surrogate",
        default=None,
        help="analytic surrogate core npz (default: built from the configuration)",
    )
    scale_parser = subparsers.add_parser(
        "throughput",
        help="evaluate the throughput options the card lists",
        parents=[common],
    )
    scale_parser.add_argument(
        "--card",
        default=None,
        help="throughput card (default: configs/throughput_options.yaml at the repository root)",
    )
    scale_parser.add_argument(
        "--metrics",
        default=None,
        help="build metrics the baseline is held to (default: metrics.json)",
    )
    scale_parser.add_argument(
        "--manifest",
        default=None,
        help="layout manifest the baseline die is held to (default: layout_manifest.json)",
    )
    module_parser = subparsers.add_parser(
        "module-card",
        help="plan the stage-2 module/card electronics and memory, and check them",
        parents=[common],
    )
    module_parser.add_argument(
        "--card",
        default=None,
        help="module/card card (default: configs/module_card.yaml at the repository root)",
    )
    module_parser.add_argument(
        "--manifest",
        default=None,
        help="layout manifest with the drawn terminals (default: layout_manifest.json)",
    )
    laser_parser = subparsers.add_parser(
        "laser-tile",
        help="plan the stage-3 in-package laser tile and fibre feedthrough, and check them",
        parents=[common],
    )
    laser_parser.add_argument(
        "--card",
        default=None,
        help="laser tile card (default: configs/laser_tile.yaml at the repository root)",
    )
    laser_parser.add_argument(
        "--manifest",
        default=None,
        help="layout manifest with the optical ports (default: layout_manifest.json)",
    )
    laser_package_parser = subparsers.add_parser(
        "laser-package",
        help="draw the stage-3 laser tile package layout and check it",
        parents=[common],
    )
    laser_package_parser.add_argument(
        "--card",
        default=None,
        help="laser package layout card (default: configs/laser_package.yaml)",
    )
    laser_package_parser.add_argument(
        "--tile-card",
        default=None,
        help="laser tile plan card (default: configs/laser_tile.yaml)",
    )
    laser_package_parser.add_argument(
        "--manifest",
        default=None,
        help="layout manifest with bounds and optical ports (default: layout_manifest.json)",
    )
    larger_parser = subparsers.add_parser(
        "larger-accelerator",
        help="plan the larger accelerator: HBM-class memory, on-chip LO, tighter thermal",
        parents=[common],
    )
    larger_parser.add_argument(
        "--card",
        default=None,
        help="larger accelerator card (default: configs/larger_accelerator.yaml)",
    )
    larger_layout_parser = subparsers.add_parser(
        "larger-layout",
        help="draw and check the larger 16-lane bank placement and on-chip LO fan-out",
        parents=[common],
    )
    larger_layout_parser.add_argument(
        "--card",
        default=None,
        help="larger bank layout card (default: configs/larger_layout.yaml)",
    )
    larger_layout_parser.add_argument(
        "--accelerator-card",
        default=None,
        help="larger accelerator plan card (default: configs/larger_accelerator.yaml)",
    )

    args = parser.parse_args(argv)
    try:
        overrides = _parse_overrides(getattr(args, "set", None))
    except CliInputError as exc:
        print(f"pta: error: {exc}", file=sys.stderr)
        return 1
    try:
        cfg = _load_config(getattr(args, "config", None), overrides)
    except CliInputError as exc:
        print(f"pta: error: {exc}", file=sys.stderr)
        return 1
    if getattr(args, "out", None):
        cfg = cfg.with_overrides(artifacts_dir=args.out)
    if getattr(args, "seed", None) is not None:
        cfg = cfg.with_overrides(seed=args.seed)

    if args.command == "import-mux":
        from . import em_import

        try:
            data_mode = bool(args.drop_data or args.bus_data)
            archive_mode = bool(args.monitors)
            if data_mode and archive_mode:
                raise em_import.EmImportError(
                    "use either --monitors or --drop-data/--bus-data, not both"
                )
            if data_mode:
                if not args.drop_data:
                    raise em_import.EmImportError(
                        "--drop-data is required when using SimulationData files"
                    )
                if len(args.drop_data) != cfg.K:
                    raise em_import.EmImportError(
                        f"expected {cfg.K} --drop-data files (one per ring), "
                        f"got {len(args.drop_data)}"
                    )
                if args.bus_data and len(args.bus_data) != cfg.K:
                    raise em_import.EmImportError(
                        f"expected {cfg.K} --bus-data files (one per ring), "
                        f"got {len(args.bus_data)}"
                    )
                drop_data = [
                    em_import.load_simulation_data(path, monitor_names=["other_right"])
                    for path in args.drop_data
                ]
                bus_data = (
                    [
                        em_import.load_simulation_data(path, monitor_names=["other_right"])
                        for path in args.bus_data
                    ]
                    if args.bus_data
                    else None
                )
                imported = em_import.import_mux_from_simulation_data(
                    cfg,
                    drop_data,
                    args.mux_out,
                    bus_data=bus_data,
                    backend=args.backend,
                )
            else:
                if not args.monitors:
                    raise em_import.EmImportError(
                        "--monitors is required unless --drop-data files are given"
                    )
                imported = em_import.import_mux(
                    cfg,
                    Path(args.monitors),
                    args.mux_out,
                    backend=args.backend,
                )
        except em_import.EmImportError as exc:
            print(f"pta: error: {exc}", file=sys.stderr)
            return 1
        worst = max(line["max_singular_value"] for line in imported.report["lines"])
        print(f"mux: {imported.path}")
        print(
            f"  backend {imported.model.backend} | {imported.model.K} lines | "
            f"ports {list(imported.model.ports)} | max singular {worst:.4f}"
        )
        print("  reciprocal | passive")
        return 0

    if args.command == "import-em":
        from . import em_import

        try:
            data_mode = bool(args.design_data or args.verify_data)
            archive_mode = bool(args.density or args.monitors)
            if data_mode and archive_mode:
                raise em_import.EmImportError(
                    "use either --density/--monitors or --design-data/--verify-data, not both"
                )
            if data_mode:
                if not args.design_data or not args.verify_data:
                    raise em_import.EmImportError(
                        "--design-data and --verify-data must be given together"
                    )
                if len(args.verify_data) != cfg.N:
                    raise em_import.EmImportError(
                        f"expected {cfg.N} --verify-data files (one per input), "
                        f"got {len(args.verify_data)}"
                    )
                design = em_import.load_simulation_data(args.design_data)
                verify = [
                    em_import.load_simulation_data(
                        path,
                        monitor_names=[f"out_{index}" for index in range(cfg.N)],
                    )
                    for path in args.verify_data
                ]
                imported = em_import.import_from_simulation_data(
                    cfg,
                    verify,
                    design,
                    args.core_out,
                    structure_name=args.structure_name,
                )
            else:
                if not args.density or not args.monitors:
                    raise em_import.EmImportError(
                        "--density and --monitors are required unless --design-data "
                        "and --verify-data are given"
                    )
                imported = em_import.import_core(
                    cfg, Path(args.density), Path(args.monitors), args.core_out
                )
        except em_import.EmImportError as exc:
            print(f"pta: error: {exc}", file=sys.stderr)
            return 1
        worst = max(line["max_singular_value"] for line in imported.report["lines"])
        print(f"core: {imported.path}")
        print(
            f"  backend {imported.core.backend} | {imported.core.N}x{imported.core.N} | "
            f"{imported.core.K} lines | max singular {worst:.4f}"
        )
        print(
            f"  density {imported.core.density.shape[0]}x{imported.core.density.shape[1]} "
            f"| reciprocal | passive"
        )
        return 0

    try:
        inputs = _load_inputs(getattr(args, "inputs", None), cfg)
    except CliInputError as exc:
        print(f"pta: error: {exc}", file=sys.stderr)
        return 1
    run_drc = not getattr(args, "no_drc", False)
    core_path = getattr(args, "core", None)
    if args.command == "g6":
        from . import g6 as g6_module

        path = Path(core_path) if core_path else cfg.path("core_npz")
        try:
            core = g6_module.load_core(path)
            surrogate = None
            if getattr(args, "surrogate", None):
                surrogate = g6_module.load_core(args.surrogate)
            report = g6_module.check_g6(
                core, cfg, inputs=inputs, surrogate=surrogate
            )
        except g6_module.G6Error as exc:
            print(f"pta: error: {exc}", file=sys.stderr)
            return 1
        print(f"  {path}")
        print(
            f"  backend {report['backend']} | EM-extracted "
            f"{'yes' if report['em_extracted'] else 'no'}"
        )
        print(
            f"  MVM error       {100 * report['mvm_worst_relative_error']:.2f} %"
            f" (limit {100 * report['mvm_limit']:.0f} %)"
            f" {'PASS' if report['mvm_passes'] else 'FAIL'}"
        )
        print(
            f"  phase agreement {1000 * report['phase_error_rad']:.1f} mrad"
            f" (limit {1000 * report['phase_limit_rad']:.0f} mrad)"
            f" {'PASS' if report['phase_passes'] else 'FAIL'}"
        )
        print(
            f"  amplitude agreement {report['amplitude_error_db']:.2f} dB"
            f" (limit {report['amplitude_limit_db']:.2f} dB)"
            f" {'PASS' if report['amplitude_passes'] else 'FAIL'}"
        )
        for line in report["lines"]:
            print(
                f"    {line['wavelength_nm']:.0f} nm | MVM "
                f"{100 * line['relative_error']:.2f} % | phase "
                f"{1000 * line['phase_error_rad']:.1f} mrad | amplitude "
                f"{line['amplitude_error_db']:.2f} dB"
            )
        print(f"  Gate G6 {'PASS' if report['passes'] else 'FAIL'}")
        return 0 if report["passes"] else 1

    # ``--out`` moves the whole run, portal bundle included, so a throwaway build
    # cannot overwrite the shipped ``dist`` bundle; without it both commands keep
    # that historical directory.
    out_dir = args.out if getattr(args, "out", None) else "dist"

    from . import bundle as bundle_module
    from . import layout as layout_module
    from . import metrics as metrics_module
    from . import pipeline as pipeline_module
    from . import variation as variation_module

    # The margin's assumptions are a file, so which file is part of the answer. Every command
    # that writes a ``variation`` block -- ``design``, ``layout``, ``verify``, ``metrics`` and
    # ``all``, which all run the pipeline -- takes the same card, so one cannot apply a card
    # another ignores: an explicit path must exist (a typo is an error, not a fallback), and the
    # default is the repo's card rather than whatever sits beside the current directory.
    process = None
    if args.command in ("design", "layout", "verify", "metrics", "all"):
        try:
            process = (
                variation_module.load_process(args.process)
                if getattr(args, "process", None)
                else variation_module.default_process()
            )
        except variation_module.ProcessError as exc:
            print(f"pta: error: {exc}", file=sys.stderr)
            return 1

    if args.command == "metrics":
        try:
            port_pads = 0 if core_path is None else pipeline_module.port_pad_count(cfg, core_path)
        except pipeline_module.CoreIngestError as exc:
            print(f"pta: error: {exc}", file=sys.stderr)
            return 1
        system = metrics_module.evaluate(cfg, port_pads=port_pads, process=process)
        path = layout_module.save_manifest(system, cfg.path("metrics"))
        # Print the same shape that goes to metrics.json, so the padded-port count is
        # visible from the command itself and not only in the file.
        # ``baud_ghz`` sits beside ``tops`` because the TOPS figure is ``2·N²·K·baud``: without
        # the rate in view a reader cannot tell an assumption from a result. The line under the
        # block says the same thing in words, since the JSON alone cannot carry a caveat.
        print(json.dumps({key: system[key] for key in ("tops", "baud_ghz", "tops_per_w", "energy_per_mac_fj", "snr_db", "enob_bits", "port_pads")}, indent=2))
        print(
            f"throughput: {system['tops']:.1f} TOPS at {system['baud_ghz']:.0f} GBd"
            " is a model output at the assumed rate, not a measurement"
        )
        print(f"written: {path}")
        # The margin sits beside the nominal point: a fab partner asks about the ring drift
        # before any of the electrical budgets, so it prints where the headline numbers do.
        margin = system.get("variation")
        if margin:
            detuning, tuning, life = margin["detuning"], margin["tuning"], margin["yield"]
            print(
                f"variation: {detuning['rss_sigma_nm']:.2f} nm 1-sigma detuning"
                f" ({detuning['rss_sigma_over_fwhm']:.0f} FWHM) | trim p99"
                f" {tuning['p99_mw']:.2f} mW of {tuning['budget_mw']:.2f} mW"
                f" | tuned yield {life['post_tuning']:.3f}"
            )
            print(f"  process card: {margin['assumptions']['source']}")
        if args.pareto:
            points = metrics_module.pareto_sweep(cfg)
            payload = {"points": points, "front": metrics_module.pareto_front(points)}
            pareto_path = layout_module.save_manifest(payload, cfg.path("metrics_pareto"))
            print(f"pareto points: {len(points)} -> {pareto_path}")
        return 0

    if args.command == "bundle":
        files = [cfg.path(name) for name in ("core_gds", "chip_gds", "lo_gds", "core_npz", "chip_npz",
                                             "layout", "drc_core", "drc_chip", "deck_drc",
                                             "deck_lvs", "submission", "device_list",
                                             "device_list_csv", "layer_map", "layer_map_csv",
                                             "frame_gds", "frame", "test_gds", "test_structures",
                                             "bench_gds", "bench_svg", "bench_carrier",
                                             "pdk", "em_blocks", "em_plan",
                                             "scaling", "module_card", "laser_tile",
                                             "laser_package_gds", "laser_package_svg",
                                             "laser_package", "larger_accelerator",
                                             "larger_layout_gds", "larger_layout_svg",
                                             "larger_layout",
                                             "verify", "metrics", "t3d_design")]
        files += sorted(Path(cfg.artifacts_dir).glob("tidy3d/*.json"))
        if args.touchstone:
            # The export re-reads chip_smatrix.npz, so bundling it solves nothing; do it here
            # rather than in ``pta all`` so the shipped bundle only carries what was asked for.
            from . import touchstone as touchstone_module

            try:
                exported = touchstone_module.export_chip(cfg.path("chip_npz"))
            except touchstone_module.TouchstoneError as exc:
                print(f"pta: error: {exc}", file=sys.stderr)
                return 1
            index = cfg.path("chip_npz").parent / touchstone_module.TOUCHSTONE_DIR / "touchstone_index.json"
            files += exported + [index]
            print(
                f"touchstone: {len(exported)} file(s) from {cfg.path('chip_npz')}"
                f" (optical amplitudes, R 1 placeholder)"
            )
        manifest_extra = None
        if args.veriloga:
            # Sources only, as with --touchstone: the export re-reads chip_smatrix.npz and
            # writes the four modules, and the manifest records what they came from. An
            # .osdi is one platform's openvaf build, so it never goes in the zip.
            from . import veriloga as veriloga_module

            try:
                modules = veriloga_module.export(cfg)
                manifest_extra = {"veriloga": veriloga_module.provenance(cfg)}
            except veriloga_module.VerilogAError as exc:
                print(f"pta: error: {exc}", file=sys.stderr)
                return 1
            files += modules
            print(
                f"veriloga: {len(modules)} source(s) from {cfg.path('chip_npz')}"
                f" (sources only, no .osdi)"
            )
            # The export rewrites the sources, which can leave an existing .osdi behind; the
            # same check as `pta veriloga` belongs here for that reason. Nothing changes in
            # what gets packed: the zip still carries the sources only.
            _warn_stale_veriloga(Path(modules[0]).parent)
        path = bundle_module.build_bundle(
            cfg, files, manifest_extra=manifest_extra, out_dir=out_dir
        )
        print(f"bundle: {path}")
        return 0

    if args.command == "touchstone":
        from . import touchstone as touchstone_module

        source = cfg.path("chip_npz")
        try:
            files = touchstone_module.export_chip(source)
        except touchstone_module.TouchstoneError as exc:
            print(f"pta: error: {exc}", file=sys.stderr)
            return 1
        for path in files:
            print(f"  {path}")
        print(
            f"\n  touchstone      {len(files)} file(s) from {source}"
            f" (optical amplitudes, R 1 placeholder)"
        )
        return 0

    if args.command == "veriloga":
        from . import veriloga as veriloga_module

        try:
            if args.compile:
                modules = veriloga_module.compile_modules(cfg, openvaf=args.openvaf)
            else:
                modules = veriloga_module.export(cfg)
        except veriloga_module.VerilogAError as exc:
            print(f"pta: error: {exc}", file=sys.stderr)
            return 1
        for path in modules:
            print(f"  {path}")
        print(
            f"\n  verilog-a       {len(modules)} file(s) from {cfg.path('chip_npz')}"
            f" (OSDI: compile with openvaf, load with pre_osdi in ngspice)"
        )
        _warn_stale_veriloga(Path(modules[0]).parent)
        return 0

    if args.command == "cpo":
        # Read back what was written, so the summary is the artifact and not a second
        # computation that could disagree with it.
        from . import cpo as cpo_module

        try:
            path = cpo_module.export(cfg)
        except cpo_module.CpoLinkError as exc:
            print(f"pta: error: {exc}", file=sys.stderr)
            return 1
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        counts = payload["counts"]
        budget = payload["budget"]
        receiver = payload["receiver"]
        print(f"  {path}")
        print(
            f"\n  cpo link        {counts['tx_lanes']} signal lanes, {counts['lo_lanes']} LO lanes,"
            f" {counts['rx_pairs']} PD pairs | {budget['one_way_loss_db']:.2f} dB one-way"
        )
        thermal = payload["thermal"]
        print(
            f"                  ENOB {receiver['enob_on_chip_bits']:.2f} ->"
            f" {receiver['enob_with_link_bits']:.2f} bits,"
            f" {payload['recovery']['laser_mw_per_line']:.2f} mW/line recovers it"
            f" | {len(payload['tbd'])} TBD"
        )
        # Both reaches, because the model's ceiling is not what a real heater gives. The
        # divisor is named so the derated figure can be re-derived from the two pi values.
        # Headroom is null at or below the nominal point -- there is no rise to cover -- and
        # JSON's null has no format spec, so it prints as n/a.
        assumed = "n/a" if thermal["headroom"] is None else f"{thermal['headroom']:.1f}x"
        derated = (
            "n/a" if thermal["headroom_derated"] is None else f"{thermal['headroom_derated']:.1f}x"
        )
        print(
            f"                  mux trim {thermal['reach_k']:.0f} K reach at"
            f" {thermal['operating_temperature_c']:.1f} C vs"
            f" {thermal['rise_over_nominal_k']:.1f} K rise ="
            f" {assumed} at pi/{thermal['heater_mw_per_pi_model']:g} mW;"
            f" {thermal['reach_k_derated']:.1f} K = {derated}"
            f" at pi/{thermal['heater_mw_per_pi_design']:g} mW"
            f" ({thermal['heater_efficiency_divisor']:.0f}x weaker, the derated case)"
        )
        return 0

    if args.command == "deck":
        from . import deck as deck_module

        try:
            result = deck_module.run(
                cfg,
                deck_path=args.deck,
                gds_path=args.gds,
                manifest_path=args.manifest,
            )
        except deck_module.DeckError as exc:
            print(f"pta: error: {exc}", file=sys.stderr)
            return 1
        print(f"  {result.drc_path}")
        print(f"  {result.lvs_path}")
        print("")
        print(f"  {deck_module.summarize(result.drc, result.lvs)}")
        # The defects themselves, because a count is not something a layout can be fixed
        # from. Two lines of context per defect: what it is, and where or which net.
        for defect in result.drc["defects"][:20]:
            where = defect.get("bbox_um") or defect.get("location_um") or ""
            print(
                f"    drc {defect['kind']:<6} {defect['layer']:<10}"
                f" {deck_module.describe(defect)} {where}"
            )
        for defect in result.lvs["defects"][:20]:
            print(f"    lvs {defect['kind']:<16} {deck_module.describe(defect)}")
        return 0

    if args.command == "foundry-mapping":
        from . import foundry_mapping as foundry_module

        try:
            report = foundry_module.validate_foundry_mapping(
                args.path,
                cfg=cfg,
                layer_map_path=args.map,
                deck_path=args.deck,
            )
        except foundry_module.FoundryMappingError as exc:
            print(
                f"pta: error: foundry PDK mapping failed validation "
                f"({len(exc.issues)} issue(s)):",
                file=sys.stderr,
            )
            for issue in exc.issues:
                print(f"  - {issue}", file=sys.stderr)
            return 1
        print(f"  {report['file']}")
        print(
            f"  PASS foundry mapping: {report['layers_checked']} layer(s), "
            f"{report['reserved_checked']} reserved layer(s), "
            f"{report['optical_rules_checked']} optical rule(s), "
            f"{report['electrical_rules_checked']} electrical rule(s), LVS checked"
        )
        return 0

    if args.command == "frame":
        from . import frame as frame_module

        try:
            framed = frame_module.run(cfg, card_path=args.card, gds_path=args.gds)
        except frame_module.FrameError as exc:
            print(f"pta: error: {exc}", file=sys.stderr)
            return 1
        print(f"  {framed.gds_path}")
        print(f"  {framed.report_path}")
        print("")
        print(f"  {frame_module.summarize(framed.report)}")
        # Every check, because a frame is six claims about the drawing just written.
        for check in framed.report["checks"]:
            mark = "ok  " if check["passes"] else "FAIL"
            print(f"    {mark} {check['check']:<10} {check['detail']}")
        return 0

    if args.command == "test-structures":
        from . import teststruct as teststruct_module

        try:
            tested = teststruct_module.run(
                cfg, card_path=args.card, frame_report=args.frame_report, map_path=args.map
            )
        except teststruct_module.TestStructureError as exc:
            print(f"pta: error: {exc}", file=sys.stderr)
            return 1
        print(f"  {tested.gds_path}")
        print(f"  {tested.report_path}")
        print("")
        print(f"  {teststruct_module.summarize(tested.report)}")
        # Every check, because each one is a claim about how the block will be read out.
        for check in tested.report["checks"]:
            mark = "ok  " if check["passes"] else "FAIL"
            print(f"    {mark} {check['check']:<10} {check['detail']}")
        return 0

    if args.command == "bench-carrier":
        from . import bench as bench_module

        try:
            result = bench_module.run(
                cfg, card_path=args.card, manifest_path=args.manifest
            )
        except bench_module.BenchCarrierError as exc:
            print(f"pta: error: {exc}", file=sys.stderr)
            return 1
        print(f"  {result.gds_path}")
        if result.report.get("preview_svg"):
            print(f"  {result.report['preview_svg']}")
        print(f"  {result.report_path}")
        print("")
        print(f"  {bench_module.summarize(result.report)}")
        # Every check, because each one is a claim about how the pads will be reached.
        for check in result.report["checks"]:
            mark = "ok  " if check["passes"] else "FAIL"
            print(f"    {mark} {check['check']:<12} {check['detail']}")
        return 0

    if args.command == "pdk":
        from . import cells as cells_module

        try:
            checked = cells_module.run(
                cfg,
                card_path=args.card,
                map_path=args.map,
                gds_path=args.gds,
                manifest_path=args.manifest,
            )
        except cells_module.CellLibraryError as exc:
            print(f"pta: error: {exc}", file=sys.stderr)
            return 1
        print(f"  {checked.report_path}")
        print("")
        print(f"  {cells_module.summarize(checked.report)}")
        # Every check, because each one is a claim about a cell the fab will place.
        for check in checked.report["checks"]:
            mark = "ok  " if check["passes"] else "FAIL"
            print(f"    {mark} {check['check']:<10} {check['detail']}")
        return 0

    if args.command == "em-blocks":
        from . import em_blocks as em_blocks_module

        try:
            checked = em_blocks_module.run(
                cfg,
                card_path=args.card,
                manifest_path=args.manifest,
                # ``--core`` comes from the common options, so it is absent unless given.
                core_path=getattr(args, "core", None),
                chip_path=args.chip,
                mux_path=getattr(args, "mux", None),
            )
        except em_blocks_module.EmBlockError as exc:
            print(f"pta: error: {exc}", file=sys.stderr)
            return 1
        print(f"  {checked.report_path}")
        print("")
        print(f"  {em_blocks_module.summarize(checked.report)}")
        # Every check, because each one is a claim about how far the model is from a mask.
        for check in checked.report["checks"]:
            mark = "ok  " if check["passes"] else "FAIL"
            print(f"    {mark} {check['check']:<12} {check['detail']}")
        gaps = checked.report["coverage"]["gaps"]
        if gaps:
            print(f"    gaps {', '.join(gaps)}: an EM solve has to replace each before tapeout")
        return 0

    if args.command == "em-plan":
        from . import em_plan as em_plan_module

        try:
            planned = em_plan_module.run(
                cfg,
                card_path=args.card,
                manifest_path=args.manifest,
                evidence_path=args.evidence,
            )
        except em_plan_module.SolvePlanError as exc:
            print(f"pta: error: {exc}", file=sys.stderr)
            return 1
        print(f"  {planned.report_path}")
        print("")
        print(f"  {em_plan_module.summarize(planned.report)}")
        # The order itself, because a rank in a JSON file is not what a reviewer acts on.
        for row in planned.report["plan"]:
            print(f"    {row['rank']}. {row['kind']:<15} {row['status']:<4} {row['solver']}")
            print(f"       why:  {row['reason']}")
            print(f"       pass: {row['acceptance']}")
        for check in planned.report["checks"]:
            mark = "ok  " if check["passes"] else "FAIL"
            print(f"    {mark} {check['check']:<8} {check['detail']}")
        return 0

    if args.command == "throughput":
        from . import throughput as throughput_module

        try:
            scaled = throughput_module.run(
                cfg,
                card_path=args.card,
                metrics_path=args.metrics,
                manifest_path=args.manifest,
            )
        except throughput_module.ThroughputError as exc:
            print(f"pta: error: {exc}", file=sys.stderr)
            return 1
        print(f"  {scaled.report_path}")
        print("")
        print(f"  {throughput_module.summarize(scaled.report)}")
        print("")
        print("    option              TOPS      W  TOPS/W    mm2  dies")
        for row in scaled.report["options"]:
            print(
                f"    {row['name']:<18} {row['tops']:7.1f} {row['power_w']['total']:6.2f} "
                f"{row['tops_per_w']:7.2f} {row['area_mm2']:6.1f} {row['dies_per_200mm_wafer']:5d}"
            )
        for check in scaled.report["checks"]:
            mark = "ok  " if check["passes"] else "FAIL"
            # 10 is the widest check name ('floorplan'): a narrower field pushes that row's
            # detail right and breaks the column the others line up on.
            print(f"    {mark} {check['check']:<10} {check['detail']}")
        return 0

    if args.command == "module-card":
        from . import module_card as module_card_module

        try:
            planned = module_card_module.run(
                cfg, card_path=args.card, manifest_path=args.manifest
            )
        except module_card_module.ModuleCardError as exc:
            print(f"pta: error: {exc}", file=sys.stderr)
            return 1
        print(f"  {planned.report_path}")
        print("")
        print(f"  {module_card_module.summarize(planned.report)}")
        for check in planned.report["checks"]:
            mark = "ok  " if check["passes"] else "FAIL"
            print(f"    {mark} {check['check']:<10} {check['detail']}")
        return 0

    if args.command == "laser-tile":
        from . import laser_tile as laser_tile_module

        try:
            planned = laser_tile_module.run(
                cfg, card_path=args.card, manifest_path=args.manifest
            )
        except laser_tile_module.LaserTileError as exc:
            print(f"pta: error: {exc}", file=sys.stderr)
            return 1
        print(f"  {planned.report_path}")
        print("")
        print(f"  {laser_tile_module.summarize(planned.report)}")
        for check in planned.report["checks"]:
            mark = "ok  " if check["passes"] else "FAIL"
            print(f"    {mark} {check['check']:<12} {check['detail']}")
        return 0

    if args.command == "laser-package":
        from . import laser_package as laser_package_module

        try:
            package = laser_package_module.run(
                cfg,
                card_path=args.card,
                tile_card_path=args.tile_card,
                manifest_path=args.manifest,
            )
        except laser_package_module.LaserPackageError as exc:
            print(f"pta: error: {exc}", file=sys.stderr)
            return 1
        print(f"  {package.gds_path}")
        print(f"  {package.svg_path}")
        print(f"  {package.report_path}")
        print("")
        print(f"  {laser_package_module.summarize(package.report)}")
        for check in package.report["checks"]:
            mark = "ok  " if check["passes"] else "FAIL"
            print(f"    {mark} {check['check']:<12} {check['detail']}")
        return 0

    if args.command == "larger-accelerator":
        from . import larger_accelerator as larger_module

        try:
            planned = larger_module.run(cfg, card_path=args.card)
        except larger_module.LargerAcceleratorError as exc:
            print(f"pta: error: {exc}", file=sys.stderr)
            return 1
        print(f"  {planned.report_path}")
        print("")
        print(f"  {larger_module.summarize(planned.report)}")
        for check in planned.report["checks"]:
            mark = "ok  " if check["passes"] else "FAIL"
            print(f"    {mark} {check['check']:<15} {check['detail']}")
        return 0

    if args.command == "larger-layout":
        from . import larger_layout as larger_layout_module

        try:
            laid_out = larger_layout_module.run(
                cfg,
                card_path=args.card,
                accelerator_card_path=args.accelerator_card,
            )
        except larger_layout_module.LargerLayoutError as exc:
            print(f"pta: error: {exc}", file=sys.stderr)
            return 1
        print(f"  {laid_out.gds_path}")
        print(f"  {laid_out.svg_path}")
        print(f"  {laid_out.report_path}")
        print("")
        print(f"  {larger_layout_module.summarize(laid_out.report)}")
        for check in laid_out.report["checks"]:
            mark = "ok  " if check["passes"] else "FAIL"
            print(f"    {mark} {check['check']:<12} {check['detail']}")
        return 0

    if args.command == "submission":
        from . import submission as submission_module

        try:
            result = submission_module.run(
                cfg,
                map_path=args.map,
                gds_path=args.gds,
                manifest_path=args.manifest,
            )
        except submission_module.SubmissionError as exc:
            print(f"pta: error: {exc}", file=sys.stderr)
            return 1
        for path in result.paths.values():
            print(f"  {path}")
        print("")
        print(f"  {submission_module.summarize(result.report)}")
        # The report line for every check, because a pass is a claim about the files this
        # command just wrote, and a failure has to name what is wrong with them.
        for check in result.report["checks"]:
            mark = "ok  " if check["passes"] else "FAIL"
            print(f"    {mark} {check['check']:<16} {check['detail']}")
        return 0

    if args.command == "host-interface":
        # The contract is read back from the file that was just written, so what the
        # command prints is what the host will parse, not a second computation.
        from . import host_interface as host_interface_module

        try:
            path = host_interface_module.export(cfg)
        except host_interface_module.HostInterfaceError as exc:
            print(f"pta: error: {exc}", file=sys.stderr)
            return 1
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        counts = payload["counts"]
        print(f"  {path}")
        print(
            f"\n  host interface  {counts['mzm_pairs']} MZM pairs, {counts['pd_pairs']} PD pairs,"
            f" {counts['heater_channels']} heaters, {counts['optical_ports']} optical ports"
            f" | {len(payload['tbd'])} TBD (null, not guessed)"
        )
        return 0

    try:
        result = pipeline_module.run_pipeline(
            cfg, inputs=inputs, core_path=core_path, run_drc=run_drc, process=process
        )
    except pipeline_module.CoreIngestError as exc:
        print(f"pta: error: {exc}", file=sys.stderr)
        return 1
    _print_summary(result)

    if args.command == "all":
        files = list(result.artifacts.values())
        path = bundle_module.build_bundle(
            cfg,
            files,
            manifest_extra={"summary": result.summary()},
            out_dir=out_dir,
        )
        print(f"\n  portal bundle   {path}")

    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
