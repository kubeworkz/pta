"""Check and import EC2 Tidy3D core and WDM mux results into this workspace.

The script validates the file layout before it runs any PTA command:

- core directory: one ``design.hdf5`` and ``N`` files ``verify_in0.hdf5`` ...
  ``verify_in{N-1}.hdf5``;
- mux directory: one ``ring{k}_drop.hdf5`` per ring in ring order, plus either
  a complete set of ``ring{k}_bus.hdf5`` files or no bus files at all.

Run it with the workspace virtual environment::

    .venv/Scripts/python.exe scripts/import_ec2_results.py

Use ``--check-only`` to stop after the file checks.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pta.config import load_config  # noqa: E402

DEFAULT_CORE_DIR = ROOT / "incoming" / "ec2" / "core"
DEFAULT_MUX_DIR = ROOT / "incoming" / "ec2" / "mux"
DEFAULT_CORE_OUT = ROOT / "artifacts" / "core_smatrix.npz"
DEFAULT_MUX_OUT = ROOT / "artifacts" / "mux_smatrix.npz"


def _hdf5_names(directory: Path, label: str) -> list[str]:
    if not directory.is_dir():
        raise SystemExit(f"{label} directory not found: {directory}")
    return sorted(
        path.name
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() == ".hdf5"
    )


def check_core(core_dir: Path, cfg) -> tuple[Path, list[Path]]:
    """Return the design file and verify files in input order after checking them."""
    actual = set(_hdf5_names(core_dir, "core"))
    expected = {"design.hdf5"} | {f"verify_in{index}.hdf5" for index in range(cfg.N)}
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected or len(actual) != len(expected):
        raise SystemExit(
            "core file check failed: "
            f"expected {len(expected)} .hdf5 files (design + {cfg.N} verify), "
            f"found {len(actual)}; missing {missing or 'none'}; "
            f"unexpected {unexpected or 'none'}"
        )
    return (
        core_dir / "design.hdf5",
        [core_dir / f"verify_in{index}.hdf5" for index in range(cfg.N)],
    )


def check_mux(mux_dir: Path, cfg) -> tuple[list[Path], list[Path] | None]:
    """Return drop and bus files in ring order after checking counts and names."""
    actual = set(_hdf5_names(mux_dir, "mux"))
    expected_drop = {f"ring{ring}_drop.hdf5" for ring in range(cfg.K)}
    expected_bus = {f"ring{ring}_bus.hdf5" for ring in range(cfg.K)}

    missing_drop = sorted(expected_drop - actual)
    bus_present = sorted(actual & expected_bus)
    missing_bus = sorted(expected_bus - actual)
    unexpected = sorted(actual - expected_drop - expected_bus)

    if missing_drop or unexpected:
        raise SystemExit(
            "mux drop file check failed: "
            f"expected {cfg.K} drop files (ring0..ring{cfg.K - 1}); "
            f"found {len(actual)} .hdf5 files; missing {missing_drop or 'none'}; "
            f"unexpected {unexpected or 'none'}"
        )
    if bus_present and missing_bus:
        raise SystemExit(
            "mux bus file check failed: "
            f"found {len(bus_present)} of {cfg.K} bus files; "
            f"missing {missing_bus or 'none'}"
        )
    if actual not in (expected_drop, expected_drop | expected_bus):
        raise SystemExit(
            "mux file count check failed: "
            f"expected {cfg.K} drop files or {2 * cfg.K} drop+bus files, "
            f"found {len(actual)} .hdf5 files"
        )

    drop = [mux_dir / f"ring{ring}_drop.hdf5" for ring in range(cfg.K)]
    bus = (
        [mux_dir / f"ring{ring}_bus.hdf5" for ring in range(cfg.K)]
        if bus_present
        else None
    )
    return drop, bus


def _run(command: list[str]) -> None:
    print(f"+ {shlex.join(command)}", flush=True)
    env = os.environ.copy()
    source = str(ROOT / "src")
    env["PYTHONPATH"] = source + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-dir", type=Path, default=DEFAULT_CORE_DIR)
    parser.add_argument("--mux-dir", type=Path, default=DEFAULT_MUX_DIR)
    parser.add_argument("--core-out", type=Path, default=DEFAULT_CORE_OUT)
    parser.add_argument("--mux-out", type=Path, default=DEFAULT_MUX_OUT)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="check the input files and stop before running PTA commands",
    )
    args = parser.parse_args(argv)

    cfg = load_config(ROOT / "configs" / "pta.yaml")
    design, verify = check_core(args.core_dir, cfg)
    drop, bus = check_mux(args.mux_dir, cfg)

    print(
        f"core check: 1 design + {len(verify)} verify files "
        f"(N={cfg.N}, total {len(verify) + 1})",
        flush=True,
    )
    print(
        f"mux check: {len(drop)} drop files + {len(bus) if bus else 0} bus files "
        f"(K={cfg.K})",
        flush=True,
    )
    ring_order = ", ".join(
        f"ring {ring} -> {cfg.wavelengths_um[ring] * 1e3:g} nm"
        for ring in range(cfg.K)
    )
    print(f"mux ring order: {ring_order}", flush=True)

    if args.check_only:
        print("check-only: no PTA commands run", flush=True)
        return 0

    python = sys.executable
    _run(
        [
            python,
            "-m",
            "pta",
            "import-em",
            "--design-data",
            str(design),
            "--verify-data",
            *[str(path) for path in verify],
            "--core-out",
            str(args.core_out),
        ]
    )
    mux_command = [
        python,
        "-m",
        "pta",
        "import-mux",
        "--drop-data",
        *[str(path) for path in drop],
    ]
    if bus:
        mux_command += ["--bus-data", *[str(path) for path in bus]]
    mux_command += ["--mux-out", str(args.mux_out)]
    _run(mux_command)
    _run(
        [
            python,
            "-m",
            "pta",
            "all",
            "--core",
            str(args.core_out),
        ]
    )
    _run(
        [
            python,
            "-m",
            "pta",
            "em-blocks",
            "--core",
            str(args.core_out),
            "--mux",
            str(args.mux_out),
            "--chip",
            str(ROOT / "artifacts" / "chip_smatrix.npz"),
        ]
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
