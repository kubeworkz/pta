#!/usr/bin/env python3
"""Report time-test archive metadata and peak lane 2 strength.

Read-only: scans ``verify_in2.npz`` archives under the given folder and
prints resolution, period count, and the mean absolute amplitude on lane 2
over the three monitor lines. Missing metadata is shown as ``missing``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "artifacts" / "meep_31lane" / "time_conv_in2_r20"


def _metadata_value(data, key: str) -> str:
    if key not in data:
        return "missing"
    value = np.asarray(data[key])
    if value.shape != ():
        return "invalid"
    scalar = float(value)
    if not np.isfinite(scalar):
        return "non-finite"
    return f"{scalar:g}"


def _archive_label(path: Path, folder: Path) -> str:
    try:
        return str(path.parent.relative_to(folder))
    except ValueError:
        return path.parent.name


def _sort_key(path: Path):
    name = path.parent.name
    if name.startswith("p") and name[1:].isdigit():
        return (0, int(name[1:]), str(path))
    return (1, 0, str(path))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder",
        nargs="?",
        type=Path,
        default=DEFAULT_DIR,
        help=f"folder containing period subfolders (default: {DEFAULT_DIR})",
    )
    args = parser.parse_args(argv)

    paths = sorted(args.folder.glob("*/verify_in2.npz"), key=_sort_key)
    if not paths:
        print(f"no verify_in2.npz archives found under {args.folder}")
        return 0

    print(f"{'archive':<14} {'resolution':<12} {'periods':<12} {'peak_lane2_strength'}")
    for path in paths:
        with np.load(path) as data:
            if "amplitudes" not in data:
                raise SystemExit(f"{path}: missing amplitudes")
            amplitudes = np.asarray(data["amplitudes"], dtype=complex)
            if amplitudes.ndim != 2 or amplitudes.shape[0] != 3 or amplitudes.shape[1] < 3:
                raise SystemExit(
                    f"{path}: expected shape (3, lanes >= 3), got {amplitudes.shape}"
                )
            strength = float(np.abs(amplitudes[:, 2]).mean())
            resolution = _metadata_value(data, "resolution")
            periods = _metadata_value(data, "periods")
        label = _archive_label(path, args.folder)
        print(f"{label:<14} {resolution:<12} {periods:<12} {strength:.12f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
