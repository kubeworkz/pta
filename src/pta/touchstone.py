"""Touchstone export of the chip S-matrix, one file per comb line.

Touchstone is an electrical interchange format. Here it is only a carrier for the chip's
*optical* complex amplitude ratios, so every file says that in its header: the reference
resistance is a placeholder (``R 1``), the elements are field ratios at the optical port
planes, and a simulator that assumes 50 ohm ports must not read them as voltages.

The chip S-matrix in ``chip_smatrix.npz`` is ``(K, P, P)`` indexed ``[line, out, in]`` with
the port names in ``ports``. One comb line per file, because the lines are separate
wavelengths, not a frequency sweep of one network: a sweep file would invite a simulator to
interpolate between 1545 and 1555 nm, which this model cannot support (no dispersion).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from . import io

#: Directory (inside the artifacts directory) the per-line files are written to.
TOUCHSTONE_DIR = "touchstone"

#: Option line. ``R 1`` is a placeholder: no port is electrical.
OPTION_LINE = "# Hz S RI R 1"

HEADER_NOTE = (
    "OPTICAL complex amplitudes - NOT a 50 ohm electrical interface. "
    "S[i,j] = b_i/a_j is a field-amplitude ratio at the optical port plane, with |a|^2 in W. "
    "The option line's reference resistance is a placeholder (R 1) because every port is "
    "optical; do not read these as 50 ohm voltages."
)


class TouchstoneError(ValueError):
    """The chip S-matrix is missing or not square, so no Touchstone file can be written."""


def _wavelength_label(wavelength_um: float) -> str:
    return f"{wavelength_um:.3f}".rstrip("0").rstrip(".")


def write_line(
    path: str | Path,
    freq_hz: float,
    ports: Sequence[str],
    s_matrix: np.ndarray,
    *,
    chip: str = "PTA_GOLDEN_BUILD",
    line_index: int = 0,
    line_count: int = 1,
    wavelength_um: float | None = None,
) -> Path:
    """Write one comb line's ``(P, P)`` S-matrix as a Touchstone ``.s<P>p`` file.

    Data order is the Touchstone order: for each driven input port ``j`` (slowest), one line
    per frequency holding the measured outputs ``i = 1..P`` (fastest), each as a real/imag
    pair. So the first line holds ``S[1,1] S[2,1] ... S[P,1]``, which is column 1 of the
    matrix, not row 1.

    Args:
        path: destination file; the extension is the caller's choice (use ``.s<P>p``).
        freq_hz: this line's optical frequency, in Hz.
        ports: port names in matrix order, length ``P``.
        s_matrix: ``(P, P)`` complex field ratios indexed ``[out, in]``.
        chip: chip name recorded in the header.
        line_index, line_count: which comb line this is, for the header and filename.
        wavelength_um: vacuum wavelength for the header and filename.
    """
    matrix = np.asarray(s_matrix, dtype=complex)
    names = [str(name) for name in ports]
    count = len(names)
    if matrix.shape != (count, count):
        raise TouchstoneError(
            f"S-matrix must be square over the {count} ports, got {matrix.shape}"
        )

    label = "" if wavelength_um is None else f" at {wavelength_um * 1e3:.3f} nm"
    header = [
        "! PTA chip S-parameters - optical complex amplitudes",
        f"! chip: {chip}",
        f"! comb line {line_index + 1} of {line_count}{label} ({freq_hz / 1e12:.6f} THz)",
        f"! {HEADER_NOTE}",
        "! Port order (Touchstone row = measured output, column = driven input):",
    ]
    for index, name in enumerate(names, start=1):
        header.append(f"!   {index}: {name}")
    header += [
        "! Data order: frequency, then for driven port j = 1..P: "
        "S[1,j] S[2,j] ... S[P,j] as real/imag pairs.",
        "! One comb line per file: the lines are separate wavelengths, not a sweep of one "
        "network.",
        OPTION_LINE,
    ]

    rows: list[str] = []
    for driven in range(count):
        # 17 significant digits: a double round-trips exactly at that width, so a simulator
        # reads the frequency and the elements the npz holds, not a rounded copy.
        values = [f"{float(freq_hz):.17g}"]
        for measured in range(count):
            element = matrix[measured, driven]
            values.append(f"{float(element.real):.17g}")
            values.append(f"{float(element.imag):.17g}")
        rows.append(" ".join(values))

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # newline="\n" keeps the records LF: Windows text mode would rewrite them to CRLF, so
    # the same S-matrix produced different files here than on Linux.
    path.write_text("\n".join(header + rows) + "\n", encoding="utf-8", newline="\n")
    return path


def export_chip(
    chip_npz: str | Path,
    out_dir: str | Path | None = None,
    *,
    chip: str | None = None,
) -> list[Path]:
    """Write one Touchstone file per comb line from a ``chip_smatrix.npz``.

    Returns the written file paths, one per line, in comb-line order. An index beside them
    (``touchstone_index.json``) records the port order, the file for each line and the
    optical-amplitude caveat, so a script does not have to parse the comments.
    """
    source = Path(chip_npz)
    if not source.exists():
        raise TouchstoneError(
            f"chip S-matrix not found: {source} (run `pta layout` or `pta all` first)"
        )
    freqs_hz, ports, s_matrix, meta = io.load_smatrix(source)
    count = len(ports)
    if s_matrix.ndim != 3 or s_matrix.shape[1:] != (count, count):
        raise TouchstoneError(
            f"{source} holds a {s_matrix.shape} S-matrix, expected "
            f"(lines, {count}, {count}) over its {count} ports"
        )
    if s_matrix.shape[0] != len(freqs_hz):
        raise TouchstoneError(
            f"{source} has {s_matrix.shape[0]} lines but {len(freqs_hz)} frequencies"
        )

    name = chip or str(meta.get("chip", "PTA_GOLDEN_BUILD"))
    directory = Path(out_dir) if out_dir is not None else source.parent / TOUCHSTONE_DIR
    wavelengths_um = 299792458.0 / np.asarray(freqs_hz, dtype=float) * 1e6

    entries = []
    paths: list[Path] = []
    for line in range(len(freqs_hz)):
        wavelength = float(wavelengths_um[line])
        filename = f"pta_chip_line{line}_{_wavelength_label(wavelength * 1e3)}nm.s{count}p"
        path = write_line(
            directory / filename,
            float(freqs_hz[line]),
            ports,
            s_matrix[line],
            chip=name,
            line_index=line,
            line_count=len(freqs_hz),
            wavelength_um=wavelength,
        )
        paths.append(path)
        entries.append(
            {
                "line": line,
                "file": filename,
                "wavelength_nm": wavelength * 1e3,
                "frequency_hz": float(freqs_hz[line]),
            }
        )

    index = {
        "format": "touchstone",
        "option_line": OPTION_LINE,
        "units": "S = complex optical field ratio b_i/a_j; |a|^2 in W",
        "reference_resistance_ohm": None,
        "note": HEADER_NOTE,
        "chip": name,
        "source": str(source),
        "port_count": count,
        "port_order": [str(port) for port in ports],
        "data_order": "for each driven input j: S[1,j] S[2,j] ... S[P,j], real/imag pairs",
        "lines": entries,
    }
    index_path = directory / "touchstone_index.json"
    # LF for the same reason as the data files beside it.
    index_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8", newline="\n")
    return paths
