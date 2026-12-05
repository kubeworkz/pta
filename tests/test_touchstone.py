"""The Touchstone export: one file per comb line, optical amplitudes, documented order."""

from __future__ import annotations

import json

import numpy as np
import pytest

from pta import io, touchstone
from pta.cli import main


def _parse(path):
    """Comments, option line and numeric rows of a Touchstone file."""
    comments, option, rows = [], None, []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("!"):
            comments.append(line)
        elif line.startswith("#"):
            option = line
        else:
            rows.append([float(token) for token in line.split()])
    return comments, option, rows


def _save_chip(path, ports, freqs_hz, s_matrix, chip="TEST_CHIP"):
    s_matrix = np.asarray(s_matrix, dtype=complex)
    if s_matrix.ndim == 2:  # a single comb line
        s_matrix = s_matrix[None]

    class _S:
        def __init__(self):
            self.ports = list(ports)
            self.elements = {
                (f"{ports[inp]}@0", f"{ports[out]}@0"): s_matrix[:, out, inp]
                for inp in range(len(ports))
                for out in range(len(ports))
            }

    return io.save_smatrix(path, _S(), freqs_hz, meta={"chip": chip})


def test_file_is_labelled_optical_and_documents_port_order(tmp_path):
    ports = ["COMB_SIG_IN_0", "PD_POS_0", "PD_NEG_0"]
    matrix = np.zeros((3, 3), dtype=complex)
    path = touchstone.write_line(
        tmp_path / "line.s3p",
        193.414e12,
        ports,
        matrix,
        chip="PTA_GOLDEN_BUILD",
        line_index=1,
        line_count=3,
        wavelength_um=1.55,
    )
    comments, option, rows = _parse(path)

    assert option == "# Hz S RI R 1"
    text = "\n".join(comments)
    assert "NOT a 50 ohm electrical interface" in text
    assert "optical port plane" in text
    for index, name in enumerate(ports, start=1):
        assert f"!   {index}: {name}" in comments
    assert "comb line 2 of 3 at 1550.000 nm" in text
    # One line per driven input port, not per frequency.
    assert len(rows) == len(ports)


def test_round_trip_preserves_order_and_values(tmp_path):
    """The data order is Touchstone's: driven port slowest, measured output fastest."""
    ports = ["P0", "P1", "P2"]
    freq_hz = 193.4e12
    matrix = np.array(
        [[1 + 2j, 3 - 4j, 0.5 + 0j], [0 - 1j, 2 + 0j, -6 + 7j], [0.25j, 8 + 0j, 9 - 9j]]
    )
    path = touchstone.write_line(tmp_path / "line.s3p", freq_hz, ports, matrix, wavelength_um=1.55)
    _, _, rows = _parse(path)

    assert len(rows) == 3
    for driven, row in enumerate(rows):
        assert row[0] == pytest.approx(freq_hz)
        values = row[1:]
        assert len(values) == 2 * len(ports)
        for measured in range(len(ports)):
            real, imag = values[2 * measured], values[2 * measured + 1]
            assert complex(real, imag) == pytest.approx(matrix[measured, driven], abs=1e-12)


def test_export_writes_one_file_per_line_plus_the_index(tmp_path):
    ports = ["A", "B", "C", "D"]
    freqs_hz = np.array([299792458.0 / 1.545 * 1e6, 299792458.0 / 1.555 * 1e6])
    s_matrix = np.zeros((2, 4, 4), dtype=complex)
    s_matrix[0, 1, 0] = 0.5 - 0.25j
    s_matrix[1, 3, 2] = -0.125 + 0.75j
    source = _save_chip(tmp_path / "artifacts" / "chip_smatrix.npz", ports, freqs_hz, s_matrix)

    paths = touchstone.export_chip(source)

    assert [path.name for path in paths] == ["pta_chip_line0_1545nm.s4p", "pta_chip_line1_1555nm.s4p"]
    assert all(path.exists() for path in paths)
    index_path = source.parent / touchstone.TOUCHSTONE_DIR / "touchstone_index.json"
    # LF only: Windows text mode would otherwise rewrite every record to CRLF, so the same
    # S-matrix would produce different bytes here than on Linux.
    for path in [*paths, index_path]:
        assert b"\r" not in path.read_bytes(), path.name
    index = json.loads(index_path.read_text())
    assert index["port_order"] == ports
    assert index["port_count"] == 4
    assert index["reference_resistance_ohm"] is None
    assert "NOT a 50 ohm" in index["note"]
    assert [entry["wavelength_nm"] for entry in index["lines"]] == pytest.approx([1545.0, 1555.0])
    # The written values are the npz's, at the same position: S[measured=1, driven=0].
    _, _, rows = _parse(paths[0])
    assert complex(rows[0][1], rows[0][2]) == pytest.approx(0.0)
    assert complex(rows[0][3], rows[0][4]) == pytest.approx(0.5 - 0.25j)


def test_cli_writes_the_files_from_the_chip_npz(tmp_path, monkeypatch):
    ports = ["A", "B"]
    freqs_hz = np.array([299792458.0 / 1.55e-6])
    _save_chip(
        tmp_path / "artifacts" / "chip_smatrix.npz",
        ports,
        freqs_hz,
        np.eye(2, dtype=complex) * 0.9,
    )
    monkeypatch.chdir(tmp_path)

    assert main(["touchstone"]) == 0

    written = sorted((tmp_path / "artifacts" / touchstone.TOUCHSTONE_DIR).glob("*.s2p"))
    assert [path.name for path in written] == ["pta_chip_line0_1550nm.s2p"]


def test_bundle_touchstone_packs_the_export(tmp_path, monkeypatch, capsys):
    """``pta bundle --touchstone`` runs the export and keeps the files in the zip.

    Plain ``pta bundle`` still leaves them out, which is what README.md promises, and the
    files stay in a ``touchstone/`` folder so the index can name them relatively.
    """
    import zipfile

    ports = ["A", "B"]
    _save_chip(
        tmp_path / "artifacts" / "chip_smatrix.npz",
        ports,
        np.array([299792458.0 / 1.55e-6]),
        np.eye(2, dtype=complex) * 0.9,
    )
    monkeypatch.chdir(tmp_path)

    assert main(["bundle"]) == 0
    with zipfile.ZipFile(tmp_path / "dist" / "pta_portal_bundle.zip") as archive:
        assert not any(name.startswith("touchstone/") for name in archive.namelist())

    assert main(["bundle", "--touchstone"]) == 0
    with zipfile.ZipFile(tmp_path / "dist" / "pta_portal_bundle.zip") as archive:
        names = archive.namelist()
    assert "touchstone/pta_chip_line0_1550nm.s2p" in names
    assert "touchstone/touchstone_index.json" in names

    captured = capsys.readouterr()
    assert "touchstone: 1 file(s)" in captured.out
    manifest = json.loads((tmp_path / "dist" / "portal_manifest.json").read_text())
    names_in_manifest = [entry["name"] for entry in manifest["files"]]
    # The entry says where the file sits in the zip, not just its base name.
    assert "touchstone/pta_chip_line0_1550nm.s2p" in names_in_manifest
    # Nothing is listed that the archive lacks, apart from the two files written beside it.
    assert sorted(set(names) - set(names_in_manifest)) == ["README_UPLOAD.md", "portal_manifest.json"]


def test_missing_chip_npz_names_the_command_that_writes_it(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    assert main(["touchstone"]) == 1

    captured = capsys.readouterr()
    assert captured.err.startswith("pta: error:")
    assert "chip S-matrix not found" in captured.err
    assert "pta layout" in captured.err
    assert "Traceback" not in captured.err
