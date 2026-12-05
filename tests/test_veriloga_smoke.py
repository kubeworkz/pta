"""Compile the generated modules with OpenVAF and simulate one of them in ngspice.

``tests/test_veriloga.py`` reads the emitted equations with a Python evaluator; this file
runs the real toolchain instead. OpenVAF compiles a module into an OSDI shared library and
ngspice loads it with ``pre_osdi`` and solves the DC operating point of the checked-in
``tests/veriloga_smoke.sp`` testbench (the hybrid) or of a netlist generated here (the
24-port network, too wide to write out by hand), so a module that only *looks* like
Verilog-A fails here. Both tools are optional: a machine without them skips, and the
numeric test still covers the equations.

Install (Windows): ``openvaf.exe`` from openvaf.semimod.de plus the ngspice zip from
sourceforge on PATH. OpenVAF links with the system linker, so ``link.exe`` must be on PATH
and ``msvcrt.lib`` on LIB; ``_linker_environment`` finds the MSVC toolchain with vswhere
when the shell has not activated it. On Linux the ngspice binary is plain ``ngspice`` and
OpenVAF only needs the system ``ld``; ``.github/workflows/tests.yml`` installs both for CI,
but it builds ngspice 47 rather than taking Ubuntu 24.04's package: ngspice 42 caps an OSDI
instance at 20 nodes (``inpcom.c``, ``inp2n.c``) and reports the 20th node as the missing
model name, which the 48-port network module always hits.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from pta import io, veriloga

SMOKE_NETLIST = Path(__file__).with_name("veriloga_smoke.sp")
_VALUE = re.compile(r"^(?:v\()?(\w+)\)? = ([-+0-9.eE]+)$", re.M)
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _linker_environment() -> dict[str, str]:
    """``pta veriloga --compile`` needs the same linker setup, so it lives in the module."""
    return veriloga.linker_environment()


def _tool(
    names: tuple[str, ...], environment_variable: str, fallbacks: tuple[str, ...]
) -> Path:
    """First existing tool of ``names`` (the Windows console build is not called the same)."""
    candidates = [os.environ.get(environment_variable)]
    candidates += [shutil.which(name) for name in names]
    candidates += [
        str(Path(os.environ.get("USERPROFILE", "")) / path) for path in fallbacks
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    pytest.skip(f"{' or '.join(names)} is not installed (see the module docstring)")


def _toolchain() -> tuple[Path, Path, dict[str, str]]:
    environment = _linker_environment()
    openvaf = _tool(("openvaf",), "PTA_OPENVAF", ("opt/openvaf/openvaf.exe",))
    ngspice = _tool(
        # ngspice_con is the Windows console build; apt installs plain ``ngspice`` on Linux.
        ("ngspice_con", "ngspice"),
        "PTA_NGSPICE",
        ("opt/ngspice-47/Spice64/bin/ngspice_con.exe", "opt/ngspice-47/Spice64/bin/ngspice.exe"),
    )
    return openvaf, ngspice, environment


def _compile(openvaf: Path, environment: dict[str, str], directory: Path, name: str) -> Path:
    result = subprocess.run(
        [str(openvaf), name], cwd=directory, env=environment, capture_output=True, text=True
    )
    # OpenVAF colours its terminal output even when piped, so compare the plain text.
    output = _ANSI.sub("", result.stdout + result.stderr)
    assert result.returncode == 0, output
    assert "Finished building" in output, output
    library = directory / Path(name).with_suffix(".osdi").name
    assert library.is_file(), output
    return library


def test_openvaf_compiles_every_generated_module(tmp_path, small_cfg):
    """All three hand-off files are valid OSDI sources, parameters and all."""
    openvaf, _, environment = _toolchain()
    ports = ["COMB_LO_IN_0", "COMB_SIG_IN_0_0", "PD_POS_0", "PD_NEG_0"]
    s_matrix = np.zeros((1, 4, 4), dtype=complex)
    s_matrix[0, 2, :2] = [0.5, 0.25]
    s_matrix[0, 3, :2] = [0.5, -0.25]
    modules = {
        "pta_chip_network.va": veriloga.network_modules(ports, s_matrix, [1550.0]),
        "pta_homodyne_hybrid.va": veriloga.hybrid_module(small_cfg),
        "pta_mzm.va": veriloga.mzm_module(small_cfg),
    }
    for name, text in modules.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
        library = _compile(openvaf, environment, tmp_path, name)
        assert library.stat().st_size > 0


def test_compile_records_the_source_hash_so_a_stale_binary_is_caught(tmp_path):
    """A real ``openvaf`` run through ``compile_modules`` writes the record that catches drift."""
    from pta.config import AcceleratorConfig

    openvaf, _, _ = _toolchain()
    cfg = AcceleratorConfig()
    chip = tmp_path / "artifacts" / "chip_smatrix.npz"
    ports = ["COMB_LO_IN_0", "COMB_SIG_IN_0_0", "PD_POS_0", "PD_NEG_0"]
    elements = np.zeros((1, 4, 4), dtype=complex)
    elements[0, 2, :2] = [0.5, 0.25]
    elements[0, 3, :2] = [0.5, -0.25]

    class _S:
        def __init__(self):
            self.ports = list(ports)
            self.elements = {
                (f"{ports[inp]}@0", f"{ports[out]}@0"): elements[:, out, inp]
                for inp in range(len(ports))
                for out in range(len(ports))
            }

    io.save_smatrix(chip, _S(), np.array([299792458.0 / 1.55e-6]))

    built = veriloga.compile_modules(cfg, chip_npz=chip, openvaf=openvaf)
    assert sorted(path.name for path in built) == [
        "pta_chip_network.osdi",
        "pta_homodyne_hybrid.osdi",
        "pta_mzm.osdi",
    ]
    directory = built[0].parent
    records = veriloga.read_build_record(directory)
    assert sorted(records) == ["pta_chip_network", "pta_homodyne_hybrid", "pta_mzm"]
    assert records["pta_mzm"]["source_sha256"] == veriloga._sha256(directory / "pta_mzm.va")
    assert veriloga.stale_builds(directory) == []

    # A source rewritten after the compile is the four-hour case; the record sees it. The
    # new text differs only in the default line, which is enough to be different bytes.
    (directory / "pta_mzm.va").write_text(
        veriloga.mzm_module(cfg, 1.550), encoding="utf-8", newline="\n"
    )
    problems = veriloga.stale_builds(directory)
    assert len(problems) == 1
    assert "pta_mzm.osdi was compiled from " in problems[0]


def _wrap(prefix: str, items: list[str], width: int = 72) -> list[str]:
    """One netlist line per group of items, continued with ``+`` (ngspice reads those)."""
    lines: list[str] = []
    current = prefix
    for item in items:
        candidate = f"{current} {item}"
        if len(candidate) > width and current.strip() != "+":
            lines.append(current)
            current = "+"
            candidate = f"+ {item}"
        current = candidate
    lines.append(current)
    return lines


def _simulate(ngspice: Path, environment: dict[str, str], directory: Path, netlist: str) -> str:
    """Run one netlist in batch mode and return its output; a non-zero exit fails here."""
    result = subprocess.run(
        [str(ngspice), "-b", netlist],
        cwd=directory,
        env=environment,
        capture_output=True,
        text=True,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "singular matrix" not in output.lower(), output
    return output


def _line_input(ports: list[str], line: int) -> str:
    """The COMB_SIG_IN pair used to drive ``line``'s module.

    Ports are named ``COMB_SIG_IN_<line>_<lane>``, so a module driven from its own line's
    input gets a nonzero row. A config whose SIG groups do not reach the comb line count
    falls back to the first SIG port, which is still a valid column of that line.
    """
    signal = [port for port in ports if port.startswith("COMB_SIG_IN_")]
    preferred = [f"COMB_SIG_IN_{line}_1", f"COMB_SIG_IN_{line}_0"]
    candidates = preferred + [port for port in signal if port.startswith(f"COMB_SIG_IN_{line}_")]
    for name in candidates + signal:
        if name in ports:
            return name
    raise AssertionError(f"{list(ports)} has no COMB_SIG_IN port for line {line}")


def _network_testbench(ports: list[str], model: str, driven: str) -> str:
    """Drive one COMB pair with 1+0j, ground every other COMB pair, leave PD pairs open.

    The ``PD_*`` pairs are deliberately absent: the module terminates them with a potential
    contribution, so a netlist that also forced one would fight the module and ngspice
    would report a singular matrix. Grounding the undriven ``COMB_*_IN`` pairs is what
    makes this the *forward* network - 0 V is an unexcited input.
    """
    lines = [
        f"* pta_chip_network smoke testbench for {model}",
        "*",
        f"* {driven}_re = 1 V, {driven}_im = 0 V, every other COMB_*_IN pair grounded;",
        "* the PD_* pairs stay open so the module alone sets their voltage.",
        "",
        ".control",
        "pre_osdi OSDI_PATH",
        ".endc",
        "",
        f".model network {model}",
        "",
    ]
    for port in ports:
        if port.startswith("PD_"):
            continue
        real, imaginary = (1.0, 0.0) if port == driven else (0.0, 0.0)
        lines.append(f"V{port}_re {port}_re 0 dc {real:.1f}")
        lines.append(f"V{port}_im {port}_im 0 dc {imaginary:.1f}")
    nodes = [f"{port}_{part}" for port in ports for part in ("re", "im")]
    lines += ["", *_wrap("N1", [*nodes, "network"]), "", ".control", "op"]
    probes = [f"v({port}_{part})" for port in ports if port.startswith("PD_") for part in ("re", "im")]
    lines += [*_wrap("print", probes), ".endc", "", ".end", ""]
    return "\n".join(lines)


def test_ngspice_drives_every_network_module_from_one_comb_input(tmp_path, cfg):
    """Every per-line module solves from a netlist and reproduces that line's S-matrix rows.

    This is the case the earlier all-ports-forced module could not pass: every optical port
    was a potential contribution, so any netlist source conflicted with it. Now one
    ``COMB_SIG_IN`` pair is driven, the rest are grounded, and every ``PD_*`` pair has to
    land on the ``S[line, PD, driven]`` elements of ``artifacts/chip_smatrix.npz``.

    Each line gets its own netlist, so a module that emitted another line's numbers - or
    line 0's under every name - fails here; each is driven from its own line's SIG input.
    Regenerating all modules from line 0's rows does fail: lines 1 and 2 miss by 7.6e-2 and
    6.7e-4. Two guards keep that from turning into a vacuous pass - the stored rows have to
    be nonzero, and each line has to differ from at least one other line at the driven
    column, otherwise the per-line modules could not be told apart at all.
    """
    source = cfg.path("chip_npz")
    if not source.exists():
        pytest.skip(f"{source} is missing; `pta all` writes it")
    openvaf, ngspice, environment = _toolchain()
    freqs_hz, ports, s_matrix, _ = io.load_smatrix(source)
    wavelengths_nm = 299792458.0 / np.asarray(freqs_hz, dtype=float) * 1e9
    name = f"{veriloga.NETWORK_MODULE}.va"
    (tmp_path / name).write_text(
        veriloga.network_modules(ports, s_matrix, wavelengths_nm), encoding="utf-8"
    )
    library = _compile(openvaf, environment, tmp_path, name)

    order = list(ports)
    detectors = [port for port in order if port.startswith("PD_")]
    assert detectors, order
    probes = {f"{port}_{part}".lower() for port in detectors for part in ("re", "im")}

    for line in range(len(freqs_hz)):
        driven = _line_input(order, line)
        model = f"{veriloga.NETWORK_MODULE}_l{line}"
        filename = f"network_l{line}.sp"
        netlist = _network_testbench(order, model, driven).replace(
            "OSDI_PATH", library.as_posix()
        )
        (tmp_path / filename).write_text(netlist, encoding="utf-8")
        output = _simulate(ngspice, environment, tmp_path, filename)
        # ngspice lowercases the node names it prints, so the probes come back lower case.
        values = {node.lower(): float(value) for node, value in _VALUE.findall(output)}
        assert probes <= set(values), output

        column = order.index(driven)
        # Every line's detector rows at this column, so the guard below can show that this
        # line's numbers are actually distinguishable from the rest.
        rows = {
            other: [complex(s_matrix[other, order.index(port), column]) for port in detectors]
            for other in range(len(freqs_hz))
        }
        expected = rows[line]
        # A module emitting zeros would compare equal to a zero row for every bit of the
        # netlist, so an all-zero row is a broken fixture, not a pass.
        assert max(abs(element) for element in expected) > 1e-9, (line, driven)
        # If no other line differs here, a module repeating another line's numbers could not
        # be detected, so say that instead of passing quietly on a degenerate fixture.
        assert len(freqs_hz) == 1 or any(
            other != line
            and max(abs(left - right) for left, right in zip(rows[other], expected))
            > 1e-3 * max(abs(element) for element in expected)
            for other in rows
        ), (
            f"every comb line stores the same detector rows at {driven}, so this test "
            "cannot tell the per-line modules apart"
        )

        # ngspice prints six or seven significant digits, and the detectors here are ~1e-4,
        # so the comparison is relative to that printout rather than to a double. The rows
        # are the stored numbers, not a re-derived kernel: the module is the npz verbatim.
        for port, element in zip(detectors, expected):
            gained = complex(values[f"{port}_re".lower()], values[f"{port}_im".lower()])
            assert gained == pytest.approx(element, rel=1e-5, abs=1e-12), (
                line, port, gained, element)


def test_ngspice_simulates_the_hybrid_testbench(tmp_path, small_cfg):
    """``tests/veriloga_smoke.sp`` drives SIG = 1 and LO = j through the real simulator."""
    openvaf, ngspice, environment = _toolchain()
    name = "pta_homodyne_hybrid.va"
    (tmp_path / name).write_text(veriloga.hybrid_module(small_cfg), encoding="utf-8")
    library = _compile(openvaf, environment, tmp_path, name)

    netlist = SMOKE_NETLIST.read_text(encoding="utf-8").replace(
        "OSDI_PATH", library.as_posix()
    )
    (tmp_path / "smoke.sp").write_text(netlist, encoding="utf-8")
    output = _simulate(ngspice, environment, tmp_path, "smoke.sp")
    values = {name: float(value) for name, value in _VALUE.findall(output)}
    assert {"pos_re", "pos_im", "neg_re", "neg_im"} <= set(values), output

    # PD_POS = amp*(SIG + LO) = amp*(1 + j) and PD_NEG = amp*(1 - j). ngspice prints seven
    # significant digits, so the comparison is relative to that printout, not to a double.
    amplitude = veriloga.hybrid_coefficients(small_cfg)
    assert values["pos_re"] == pytest.approx(amplitude, rel=1e-6)
    assert values["pos_im"] == pytest.approx(amplitude, rel=1e-6)
    assert values["neg_re"] == pytest.approx(amplitude, rel=1e-6)
    assert values["neg_im"] == pytest.approx(-amplitude, rel=1e-6)
