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
when the shell has not activated it.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pta import io, veriloga

SMOKE_NETLIST = Path(__file__).with_name("veriloga_smoke.sp")
_VALUE = re.compile(r"^(?:v\()?(\w+)\)? = ([-+0-9.eE]+)$", re.M)
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _linker_environment() -> dict[str, str]:
    """OpenVAF needs the MSVC linker on Windows; point PATH/LIB at it when it is not there."""
    environment = dict(os.environ)
    if sys.platform != "win32" or shutil.which("link"):
        return environment
    vswhere = Path(
        os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    ) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if not vswhere.exists():
        return environment
    found = subprocess.run(
        [
            str(vswhere), "-latest", "-products", "*",
            "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-find", r"VC\Tools\MSVC\**\bin\Hostx64\x64\link.exe",
        ],
        capture_output=True,
        text=True,
    )
    paths = [line.strip() for line in found.stdout.splitlines() if line.strip()]
    if not paths:
        return environment
    link = Path(paths[0])
    environment["PATH"] = str(link.parent) + os.pathsep + environment.get("PATH", "")
    environment["LIB"] = str(link.parents[3] / "lib" / "x64")
    return environment


def _tool(name: str, environment_variable: str, fallbacks: tuple[str, ...]) -> Path:
    candidates = [os.environ.get(environment_variable), shutil.which(name)]
    candidates += [
        str(Path(os.environ.get("USERPROFILE", "")) / path) for path in fallbacks
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    pytest.skip(f"{name} is not installed (see the module docstring)")


def _toolchain() -> tuple[Path, Path, dict[str, str]]:
    environment = _linker_environment()
    openvaf = _tool("openvaf", "PTA_OPENVAF", ("opt/openvaf/openvaf.exe",))
    ngspice = _tool(
        "ngspice_con",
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


def _network_testbench(ports: list[str], model: str, driven: str) -> str:
    """Drive one COMB pair with 1+0j, ground every other COMB pair, leave PD pairs open.

    The ``PD_*`` pairs are deliberately absent: the module terminates them with a potential
    contribution, so a netlist that also forced one would fight the module and ngspice
    would report a singular matrix. Grounding the undriven ``COMB_*_IN`` pairs is what
    makes this the *forward* network - 0 V is an unexcited input.
    """
    lines = [
        "* pta_chip_network smoke testbench",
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


def test_ngspice_drives_the_network_module_from_one_comb_input(tmp_path, cfg):
    """The 24-port chip network solves from a netlist and reproduces the stored S-matrix.

    This is the case the earlier all-ports-forced module could not pass: every optical port
    was a potential contribution, so any netlist source conflicted with it. Now one
    ``COMB_SIG_IN`` pair is driven, the rest are grounded, and every ``PD_*`` pair has to
    land on its ``S[0, PD, driven]`` element from ``artifacts/chip_smatrix.npz``.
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

    driven = "COMB_SIG_IN_0_1"
    netlist = _network_testbench(ports, f"{veriloga.NETWORK_MODULE}_l0", driven).replace(
        "OSDI_PATH", library.as_posix()
    )
    (tmp_path / "network.sp").write_text(netlist, encoding="utf-8")
    result = subprocess.run(
        [str(ngspice), "-b", "network.sp"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "singular matrix" not in output.lower(), output
    # ngspice lowercases the node names it prints, so the probes come back in lower case.
    values = {node.lower(): float(value) for node, value in _VALUE.findall(result.stdout)}

    column = list(ports).index(driven)
    detectors = [port for port in ports if port.startswith("PD_")]
    assert detectors, list(ports)
    probes = {f"{port}_{part}".lower() for port in detectors for part in ("re", "im")}
    assert probes <= set(values), output
    # The stored rows, not a re-derived kernel: the module is the npz numbers verbatim.
    # ngspice prints six or seven significant digits, and the detectors here are ~1e-4, so
    # the comparison is relative to that printout rather than to a double.
    for port in detectors:
        expected = complex(s_matrix[0, list(ports).index(port), column])
        gained = complex(values[f"{port}_re".lower()], values[f"{port}_im".lower()])
        assert gained == pytest.approx(expected, rel=1e-5, abs=1e-12), (port, gained, expected)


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
    result = subprocess.run(
        [str(ngspice), "-b", "smoke.sp"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    values = {name: float(value) for name, value in _VALUE.findall(result.stdout)}
    assert {"pos_re", "pos_im", "neg_re", "neg_im"} <= set(values), output

    # PD_POS = amp*(SIG + LO) = amp*(1 + j) and PD_NEG = amp*(1 - j). ngspice prints seven
    # significant digits, so the comparison is relative to that printout, not to a double.
    amplitude = veriloga.hybrid_coefficients(small_cfg)
    assert values["pos_re"] == pytest.approx(amplitude, rel=1e-6)
    assert values["pos_im"] == pytest.approx(amplitude, rel=1e-6)
    assert values["neg_re"] == pytest.approx(amplitude, rel=1e-6)
    assert values["neg_im"] == pytest.approx(-amplitude, rel=1e-6)
