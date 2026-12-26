"""Verilog-A hand-off for the chip network, the homodyne hybrid, the MZM and the photodiode.

The modules are generated from the same numbers the Python pipeline uses, so a netlist
cannot drift from ``chip_smatrix.npz`` or from ``AcceleratorConfig``: the network carries
the stored S-matrix verbatim (one module per comb line), the hybrid carries
``1/sqrt(2)`` with the configured excess loss, the MZM carries ``V_pi``, the insertion
loss, the arm phase and the drive convention settled in ``docs/compact-model.md`` §6, and
the photodiode carries the baseline responsivity, capacitance and dark current of
``docs/compact-model.md`` §5.8.

Optical ports are electrical node *pairs* ``<port>_re`` / ``<port>_im`` holding a complex
field ratio at the port plane, the same quantity the Touchstone export writes with ``R 1``
as a placeholder. The node units are not a 50 ohm interface and must not be read as one.

The modules are real OSDI sources: ``openvaf <module>.va`` compiles one into a shared
library that ngspice loads with ``pre_osdi``, and ``tests/test_veriloga_smoke.py`` does
exactly that: the hybrid through ``tests/veriloga_smoke.sp`` and the 24-port network from a
netlist it generates against ``chip_smatrix.npz``. ``tests/test_veriloga.py`` independently
parses the emitted equations with a Python evaluator and compares the numbers against
``smodels`` and ``chip_smatrix.npz``, so a drift is caught without a simulator.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import io, photodiode as photodiode_model

#: Directory (inside the artifacts directory) the modules are written to.
VERILOGA_DIR = "veriloga"

#: Build record beside the modules: which source hash each compiled ``.osdi`` came from.
#: An ``.osdi`` carries no provenance of its own, so without this the only clue that a
#: binary predates its source is a timestamp -- which is how the checked-in ones sat four
#: hours behind the modules without anything noticing.
BUILD_RECORD = "veriloga_build.json"

#: Module name prefixes. The network gets one module per comb line: ``..._l0``, ``..._l1``.
NETWORK_MODULE = "pta_chip_network"
HYBRID_MODULE = "pta_homodyne_hybrid"
MZM_MODULE = "pta_mzm"
PHOTODIODE_MODULE = "pta_photodiode"

OPTICAL_NOTE = (
    "OPTICAL complex amplitudes - NOT a 50 ohm electrical interface. Each optical port is a "
    "node pair <port>_re/<port>_im holding a field ratio at the port plane (|a|^2 in W); the "
    "node units are a placeholder, as R 1 is in the Touchstone export."
)

COMPILED_NOTE = (
    "Build: `openvaf <module>.va` writes <module>.osdi; load it in ngspice with "
    "`pre_osdi <module>.osdi` before the netlist. On Windows the system linker has to be on "
    "PATH (msvcrt.lib on LIB). tests/veriloga_smoke.sp is a testbench for the hybrid; drive "
    "the network the same way, with sources on the COMB_*_IN pairs and the PD_* pairs open."
)


class VerilogAError(ValueError):
    """The chip S-matrix or the configuration cannot be turned into a module."""


def linker_environment() -> dict[str, str]:
    """OpenVAF links with the system linker, which Windows shells do not put on ``PATH``.

    Returns ``os.environ`` unchanged when ``link`` already resolves (Linux, or an activated
    developer prompt); otherwise points ``PATH`` and ``LIB`` at the MSVC toolchain vswhere
    reports. ``pta veriloga --compile`` needs this as much as the smoke test does.
    """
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


def find_openvaf(explicit: str | Path | None = None) -> Path:
    """The openvaf executable: ``explicit``, then ``$OPENVAF``, PATH, the Windows default."""
    hint = "get it from openvaf.semimod.de"
    if explicit is not None:
        if Path(explicit).is_file():
            return Path(explicit)
        # An explicit path that does not exist is an error, not a reason to search elsewhere.
        raise VerilogAError(f"openvaf not found at {explicit} ({hint})")
    candidates = [os.environ.get("OPENVAF"), shutil.which("openvaf"), shutil.which("openvaf.exe")]
    home = os.environ.get("USERPROFILE")
    if home:
        candidates.append(Path(home) / "opt" / "openvaf" / "openvaf.exe")
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    raise VerilogAError(f"openvaf not found: pass --openvaf PATH, set OPENVAF, or put it on PATH ({hint})")


def _num(value: float) -> str:
    """17 significant digits: a double round-trips exactly at that width."""
    return f"{float(value):.17g}"


def _identifier(name: str) -> str:
    if not name or not (name[0].isalpha() or name[0] == "_"):
        raise VerilogAError(f"{name!r} is not a Verilog-A identifier")
    if not all(char.isalnum() or char in "_$" for char in name):
        raise VerilogAError(f"{name!r} is not a Verilog-A identifier")
    return name


def _sum(pairs: Sequence[tuple[float, str]]) -> str:
    """Render ``coefficient*V(node)`` terms as one expression, dropping exact zeros."""
    terms: list[tuple[str, str]] = []
    for coefficient, node in pairs:
        value = float(coefficient)
        if value == 0.0:
            continue
        terms.append(("-" if value < 0.0 else "+", f"{_num(abs(value))}*V({node})"))
    if not terms:
        return "0.0"
    head = "-" if terms[0][0] == "-" else ""
    return head + terms[0][1] + "".join(f" {sign} {text}" for sign, text in terms[1:])


def _comment(text: str, width: int = 92) -> list[str]:
    return [f"// {line}" if line else "//" for line in textwrap.wrap(text, width=width)]


def _declaration(keyword: str, names: Sequence[str], per_line: int = 6) -> list[str]:
    lines: list[str] = []
    for start in range(0, len(names), per_line):
        chunk = ", ".join(names[start : start + per_line])
        prefix = f"  {keyword} " if start == 0 else "      "
        lines.append(f"{prefix}{chunk}{',' if start + per_line < len(names) else ';'}")
    return lines


def network_modules(
    ports: Sequence[str],
    s_matrix: np.ndarray,
    wavelengths_nm: Sequence[float],
    *,
    chip: str = "PTA_GOLDEN_BUILD",
) -> str:
    """One module per comb line: the detector rows of that line's ``(P, P)`` S-matrix.

    Only ``V(PD_*)`` is contributed, from the incident fields at the driven ports, so the
    module solves as a forward network in a netlist: inputs are sources, detectors are
    terminations. The ``S[PD, PD]`` and ``S[COMB, *]`` entries are not emitted -- they
    describe fields that a terminated detector never launches.
    """
    names = [_identifier(port) for port in ports]
    count = len(names)
    matrix = np.asarray(s_matrix, dtype=complex)
    if matrix.ndim != 3 or matrix.shape[1:] != (count, count):
        raise VerilogAError(
            f"S-matrix shape {matrix.shape} does not match {count} ports (expected "
            f"(lines, {count}, {count}))"
        )
    if matrix.shape[0] != len(wavelengths_nm):
        raise VerilogAError(
            f"{matrix.shape[0]} S-matrix lines but {len(wavelengths_nm)} wavelengths"
        )

    # Detector ports are outputs (the photodiodes terminate them, docs/compact-model.md
    # section 4); every other port is an input a netlist drives.
    detectors = [index for index, name in enumerate(names) if name.startswith("PD_")]
    driven = [index for index, name in enumerate(names) if not name.startswith("PD_")]
    if not detectors or not driven:
        raise VerilogAError(
            "the network needs both PD_* detector ports and COMB_* input ports, got "
            f"{list(names)}"
        )

    nodes = [f"{name}_{part}" for name in names for part in ("re", "im")]
    blocks = []
    for line in range(matrix.shape[0]):
        module = f"{NETWORK_MODULE}_l{line}"
        body = [
            "`include \"disciplines.vams\"",
            "",
            *_comment(
                f"{module} - full-chip optical network, comb line {line} of "
                f"{matrix.shape[0]} ({float(wavelengths_nm[line]):.1f} nm), {chip}."
            ),
            *_comment(OPTICAL_NOTE),
            *_comment(
                "Ports keep the chip_smatrix.npz order. Drive the COMB_*_IN pairs with "
                "voltage sources (ground every pair you do not drive: 0 V is an unexcited "
                "input) and read the PD_* pairs. The PD_* pairs are potential-forced from "
                "the incident fields because the photodiodes terminate them; the COMB_*_IN "
                "pairs are read-only, so a netlist can drive them."
            ),
            *_comment(
                "The reverse elements (PD_* into COMB_*) are not emitted, for the same reason "
                "as in pta_homodyne_hybrid: a terminated detector sends nothing back. What is "
                "emitted is the stored S[PD, COMB] numbers verbatim, not a transposed or "
                "conjugated kernel."
            ),
            *_comment(COMPILED_NOTE),
            "",
            f"module {module}({', '.join(nodes)});",
            *_declaration("inout", nodes),
            *_declaration("electrical", nodes),
            f"  parameter real lambda_um = {_num(float(wavelengths_nm[line]) / 1000.0)};"
            "  // comb line this module was solved on",
            "",
            "  analog begin",
        ]
        for out_index in detectors:
            out_name = names[out_index]
            real_pairs: list[tuple[float, str]] = []
            imag_pairs: list[tuple[float, str]] = []
            for in_index in driven:
                in_name = names[in_index]
                element = complex(matrix[line, out_index, in_index])
                if element.real != 0.0:
                    real_pairs.append((element.real, f"{in_name}_re"))
                    imag_pairs.append((element.real, f"{in_name}_im"))
                if element.imag != 0.0:
                    real_pairs.append((-element.imag, f"{in_name}_im"))
                    imag_pairs.append((element.imag, f"{in_name}_re"))
            body.append(f"    V({out_name}_re) <+ {_sum(real_pairs)};")
            body.append(f"    V({out_name}_im) <+ {_sum(imag_pairs)};")
        body += ["  end", "endmodule", ""]
        blocks.append("\n".join(body))
    return "\n".join(blocks)


def hybrid_coefficients(cfg) -> float:
    """Amplitude from one hybrid input to one output, ``1/sqrt(2)`` times excess loss."""
    return float(10.0 ** (-cfg.hybrid_excess_db / 20.0) / np.sqrt(2.0))


def hybrid_module(cfg) -> str:
    """Ideal 180 degree hybrid: ``PD_POS = (SIG+LO)/sqrt(2)``, ``PD_NEG = (SIG-LO)/sqrt(2)``."""
    amplitude = hybrid_coefficients(cfg)
    nodes = ["SIG_IN_re", "SIG_IN_im", "LO_IN_re", "LO_IN_im", "PD_POS_re", "PD_POS_im",
             "PD_NEG_re", "PD_NEG_im"]
    body = [
        "`include \"disciplines.vams\"",
        "",
        *_comment(
            f"{HYBRID_MODULE} - ideal 180 degree 2x2 hybrid, "
            f"{cfg.hybrid_excess_db:.2f} dB excess loss, 1/sqrt(2) splitting."
        ),
        *_comment(OPTICAL_NOTE),
        *_comment(
            "PD_POS = (SIG_IN + LO_IN)/sqrt(2) and PD_NEG = (SIG_IN - LO_IN)/sqrt(2), so "
            "subtracting the two photocurrents gives 2*Re(E_sig * conj(E_lo))."
        ),
        *_comment(
            "The reverse elements in smodels.hybrid_model (PD_* -> SIG_IN/LO_IN) are not "
            "emitted: the photodiodes terminate those nodes."
        ),
        *_comment(
            "No imbalance, no wavelength dependence and no fabrication phase error: the "
            "hybrid is an analytic fit, not an FDTD result. LO lock and lane trim are "
            "per-instance phases a netlist adds."
        ),
        *_comment(COMPILED_NOTE),
        "",
        f"module {HYBRID_MODULE}({', '.join(nodes)});",
        *_declaration("inout", nodes),
        *_declaration("electrical", nodes),
        f"  parameter real amp = {_num(amplitude)};  // 10^(-{cfg.hybrid_excess_db:.2f}/20)/sqrt(2)",
        "",
        "  analog begin",
        f"    V(PD_POS_re) <+ {_sum([(amplitude, 'SIG_IN_re'), (amplitude, 'LO_IN_re')])};",
        f"    V(PD_POS_im) <+ {_sum([(amplitude, 'SIG_IN_im'), (amplitude, 'LO_IN_im')])};",
        f"    V(PD_NEG_re) <+ {_sum([(amplitude, 'SIG_IN_re'), (-amplitude, 'LO_IN_re')])};",
        f"    V(PD_NEG_im) <+ {_sum([(amplitude, 'SIG_IN_im'), (-amplitude, 'LO_IN_im')])};",
        "  end",
        "endmodule",
        "",
    ]
    return "\n".join(body)


def mzm_loss(cfg) -> float:
    """Field loss of one MZM: insertion loss plus the tapers on both sides."""
    return float(10.0 ** (-(cfg.mod_insertion_db + cfg.taper_loss_db) / 20.0))


def mzm_module(cfg, wavelength_um: float | None = None) -> str:
    """Push-pull MZM with the differential drive convention of ``docs/compact-model.md`` §6.

    ``V_drive = V(RF_P) - V(RF_N)`` and ``E_out/E_in = sin(pi*V_drive/(2*V_pi)) * loss *
    exp(+j*phase)``: 0 V is the null, a drive of ``x*V_pi`` gives the odd field
    ``sin(pi*x/2)`` that carries the operand's sign as a 0/pi phase, and ``x`` spans
    ``[-1, 1]``, i.e. ``±V_pi``. The solved kernel evaluates the module at the single point
    ``V_drive = V_pi``, where the field transmission is 1 and only loss and phase remain:
    that is an evaluation point, not a bias held under the swing.
    """
    wavelength = float(wavelength_um if wavelength_um is not None else cfg.wavelengths_um[0])
    loss = mzm_loss(cfg)
    nodes = ["OptIn_re", "OptIn_im", "OptOut_re", "OptOut_im"]
    body = [
        "`include \"disciplines.vams\"",
        "",
        *_comment(
            f"{MZM_MODULE} - TFLN push-pull MZM, V_pi = {cfg.v_pi:.3f} V, "
            f"{cfg.mod_insertion_db:.2f} dB insertion + {cfg.taper_loss_db:.2f} dB taper, "
            f"{cfg.mod_length_um:.0f} um arms, default line {wavelength:.3f} um."
        ),
        *_comment(OPTICAL_NOTE),
        *_comment(
            "Drive convention (docs/compact-model.md 6): RF_P/RF_N are one differential "
            "pair, V_drive = V(RF_P) - V(RF_N), 50 ohm single-ended reference on each "
            "terminal. E_out/E_in = sin(pi*V_drive/(2*V_pi)): 0 V is the null, and an "
            "operand x in [-1, 1] is a drive of x*V_pi around it (+/-V_pi at the ends). "
            "The solved S-matrix evaluates this module at the one point V_drive = V_pi, "
            "where the field transmission is 1 and only loss and phase remain; that is "
            "an evaluation point, not a bias held under the swing."
        ),
        *_comment(
            "Frequency-flat by construction: no electro-optic bandwidth, no chirp and no "
            "bias-dependent V_pi. Set lambda_um per instance to place the module on a "
            "comb line."
        ),
        *_comment(
            "Arm phase mirrors smodels.mzm_transfer line for line, including its 1e-6 on "
            "the wavelength denominator, so this module matches the chip S-matrix. Read "
            "the absolute phase as a pipeline reference, not a calibrated delay - "
            "docs/compact-model.md 5.2 states the ideal 2*pi*n_eff*L/lambda."
        ),
        *_comment(COMPILED_NOTE),
        "",
        f"module {MZM_MODULE}(OptIn_re, OptIn_im, OptOut_re, OptOut_im, RF_P, RF_N);",
        "  inout OptIn_re, OptIn_im, OptOut_re, OptOut_im, RF_P, RF_N;",
        "  electrical OptIn_re, OptIn_im, OptOut_re, OptOut_im, RF_P, RF_N;",
        f"  parameter real v_pi_v = {_num(cfg.v_pi)};  // v_pi_l/mod_length_mm*10",
        f"  parameter real loss = {_num(loss)};  // "
        f"10^(-({cfg.mod_insertion_db:.2f}+{cfg.taper_loss_db:.2f})/20)",
        f"  parameter real n_eff = {_num(cfg.n_eff)};",
        f"  parameter real mod_length_um = {_num(cfg.mod_length_um)};",
        f"  parameter real lambda_um = {_num(wavelength)};",
        "  real ph;",
        "",
        "  analog begin",
        f"    ph = {_num(2.0 * np.pi)}*n_eff*mod_length_um/(lambda_um*{_num(1e-6)}*{_num(1e-6)});",
        f"    V(OptOut_re) <+ loss*(sin({_num(np.pi / 2.0)}*(V(RF_P) - V(RF_N))/v_pi_v)"
        "*(cos(ph)*V(OptIn_re) - sin(ph)*V(OptIn_im)));",
        f"    V(OptOut_im) <+ loss*(sin({_num(np.pi / 2.0)}*(V(RF_P) - V(RF_N))/v_pi_v)"
        "*(sin(ph)*V(OptIn_re) + cos(ph)*V(OptIn_im)));",
        "  end",
        "endmodule",
        "",
    ]
    return "\n".join(body)


def photodiode_module(cfg) -> str:
    """Baseline on-die Ge photodiode: optical field in, photocurrent and C_j at P/N.

    One instance is one photodiode; a balanced pair is two instances on the hybrid's
    ``PD_POS`` and ``PD_NEG`` nodes. The optical input pairs follow ``OPTICAL_NOTE``:
    ``V(OptIn_re)^2 + V(OptIn_im)^2`` is the optical power in W. ``P`` and ``N`` are the
    detector pad terminals. The branch current is

    ``I = responsivity*P_opt + i_dark + c_j * d/dt V(P,N)``

    with the baseline figures from ``photodiode.baseline``: responsivity from the drawn
    14 x 4.8 um absorber, total capacitance including the pad, and bulk-plus-perimeter
    dark current. The capacitance is constant at the baseline bias; the depletion-width
    voltage dependence and the diode's series resistance are not modelled.
    """
    model = photodiode_model.baseline(cfg)
    responsivity = float(model["responsivity_a_per_w"])
    capacitance_f = float(model["total_capacitance_ff"]) * 1e-15
    dark_a = float(model["dark_current_na"]) * 1e-9
    wavelength = float(model["inputs"]["wavelength_um"])
    nodes = ["OptIn_re", "OptIn_im", "P", "N"]
    body = [
        "`include \"disciplines.vams\"",
        "",
        *_comment(
            f"{PHOTODIODE_MODULE} - baseline on-die Ge photodiode, "
            f"responsivity {responsivity:.4f} A/W, total capacitance "
            f"{model['total_capacitance_ff']:.2f} fF, dark current "
            f"{model['dark_current_na']:.2f} nA at {model['inputs']['bias_v']:.1f} V."
        ),
        *_comment(OPTICAL_NOTE),
        *_comment(
            "One instance is one photodiode; a balanced pair is two instances on the "
            "hybrid's PD_POS and PD_NEG nodes. P and N are the detector pad terminals. "
            "Branch current I(P,N) = responsivity*P_opt + i_dark + c_j*d/dt V(P,N)."
        ),
        *_comment(
            "Baseline approximation from the drawn 14 x 4.8 um absorber and the material "
            "card, not a measured or solved device: C_j is constant at the baseline bias, "
            "the depletion-width voltage dependence is absent, and no series resistance "
            "is modelled."
        ),
        *_comment(COMPILED_NOTE),
        "",
        f"module {PHOTODIODE_MODULE}({', '.join(nodes)});",
        *_declaration("inout", nodes),
        *_declaration("electrical", nodes),
        f"  parameter real responsivity = {_num(responsivity)};  // A/W, baseline",
        f"  parameter real c_j = {_num(capacitance_f)};  // F, total C_j incl. pad, at the baseline bias",
        f"  parameter real i_dark = {_num(dark_a)};  // A, bulk + perimeter dark current",
        f"  parameter real lambda_um = {_num(wavelength)};  // centre comb line the baseline uses",
        "  real p_opt;",
        "",
        "  analog begin",
        "    p_opt = V(OptIn_re)*V(OptIn_re) + V(OptIn_im)*V(OptIn_im);",
        "    I(P, N) <+ responsivity*p_opt + i_dark + c_j*ddt(V(P, N));",
        "  end",
        "endmodule",
        "",
    ]
    return "\n".join(body)


def provenance(cfg, chip_npz: str | Path | None = None) -> dict[str, Any]:
    """What the modules were generated from, for the bundle's ``portal_manifest.json``.

    Sources only: an ``.osdi`` is one ``openvaf`` build for one platform, so a bundle that
    carried one would ship a stale binary to every other machine. These numbers let a
    recipient check a module they compiled against the ``chip_smatrix.npz`` it came from.
    """
    from .bundle import sha256  # local: the bundler is the only caller of this function

    source = Path(chip_npz) if chip_npz is not None else cfg.path("chip_npz")
    if not source.exists():
        raise VerilogAError(
            f"chip S-matrix not found: {source} (run `pta layout` or `pta all` first)"
        )
    freqs_hz, ports, s_matrix, _ = io.load_smatrix(source)
    wavelengths_nm = 299792458.0 / np.asarray(freqs_hz, dtype=float) * 1e9
    lines = int(np.asarray(s_matrix).shape[0])
    return {
        "generator": f"python -m pta veriloga (sources under {VERILOGA_DIR}/)",
        "sources": [
            f"{VERILOGA_DIR}/{NETWORK_MODULE}.va",
            f"{VERILOGA_DIR}/{HYBRID_MODULE}.va",
            f"{VERILOGA_DIR}/{MZM_MODULE}.va",
            f"{VERILOGA_DIR}/{PHOTODIODE_MODULE}.va",
        ],
        "compiled": (
            "none shipped: an .osdi is one platform's openvaf build, so compile each .va "
            "where it runs (`openvaf <module>.va`, then `pre_osdi <module>.osdi`)"
        ),
        "chip_smatrix": {
            "file": source.name,
            "bytes": source.stat().st_size,
            "sha256": sha256(source),
            "ports": int(len(ports)),
            "lines": lines,
        },
        "comb_lines_nm": [round(float(value), 3) for value in wavelengths_nm],
        "network_modules": [f"{NETWORK_MODULE}_l{line}" for line in range(lines)],
        "parameters": {
            "v_pi_v": float(cfg.v_pi),
            "mod_insertion_db": float(cfg.mod_insertion_db),
            "taper_loss_db": float(cfg.taper_loss_db),
            "mzm_loss": mzm_loss(cfg),
            "hybrid_excess_db": float(cfg.hybrid_excess_db),
            "hybrid_amp": hybrid_coefficients(cfg),
            "n_eff": float(cfg.n_eff),
            "mod_length_um": float(cfg.mod_length_um),
            "photodiode_module": PHOTODIODE_MODULE,
            "photodiode": photodiode_model.baseline(cfg),
        },
    }


def export(cfg, out_dir: str | Path | None = None, chip_npz: str | Path | None = None) -> list[Path]:
    """Write the network, hybrid, MZM and photodiode modules; return them in that order.

    Reads ``chip_smatrix.npz`` for the network, so it needs no solve, and takes every other
    number from ``AcceleratorConfig``.
    """
    source = Path(chip_npz) if chip_npz is not None else cfg.path("chip_npz")
    if not source.exists():
        raise VerilogAError(
            f"chip S-matrix not found: {source} (run `pta layout` or `pta all` first)"
        )
    freqs_hz, ports, s_matrix, meta = io.load_smatrix(source)
    wavelengths_nm = 299792458.0 / np.asarray(freqs_hz, dtype=float) * 1e9
    chip = str(meta.get("chip", "PTA_GOLDEN_BUILD"))

    directory = Path(out_dir) if out_dir is not None else source.parent / VERILOGA_DIR
    directory.mkdir(parents=True, exist_ok=True)
    written = [
        (
            f"{NETWORK_MODULE}.va",
            network_modules(ports, s_matrix, wavelengths_nm, chip=chip),
        ),
        (f"{HYBRID_MODULE}.va", hybrid_module(cfg)),
        (f"{MZM_MODULE}.va", mzm_module(cfg)),
        (f"{PHOTODIODE_MODULE}.va", photodiode_module(cfg)),
    ]
    paths = []
    for filename, text in written:
        path = directory / filename
        # newline="\n" keeps the bytes identical on every platform: the default rewrites
        # every line break to CRLF on Windows, so the same config produced different files.
        path.write_text(text, encoding="utf-8", newline="\n")
        paths.append(path)
    return paths


def _sha256(path: Path) -> str:
    from .bundle import sha256  # local: the bundler is the only other user of this hash

    return sha256(path)


def read_build_record(directory: str | Path) -> dict[str, dict[str, Any]]:
    """The recorded builds in ``directory``, keyed by module name (empty when unrecorded)."""
    path = Path(directory) / BUILD_RECORD
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:  # a hand-edited or truncated record is no record at all
        return {}
    modules = payload.get("modules") if isinstance(payload, dict) else None
    return modules if isinstance(modules, dict) else {}


def write_build_record(
    directory: str | Path, entries: dict[str, dict[str, Any]]
) -> Path:
    """Write the build record; LF, so the same compile gives the same bytes everywhere."""
    directory = Path(directory)
    path = directory / BUILD_RECORD
    payload = {"schema": "pta.veriloga.build.v1", "modules": entries}
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return path


def compile_modules(
    cfg,
    out_dir: str | Path | None = None,
    chip_npz: str | Path | None = None,
    openvaf: str | Path | None = None,
) -> list[Path]:
    """Write the sources, compile each with ``openvaf`` and record the hash it came from.

    The record is the point: a later :func:`stale_builds` can then tell that a ``.osdi`` was
    built from different text, which no timestamp reliably says -- regenerating a module
    with identical content moves its mtime too.
    """
    sources = export(cfg, out_dir=out_dir, chip_npz=chip_npz)
    directory = sources[0].parent
    tool = find_openvaf(openvaf)
    environment = linker_environment()
    records = read_build_record(directory)
    built: list[Path] = []
    for source in sources:
        completed = subprocess.run(
            [str(tool), source.name],
            cwd=directory,
            env=environment,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip().splitlines()
            raise VerilogAError(
                f"openvaf failed on {source.name}: {detail[-1] if detail else 'no output'}"
            )
        osdi = source.with_suffix(".osdi")
        if not osdi.exists():
            raise VerilogAError(f"openvaf wrote no {osdi.name} for {source.name}")
        records[source.stem] = {
            "source": source.name,
            "source_bytes": source.stat().st_size,
            "source_sha256": _sha256(source),
            "osdi": osdi.name,
            "osdi_bytes": osdi.stat().st_size,
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "openvaf": Path(tool).name,
        }
        built.append(osdi)
    write_build_record(directory, records)
    return built


def stale_builds(directory: str | Path) -> list[str]:
    """One message per compiled module whose ``.osdi`` does not belong to its ``.va``.

    Unrecorded binaries count as stale: nothing on disk ties them to a source, so they
    cannot be trusted any more than an old one can.
    """
    directory = Path(directory)
    records = read_build_record(directory)
    problems: list[str] = []
    for source in sorted(directory.glob("*.va")):
        osdi = source.with_suffix(".osdi")
        if not osdi.exists():
            continue
        recorded = records.get(source.stem)
        if not isinstance(recorded, dict) or not recorded.get("source_sha256"):
            problems.append(
                f"{osdi.name} has no build record: rebuild it with `pta veriloga --compile`"
            )
            continue
        current = _sha256(source)
        if recorded["source_sha256"] != current:
            problems.append(
                f"{osdi.name} was compiled from {recorded['source_sha256'][:12]} but "
                f"{source.name} is now {current[:12]}: rebuild it with `pta veriloga --compile`"
            )
    return problems


__all__ = [
    "BUILD_RECORD",
    "HYBRID_MODULE",
    "MZM_MODULE",
    "NETWORK_MODULE",
    "PHOTODIODE_MODULE",
    "VERILOGA_DIR",
    "VerilogAError",
    "compile_modules",
    "export",
    "find_openvaf",
    "hybrid_coefficients",
    "hybrid_module",
    "linker_environment",
    "mzm_loss",
    "mzm_module",
    "network_modules",
    "photodiode_module",
    "provenance",
    "read_build_record",
    "stale_builds",
    "write_build_record",
]
