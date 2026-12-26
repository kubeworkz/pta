"""The emitted Verilog-A has to carry the same numbers as the Python models.

No Verilog-A compiler is installed, so the check is numeric rather than a compile: parse the
emitted ``analog`` block, evaluate its equations with the same stimulus a simulator would
apply, and compare against ``smodels`` and ``chip_smatrix.npz``. The evaluator accepts only
the generated grammar (numbers, parameters, ``V(node)``, + - * /, sin/cos/exp/sqrt), so a
module the generator could not express this way fails instead of being skipped.
"""

from __future__ import annotations

import ast
import math
import re
from collections import defaultdict

import numpy as np
import pytest

from pta import bundle, io, smodels, veriloga
from pta.cli import main
from pta.config import AcceleratorConfig

_FUNCTIONS = {"sin": math.sin, "cos": math.cos, "exp": math.exp, "sqrt": math.sqrt}
_NODE_REF = re.compile(r"V\((\w+)\)")
_ANALOG = re.compile(r"analog begin\n(.*?)\n  end", re.S)
_ASSIGN = re.compile(r"^\s*([A-Za-z_]\w*)\s*=\s*(.+);$")
_CONTRIBUTE = re.compile(r"^\s*V\((\w+)\)\s*<\+\s*(.+);$")
_PARAMETER = re.compile(r"^\s*parameter real (\w+) = ([^;]+);")


def _module_body(text: str, module: str) -> str:
    match = re.search(rf"module {module}\(.*?\);\n(.*?)\nendmodule", text, re.S)
    assert match, f"{module} is not in the generated text"
    return match.group(1)


def _parameters(body: str) -> dict[str, float]:
    values = {}
    for line in body.splitlines():
        match = _PARAMETER.match(line)
        if match:
            values[match.group(1)] = float(match.group(2))
    return values


def _walk(node, environment):
    if isinstance(node, ast.Expression):
        return _walk(node.body, environment)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return environment[node.id]
    if isinstance(node, ast.Subscript):
        assert isinstance(node.value, ast.Name) and node.value.id == "V"
        return environment["V"][node.slice.value]
    if isinstance(node, ast.UnaryOp):
        operand = _walk(node.operand, environment)
        return -operand if isinstance(node.op, ast.USub) else operand
    if isinstance(node, ast.BinOp):
        left, right = _walk(node.left, environment), _walk(node.right, environment)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        assert isinstance(node.op, ast.Div), ast.dump(node)
        return left / right
    if isinstance(node, ast.Call):
        assert isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS, ast.dump(node)
        return _FUNCTIONS[node.func.id](*[_walk(arg, environment) for arg in node.args])
    raise AssertionError(f"the generated expression uses unsupported syntax: {ast.dump(node)}")


def _evaluate(
    text: str,
    module: str,
    stimulus: dict[str, float] | None = None,
    parameters: dict[str, float] | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Evaluate one module's ``analog`` block.

    Returns the value driven onto each node and the local variables the block computed, so a
    test can inspect an intermediate like the MZM arm phase.
    """
    body = _module_body(text, module)
    analog = _ANALOG.search(body)
    assert analog, f"{module} has no analog block"
    environment = {
        "V": defaultdict(float, stimulus or {}),
        **{**_parameters(body), **(parameters or {})},
    }
    nodes: dict[str, float] = defaultdict(float)
    for statement in analog.group(1).splitlines():
        contribution = _CONTRIBUTE.match(statement)
        if contribution:
            expression = _NODE_REF.sub(r"V['\1']", contribution.group(2))
            nodes[contribution.group(1)] += _walk(ast.parse(expression, mode="eval"), environment)
            continue
        assignment = _ASSIGN.match(statement)
        if assignment:
            expression = _NODE_REF.sub(r"V['\1']", assignment.group(2))
            environment[assignment.group(1)] = _walk(
                ast.parse(expression, mode="eval"), environment
            )
    return dict(nodes), environment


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


def test_network_modules_reproduce_the_stored_chip_smatrix():
    """Every emitted element is the npz number, including the sign of the imaginary part."""
    drivers = ["COMB_LO_IN_0", "COMB_SIG_IN_0_0"]
    detectors = ["PD_POS_0", "PD_NEG_0"]
    ports = drivers + detectors
    generator = np.random.default_rng(7)
    s_matrix = np.round(
        generator.normal(size=(2, 4, 4)) + 1j * generator.normal(size=(2, 4, 4)), 5
    )
    # A detector with no path in must be driven to zero, not left out of the module.
    s_matrix[0, 3, :] = 0.0
    text = veriloga.network_modules(ports, s_matrix, [1545.0, 1555.0])
    rows = [ports.index(port) for port in detectors]
    columns = [ports.index(port) for port in drivers]

    for line in range(2):
        module = f"{veriloga.NETWORK_MODULE}_l{line}"
        recovered = np.zeros((len(detectors), len(drivers)), dtype=complex)
        for column, port in enumerate(drivers):
            real, _ = _evaluate(text, module, {f"{port}_re": 1.0})
            imaginary, _ = _evaluate(text, module, {f"{port}_im": 1.0})
            recovered[:, column] = [
                complex(real[f"{name}_re"], real[f"{name}_im"]) for name in detectors
            ]
            # Driving the imaginary part must mix back with the opposite sign.
            assert [imaginary[f"{name}_re"] for name in detectors] == pytest.approx(
                -s_matrix[line, rows, columns[column]].imag, abs=1e-12
            )
            assert [imaginary[f"{name}_im"] for name in detectors] == pytest.approx(
                s_matrix[line, rows, columns[column]].real, abs=1e-12
            )
            # A driven port is read, never forced: it stays free for the netlist's source.
            assert not any(name.split("_")[0] == "COMB" for name in real)
        assert np.array_equal(recovered, s_matrix[line][np.ix_(rows, columns)])


def test_hybrid_module_matches_smodels(small_cfg):
    text = veriloga.hybrid_module(small_cfg)
    parameters = _parameters(_module_body(text, veriloga.HYBRID_MODULE))
    assert parameters["amp"] == pytest.approx(veriloga.hybrid_coefficients(small_cfg))
    assert parameters["amp"] == pytest.approx(
        10.0 ** (-small_cfg.hybrid_excess_db / 20.0) / np.sqrt(2.0)
    )

    # The DataModel holds its S-matrix flattened; ``keys`` maps each (in@0, out@0) pair to
    # its row, so the comparison reads the model's own numbers without re-deriving them.
    model = smodels.hybrid_model(small_cfg, np.array([193.0e12]))
    flat = np.asarray(model.s_array)
    elements = {key: flat[row] for key, row in model.keys.items()}
    for source in ("SIG_IN", "LO_IN"):
        for part, stimulus in (("re", 1.0), ("im", 1.0)):
            nodes, _ = _evaluate(
                text, veriloga.HYBRID_MODULE, {f"{source}_{part}": stimulus}
            )
            for target in ("PD_POS", "PD_NEG"):
                expected = elements[(f"{source}@0", f"{target}@0")][0]
                gained = complex(nodes[f"{target}_re"], nodes[f"{target}_im"])
                if part == "re":
                    assert gained == pytest.approx(expected)
                else:
                    assert gained == pytest.approx(1j * expected)


def test_mzm_module_matches_smodels(small_cfg):
    """The drive law, the loss and the arm phase are the smodels numbers.

    Amplitude is compared through ``smodels.mzm_transfer`` directly. The phase is compared
    as the constant the module computes, not through ``cos``/``sin`` of the smodels result:
    at the configured 5 mm arms that phase is ~4e16 rad, past the range where a double can
    reduce an angle, so its sine depends on evaluation order. ``docs/compact-model.md`` §5.2
    records the discrepancy against the ideal ``2*pi*n_eff*L/lambda``.
    """
    text = veriloga.mzm_module(small_cfg)
    parameters = _parameters(_module_body(text, veriloga.MZM_MODULE))
    assert parameters["v_pi_v"] == pytest.approx(small_cfg.v_pi)
    assert parameters["loss"] == pytest.approx(veriloga.mzm_loss(small_cfg))

    freqs_hz = 299792458.0 / np.asarray(small_cfg.wavelengths_um) / 1e-6
    voltages = np.array([0.0, 0.5, small_cfg.v_pi, 1.5 * small_cfg.v_pi, 2.0 * small_cfg.v_pi])

    for line, wavelength in enumerate(small_cfg.wavelengths_um):
        per_line = dict(parameters, lambda_um=float(wavelength))
        assert per_line["lambda_um"] * 1e-6 == pytest.approx(299792458.0 / freqs_hz[line])
        expected_phase = 2.0 * np.pi * small_cfg.n_eff * small_cfg.mod_length_um / (
            (299792458.0 / freqs_hz[line]) * 1e-6
        )
        # smodels takes a frequency grid and one voltage array, so ask it for one line.
        expected = smodels.mzm_transfer(small_cfg, voltages, freqs_hz[line : line + 1])
        for voltage, target in zip(voltages, expected):
            nodes, locals_ = _evaluate(
                text,
                veriloga.MZM_MODULE,
                {"OptIn_re": 1.0, "RF_P": voltage},
                parameters=per_line,
            )
            gained = complex(nodes["OptOut_re"], nodes["OptOut_im"])
            assert abs(gained) == pytest.approx(abs(target), rel=1e-15)
            assert locals_["ph"] == pytest.approx(expected_phase, rel=1e-12)

    # The settled convention: a drive of +-V_pi is the odd field +-1, so an operand's sign
    # arrives as a 0/pi phase, and the kernel the layout solves uses +V_pi.
    at_evaluation_point, _ = _evaluate(
        text, veriloga.MZM_MODULE, {"OptIn_re": 1.0, "RF_P": small_cfg.v_pi},
        parameters=dict(parameters, lambda_um=float(small_cfg.wavelengths_um[0])),
    )
    assert abs(
        complex(at_evaluation_point["OptOut_re"], at_evaluation_point["OptOut_im"])
    ) == pytest.approx(
        veriloga.mzm_loss(small_cfg)
    )


def test_differential_drive_reads_rf_p_minus_rf_n(small_cfg):
    """``V_drive = V(RF_P) - V(RF_N)``: a common-mode push leaves the field unchanged."""
    text = veriloga.mzm_module(small_cfg)
    parameters = _parameters(_module_body(text, veriloga.MZM_MODULE))
    overrides = dict(parameters, lambda_um=float(small_cfg.wavelengths_um[0]))

    baseline, _ = _evaluate(
        text, veriloga.MZM_MODULE, {"OptIn_re": 1.0}, parameters=overrides
    )
    common_mode, _ = _evaluate(
        text,
        veriloga.MZM_MODULE,
        {"OptIn_re": 1.0, "RF_P": 2.0, "RF_N": 2.0},
        parameters=overrides,
    )
    assert complex(common_mode["OptOut_re"], common_mode["OptOut_im"]) == pytest.approx(
        complex(baseline["OptOut_re"], baseline["OptOut_im"])
    )


def test_cli_writes_the_modules_beside_the_chip_npz(tmp_path, monkeypatch, capsys):
    ports = ["COMB_LO_IN_0", "PD_POS_0"]
    _save_chip(
        tmp_path / "artifacts" / "chip_smatrix.npz",
        ports,
        np.array([299792458.0 / 1.55e-6, 299792458.0 / 1.555e-6]),
        np.eye(2, dtype=complex) * 0.9,
    )
    monkeypatch.chdir(tmp_path)

    assert main(["veriloga"]) == 0

    directory = tmp_path / "artifacts" / veriloga.VERILOGA_DIR
    assert sorted(path.name for path in directory.glob("*.va")) == [
        "pta_chip_network.va",
        "pta_homodyne_hybrid.va",
        "pta_mzm.va",
        "pta_photodiode.va",
    ]
    text = (directory / "pta_chip_network.va").read_text(encoding="utf-8")
    assert "module pta_chip_network_l0(" in text
    assert "module pta_chip_network_l1(" in text
    # LF everywhere: Windows text mode would otherwise rewrite each break to CRLF, and the
    # same config has to produce the same bytes on Windows and Linux.
    for path in directory.glob("*.va"):
        assert b"\r" not in path.read_bytes(), path.name
    captured = capsys.readouterr()
    assert "verilog-a       4 file(s)" in captured.out

    # Plain ``pta bundle`` leaves them out, like the Touchstone files; ``--veriloga`` is the
    # opt-in, and the test below covers what that packs.
    assert main(["bundle"]) == 0
    import zipfile

    with zipfile.ZipFile(tmp_path / "dist" / "pta_portal_bundle.zip") as archive:
        assert not any(name.startswith("veriloga/") for name in archive.namelist())


def test_bundle_veriloga_packs_the_sources_and_their_provenance(tmp_path, monkeypatch, capsys):
    """``pta bundle --veriloga`` carries the three ``.va`` sources and where they came from.

    Sources only: an ``.osdi``/``.lib``/``.exp`` is one platform's openvaf build, so packing
    the ones already in ``artifacts/veriloga/`` would ship a stale binary to everyone else.
    """
    import json
    import zipfile

    chip = tmp_path / "artifacts" / "chip_smatrix.npz"
    _save_chip(
        chip,
        ["COMB_LO_IN_0", "PD_POS_0"],
        np.array([299792458.0 / 1.55e-6, 299792458.0 / 1.555e-6]),
        np.eye(2, dtype=complex) * 0.9,
    )
    directory = tmp_path / "artifacts" / veriloga.VERILOGA_DIR
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("pta_mzm.osdi", "pta_mzm.lib", "pta_mzm.exp"):
        (directory / name).write_bytes(b"\x00an older build")
    monkeypatch.chdir(tmp_path)

    assert main(["bundle", "--veriloga"]) == 0

    with zipfile.ZipFile(tmp_path / "dist" / "pta_portal_bundle.zip") as archive:
        names = sorted(archive.namelist())
        mzm = archive.read("veriloga/pta_mzm.va").decode("utf-8")
    sources = [name for name in names if name.startswith("veriloga/")]
    assert sources == [
        "veriloga/pta_chip_network.va",
        "veriloga/pta_homodyne_hybrid.va",
        "veriloga/pta_mzm.va",
        "veriloga/pta_photodiode.va",
    ]
    assert "module pta_mzm(" in mzm
    assert not any(name.endswith((".osdi", ".lib", ".exp")) for name in names)

    manifest = json.loads((tmp_path / "dist" / "portal_manifest.json").read_text())
    provenance = manifest["veriloga"]
    assert provenance["sources"] == sources
    assert provenance["chip_smatrix"]["file"] == "chip_smatrix.npz"
    assert provenance["chip_smatrix"]["sha256"] == bundle.sha256(chip)
    assert provenance["network_modules"] == ["pta_chip_network_l0", "pta_chip_network_l1"]
    assert provenance["parameters"]["v_pi_v"] == pytest.approx(AcceleratorConfig().v_pi)
    # Every packed file is listed where the zip holds it, so nothing is unaccounted for.
    listed = [entry["name"] for entry in manifest["files"]]
    assert sorted(set(names) - set(listed)) == ["README_UPLOAD.md", "portal_manifest.json"]
    captured = capsys.readouterr()
    assert "veriloga: 4 source(s)" in captured.out


def test_a_compiled_module_is_stale_when_its_source_moves(tmp_path):
    """The record holds the source hash, so a rebuilt source is caught without a timestamp."""
    source = tmp_path / "pta_mzm.va"
    source.write_text(veriloga.mzm_module(AcceleratorConfig()), encoding="utf-8", newline="\n")
    (tmp_path / "pta_mzm.osdi").write_bytes(b"\x00compiled earlier")

    # A binary nobody can attribute is the case that went unnoticed for four hours.
    assert veriloga.stale_builds(tmp_path) == [
        "pta_mzm.osdi has no build record: rebuild it with `pta veriloga --compile`"
    ]

    veriloga.write_build_record(
        tmp_path, {"pta_mzm": {"source_sha256": bundle.sha256(source)}}
    )
    assert veriloga.stale_builds(tmp_path) == []

    # Rewriting the module with different numbers does not touch the record: that is
    # exactly the drift this has to catch, and an mtime check would miss it once a save
    # rewrites both files.
    source.write_text(
        veriloga.mzm_module(AcceleratorConfig(v_pi_l=3.0)), encoding="utf-8", newline="\n"
    )
    problems = veriloga.stale_builds(tmp_path)
    assert len(problems) == 1
    assert problems[0].startswith("pta_mzm.osdi was compiled from ")
    assert "but pta_mzm.va is now " in problems[0]
    assert "pta veriloga --compile" in problems[0]


def test_cli_warns_about_a_stale_compile_and_still_writes_the_sources(
    tmp_path, monkeypatch, capsys
):
    ports = ["COMB_LO_IN_0", "PD_POS_0"]
    _save_chip(
        tmp_path / "artifacts" / "chip_smatrix.npz",
        ports,
        np.array([299792458.0 / 1.55e-6]),
        np.eye(2, dtype=complex) * 0.9,
    )
    monkeypatch.chdir(tmp_path)
    directory = tmp_path / "artifacts" / veriloga.VERILOGA_DIR

    assert main(["veriloga"]) == 0
    assert "warning" not in capsys.readouterr().err

    # A binary compiled from the sources that are there now is quiet ...
    (directory / "pta_mzm.osdi").write_bytes(b"\x00compiled earlier")
    veriloga.write_build_record(
        directory, {"pta_mzm": {"source_sha256": bundle.sha256(directory / "pta_mzm.va")}}
    )
    assert main(["veriloga"]) == 0
    assert "warning" not in capsys.readouterr().err

    # ... and a source edited afterwards is loud, without failing a run that wrote it.
    assert main(["veriloga", "--set", "v_pi_l=3.0"]) == 0
    captured = capsys.readouterr()
    assert "pta: warning: 1 compiled module(s) do not match their sources:" in captured.err
    assert "pta_mzm.osdi was compiled from " in captured.err
    assert "pta veriloga --compile" in captured.err
    assert "pta: error" not in captured.err
    assert (directory / "pta_mzm.va").exists()


def test_bundle_veriloga_warns_about_a_stale_compile(tmp_path, monkeypatch, capsys):
    """``pta bundle --veriloga`` rewrites the sources, so it warns exactly like ``pta veriloga``.

    The zip carries sources only, so a stale ``.osdi`` beside them would otherwise stay
    unnoticed until the next ``pta veriloga`` -- and the warning must not change what is
    packed or fail the run.
    """
    import zipfile

    _save_chip(
        tmp_path / "artifacts" / "chip_smatrix.npz",
        ["COMB_LO_IN_0", "PD_POS_0"],
        np.array([299792458.0 / 1.55e-6]),
        np.eye(2, dtype=complex) * 0.9,
    )
    directory = tmp_path / "artifacts" / veriloga.VERILOGA_DIR
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "pta_mzm.osdi").write_bytes(b"\x00compiled earlier")
    monkeypatch.chdir(tmp_path)

    assert main(["bundle", "--veriloga"]) == 0
    captured = capsys.readouterr()
    assert "pta: warning: 1 compiled module(s) do not match their sources:" in captured.err
    assert "pta_mzm.osdi has no build record" in captured.err
    assert "pta: error" not in captured.err

    # Recorded against the sources just written: quiet, and the archive is unchanged.
    sources = [
        "veriloga/pta_chip_network.va",
        "veriloga/pta_homodyne_hybrid.va",
        "veriloga/pta_mzm.va",
        "veriloga/pta_photodiode.va",
    ]
    veriloga.write_build_record(
        directory, {"pta_mzm": {"source_sha256": bundle.sha256(directory / "pta_mzm.va")}}
    )
    assert main(["bundle", "--veriloga"]) == 0
    assert "warning" not in capsys.readouterr().err
    with zipfile.ZipFile(tmp_path / "dist" / "pta_portal_bundle.zip") as archive:
        packed = sorted(name for name in archive.namelist() if name.startswith("veriloga/"))
    assert packed == sources

    # A source that moves after the record is loud, and still nothing binary is packed.
    assert main(["bundle", "--veriloga", "--set", "v_pi_l=3.0"]) == 0
    captured = capsys.readouterr()
    assert "pta: warning: 1 compiled module(s)" in captured.err
    assert "pta_mzm.osdi was compiled from " in captured.err
    with zipfile.ZipFile(tmp_path / "dist" / "pta_portal_bundle.zip") as archive:
        names = archive.namelist()
    assert sorted(name for name in names if name.startswith("veriloga/")) == sources
    assert not any(name.endswith((".osdi", ".lib", ".exp")) for name in names)


def test_compile_names_where_to_get_openvaf(tmp_path, monkeypatch, capsys):
    _save_chip(
        tmp_path / "artifacts" / "chip_smatrix.npz",
        ["COMB_LO_IN_0", "PD_POS_0"],
        np.array([299792458.0 / 1.55e-6]),
        np.eye(2, dtype=complex) * 0.9,
    )
    monkeypatch.chdir(tmp_path)

    assert main(["veriloga", "--compile", "--openvaf", str(tmp_path / "no-openvaf")]) == 1

    captured = capsys.readouterr()
    assert "openvaf not found at " in captured.err
    assert "openvaf.semimod.de" in captured.err
    assert "Traceback" not in captured.err


def test_missing_chip_npz_names_the_command_that_writes_it(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["veriloga"]) == 1
    assert "run `pta layout` or `pta all` first" in capsys.readouterr().err


def test_config_values_reach_the_modules(small_cfg):
    """Values are read from the config, not hard-coded: a different ``v_pi_l`` changes the module."""
    heavy = small_cfg.with_overrides(v_pi_l=5.0, hybrid_excess_db=1.0)
    mzm = veriloga.mzm_module(heavy)
    hybrid = veriloga.hybrid_module(heavy)
    assert _parameters(_module_body(mzm, veriloga.MZM_MODULE))["v_pi_v"] == pytest.approx(
        heavy.v_pi
    )
    assert heavy.v_pi == pytest.approx(2.0 * small_cfg.v_pi)
    assert _parameters(_module_body(hybrid, veriloga.HYBRID_MODULE))["amp"] == pytest.approx(
        10.0 ** (-1.0 / 20.0) / np.sqrt(2.0)
    )
