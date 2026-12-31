from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from conftest import CONFIG_PATH, backticked, doc_section
from pta import io, layout
from pta.cli import main
from pta.config import load_config
from pta.core import build_core
from pta.pipeline import CoreTargetError, ingest_core, run_pipeline


def test_chip_ports_and_blocks(pipeline_result, small_cfg):
    expected_ports = small_cfg.N * small_cfg.K + 3 * small_cfg.N
    assert len(pipeline_result.layout_result.ports) == expected_ports
    for name in pipeline_result.layout_result.ports:
        assert name.startswith(("COMB_SIG_IN_", "COMB_LO_IN_", "PD_POS_", "PD_NEG_"))


def test_core_status_follows_the_backend():
    """Only a solve may claim em_verified, and an unlabelled core is neither label.

    A legacy npz with no ``backend`` key loads as ``unknown``, so it must not be filed
    under ``analytic`` (a model we did not solve) or ``em_verified`` (a solve we do not
    have): it gets its own ``unverified`` status.
    """
    assert layout.core_status("analytic") == "analytic"
    assert layout.core_status("unknown") == "unverified"
    for solved in ("tidy3d", "meep", "fdtd"):
        assert layout.core_status(solved) == "em_verified"


def test_gds_and_json_artifacts_exist(pipeline_result):
    for key in ("core_gds", "chip_gds", "layout", "drc_core", "drc_chip", "verify", "metrics", "core_npz"):
        path = pipeline_result.artifacts[key]
        assert path.exists() and path.stat().st_size > 0


def test_heater_count_matches_the_drawn_heaters(pipeline_result, small_cfg):
    """The heater count must be the TiN trimmers the chip GDS actually draws.

    The count drives the thermal term of ``metrics.evaluate``: it said 28 for the
    golden layout while the chip drew 36, so the budget understated the tuning power
    and the risk register named a third number for the same hardware. Counting the
    merged layer-(10, 0) components pins the metric to the mask.
    """
    import gdstk

    lib = gdstk.read_gds(pipeline_result.artifacts["chip_gds"])
    root = lib.top_level()[0]
    drawn = root.get_polygons(layer=10, datatype=0, depth=None)
    merged = gdstk.boolean(drawn, [], "or", layer=10, datatype=0)

    rings = small_cfg.N * small_cfg.K
    lo_arms = small_cfg.N
    routes = small_cfg.N * (small_cfg.K + 2)
    assert pipeline_result.metrics["heater_count"] == rings + lo_arms + routes
    assert len(merged) == rings + lo_arms + routes


#: §6's pad table — the pad patterns in the first cell and the count in the second — and the
#: two prose figures around it: the merged layer-(10,0) components and the nets per kind.
_TERMINALS = "## 6. Electrical and thermal terminals"
_PAD_ROW = re.compile(r"^\|\s*(?P<names>[^|]+?)\s*\|\s*(?P<count>\d+)[^|]*\|")
_MERGED = re.compile(r"\((\d+) merged layer-")
_NET_COUNT = re.compile(r"(?P<count>\d+)\s+`(?P<kind>rf_signal|rf_return|thermal|photocurrent)`")


#: The pad families §6's table names, and the count each must hold for a build of that
#: configuration. The formula is checked against a real manifest before it is applied to the
#: table, so a count here cannot be a number the build would not produce.
_PAD_FAMILIES: dict[str, tuple[str, object]] = {
    # Signal and both ground planes of each modulator: RF_P, RF_N and RF_G.
    "RF_": ("RF_", lambda c: 3 * c.N * c.K),
    "PD_": ("PD_", lambda c: 2 * c.N),
    "HEAT_RING_": ("HEAT_RING_", lambda c: c.N * c.K),
    "HEAT_LO_": ("HEAT_LO_", lambda c: c.N),
    "HEAT_ROUTE_": ("HEAT_ROUTE_", lambda c: c.N * (c.K + 2)),
}


def _family(patterns: list[str]) -> tuple[str, object]:
    """Which family a §6 row describes, from the pad names in its first column."""
    for pattern in patterns:
        for prefix, family in _PAD_FAMILIES.items():
            if pattern.startswith(prefix):
                return family
    raise AssertionError(f"§6 names pads of no known family: {patterns}")


def test_section_6_counts_the_pads_and_nets_the_build_produces(cfg, small_cfg, pipeline_result):
    """§6 is where the pad and net counts are written; they have to be the build's counts.

    The counts are tied to the build twice. The formula for each pad family is first checked
    against the small fixture's manifest, by counting the names that carry its prefix — so it
    is the layout's own rule rather than one written here. The number §6 quotes is then that
    formula applied to the shipped configuration, which is the build the table describes; and
    the rows must still sum to the terminals that build would have.
    """
    manifest = json.loads(pipeline_result.artifacts["layout"].read_text())
    names = [terminal["name"] for terminal in manifest["terminals"]]
    kinds = [net["kind"] for net in manifest["nets"]]
    assert len(names) == len(kinds), "the build draws one net per pad"
    section = doc_section(_TERMINALS)

    rows = [match for line in section.splitlines() if (match := _PAD_ROW.match(line))]
    assert rows, "§6 no longer has a pad table with a count column"
    quoted_total = 0
    for row in rows:
        patterns = backticked(row.group("names"))
        assert patterns, f"§6 row names no pad: {row.group(0)!r}"
        quoted = int(row.group("count"))
        prefix, formula = _family(patterns)
        # The build's own count of that family, on the fixture's configuration.
        assert sum(name.startswith(prefix) for name in names) == formula(small_cfg), (
            f"the manifest does not draw {prefix} as {formula(small_cfg)}"
        )
        # The number §6 quotes, on the configuration the table describes.
        assert quoted == formula(cfg), f"§6 says {quoted} {prefix} pads, not {formula(cfg)}"
        quoted_total += quoted
    expected_total = sum(formula(cfg) for _, formula in _PAD_FAMILIES.values())
    assert quoted_total == expected_total, f"§6's rows sum to {quoted_total}, not {expected_total}"

    assert kinds.count("rf_signal") == small_cfg.N * small_cfg.K
    assert kinds.count("rf_return") == 2 * small_cfg.N * small_cfg.K
    assert kinds.count("thermal") == 2 * small_cfg.N * small_cfg.K + 3 * small_cfg.N
    assert kinds.count("photocurrent") == 2 * small_cfg.N
    assert len(kinds) == len(set(names)), "a pad must not carry two nets"
    quoted_kinds = {match["kind"]: int(match["count"]) for match in _NET_COUNT.finditer(section)}
    assert quoted_kinds, "§6 no longer quotes the nets per kind"
    assert quoted_kinds == {
        "rf_signal": cfg.N * cfg.K,
        "rf_return": 2 * cfg.N * cfg.K,
        "thermal": 2 * cfg.N * cfg.K + 3 * cfg.N,
        "photocurrent": 2 * cfg.N,
    }, f"§6 quotes {quoted_kinds} nets"

    merged = _MERGED.search(section)
    assert merged is not None, "§6 no longer quotes the merged layer-(10,0) component count"
    assert int(merged.group(1)) == quoted_kinds["thermal"], (
        "the merged count must be the heater pads"
    )


def test_chip_smatrix_is_reciprocal(pipeline_result, small_cfg):
    path = pipeline_result.artifacts["chip_npz"]
    freqs, ports, matrix, meta = io.load_smatrix(path)
    assert matrix.shape == (small_cfg.K, len(ports), len(ports))
    assert meta["N"] == small_cfg.N
    for k in range(matrix.shape[0]):
        diagonal = np.abs(matrix[k] - matrix[k].T).max()
        assert diagonal < 1e-6


def test_signed_mvm_verification(pipeline_result):
    verification = pipeline_result.verification
    assert verification["passes"] is True
    assert verification["worst_relative_error"] < 0.02
    for line in verification["lines"]:
        assert len(line["measured"]) == len(line["ideal"])
        assert np.all(np.isfinite(line["measured"]))


def test_layout_manifest(pipeline_result):
    manifest = json.loads(pipeline_result.artifacts["layout"].read_text())
    assert manifest["chip"] == "PTA_GOLDEN_BUILD"
    assert manifest["bounds_um"]["width"] > 1000.0
    # MZM->mux (N*K), mux->core (N), core->hybrid (N) and the LO edge route per lane (N).
    assert len(manifest["connections"]) == pipeline_result.cfg.N * pipeline_result.cfg.K + 3 * pipeline_result.cfg.N
    # The surrogate core is not sign-off material, so its status follows the backend:
    # an analytic S-matrix is labelled analytic like every other block in this build.
    core = next(block for block in manifest["blocks"] if block["kind"] == "freeform_core")
    assert manifest["core_backend"] == "analytic"
    assert core["status"] == "analytic"
    assert manifest["model_status"]["freeform_core"] == "analytic"
    assert {block["status"] for block in manifest["blocks"]} == {"analytic"}


def test_lo_ports_are_on_the_right_edge(pipeline_result):
    """Each LO port is launched from the right edge through a declared route to the hybrid."""
    cfg = pipeline_result.cfg
    manifest = json.loads(pipeline_result.artifacts["layout"].read_text())
    x_max = manifest["bounds_um"]["x_max"]
    for i in range(cfg.N):
        port = manifest["ports"][f"COMB_LO_IN_{i}"]
        assert port["center"][0] == pytest.approx(x_max, abs=1e-6)
        assert port["direction"] == pytest.approx(180.0)
    lo_routes = [
        connection
        for connection in manifest["connections"]
        if connection["name"].startswith("ROUTE_LO_")
    ]
    assert len(lo_routes) == cfg.N
    for route in lo_routes:
        assert route["to"].endswith(".LO_IN")


def test_ingested_core_without_density_fails_before_the_layout(tmp_path, cfg):
    """An S-matrix-only core must not be silently given the surrogate geometry."""
    core = build_core(cfg, backend="fdtd")
    core.density = None
    path = core.save(tmp_path / "ingested_without_density.npz")
    with pytest.raises(ValueError, match="no density map"):
        run_pipeline(cfg, core_path=path, run_drc=False)


def test_cli_reports_ingested_core_without_density(tmp_path, cfg, capsys):
    """The CLI must print the density error cleanly instead of a traceback."""
    core = build_core(cfg, backend="fdtd")
    core.density = None
    path = core.save(tmp_path / "ingested_without_density.npz")

    exit_code = main(["design", "--core", str(path), "--out", str(tmp_path / "artifacts")])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.err.startswith("pta: error:")
    assert "no density map" in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""


def _throughput_line(printed: str) -> str:
    """The one summary line that starts with the throughput label."""
    lines = [line for line in printed.splitlines() if line.strip().startswith("throughput")]
    assert len(lines) == 1, f"the summary printed {len(lines)} throughput lines: {lines!r}"
    return lines[0]


def test_the_cli_summary_says_the_throughput_is_a_model_output(
    pipeline_result, capsys
):
    """``pta all`` printed "2.4 TOPS at 25 GBd" as if the rate were a property of the chip.

    The figure is ``2·N²·K·baud`` with ``baud_ghz`` taken from the config, and the rows that
    decide whether the link reaches that rate are TBD in the compact model. The docs gained a
    caveat for exactly this; the one line a user actually reads after running the pipeline had
    none, so it is the last place the number still looked measured.

    Checked here: the summary prints one throughput line, it still carries the model's own
    TOPS and GBd, and it names the figure a model output at the assumed rate rather than a
    measurement.

    Not checked here: the rest of the summary, or whether the rate is reachable — that is the
    TBD rows' question.
    """
    from pta.cli import _print_summary

    _print_summary(pipeline_result)
    line = _throughput_line(capsys.readouterr().out)
    m = pipeline_result.metrics
    assert line.startswith(f"  throughput      {m['tops']:.1f} TOPS at {m['baud_ghz']:.0f} GBd"), (
        f"the summary line no longer leads with the model's figures: {line!r}"
    )
    assert "model output at the assumed rate" in line, (
        f"the summary line no longer says the rate is assumed: {line!r}"
    )
    assert "not a measurement" in line, (
        f"the summary line no longer says it is not a measurement: {line!r}"
    )


def test_the_metrics_command_prints_the_rate_beside_the_throughput(
    tmp_path, monkeypatch, capsys
):
    """``pta metrics`` printed a bare ``"tops": 2.4``: no rate to read it against, no caveat.

    The pipeline summary got a qualifier last time; this command returns before it, so it kept
    the raw JSON. It now carries ``baud_ghz`` beside ``tops`` and one sentence under the block
    saying the TOPS figure is a model output at that rate. Both are required here, so dropping
    either the key or the sentence fails.

    Not checked here: the accuracy of the model or whether the rate is reachable — the TBD
    rows own that question.
    """
    monkeypatch.chdir(tmp_path)

    assert main(["metrics"]) == 0

    out = capsys.readouterr().out
    # Read the object itself rather than splitting on the sentence under test, so the guard
    # still parses the JSON when that sentence is the thing that broke.
    payload, block_end = json.JSONDecoder().raw_decode(out.lstrip())
    after = out.lstrip()[block_end:]
    assert "throughput:" in after, f"nothing follows the JSON block: {after!r}"
    assert payload["baud_ghz"] == pytest.approx(load_config(CONFIG_PATH).baud_ghz), (
        "the printed JSON no longer carries the rate the TOPS figure is computed at"
    )
    line = _throughput_line(out)
    assert line.startswith(
        f"throughput: {payload['tops']:.1f} TOPS at {payload['baud_ghz']:.0f} GBd"
    ), f"the printed line no longer pairs the figure with the rate: {line!r}"
    assert "model output at the assumed rate" in line, (
        f"the printed line no longer says the rate is assumed: {line!r}"
    )
    assert "not a measurement" in line, (
        f"the printed line no longer says it is not a measurement: {line!r}"
    )


def test_cli_reports_missing_core_file(tmp_path, capsys):
    """A --core path that does not exist must fail cleanly, not with a traceback."""
    missing = tmp_path / "does_not_exist.npz"

    exit_code = main(["design", "--core", str(missing), "--out", str(tmp_path / "artifacts")])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.err.startswith("pta: error:")
    assert "core file not found" in captured.err
    assert str(missing) in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""


def test_cli_reports_malformed_core_file(tmp_path, capsys):
    """A file that is not an npz must fail cleanly, not with a traceback."""
    malformed = tmp_path / "malformed.npz"
    malformed.write_text("this is not an npz", encoding="utf-8")

    exit_code = main(["design", "--core", str(malformed), "--out", str(tmp_path / "artifacts")])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.err.startswith("pta: error:")
    assert "cannot read core" in captured.err
    assert "not a valid npz" in captured.err
    assert "allow_pickle" not in captured.err
    assert str(malformed) in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""


def test_cli_reports_unreadable_config(tmp_path, capsys):
    """A directory passed to --config must fail cleanly, not with a traceback."""
    directory = tmp_path / "config_dir"
    directory.mkdir()

    exit_code = main(["design", "--config", str(directory)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.err.startswith("pta: error:")
    assert "cannot read config" in captured.err
    assert "not a readable file" in captured.err
    assert str(directory) in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""


def test_cli_reports_invalid_config(tmp_path, capsys):
    """Valid YAML that fails validation must use the invalid-config branch."""
    invalid = tmp_path / "invalid.yaml"
    invalid.write_text("not_a_real_key: 1\n", encoding="utf-8")

    exit_code = main(["design", "--config", str(invalid)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.err.startswith("pta: error:")
    assert "invalid config" in captured.err
    assert "unknown configuration keys" in captured.err
    assert "not_a_real_key" in captured.err
    assert str(invalid) in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""


def test_cli_reports_set_without_equals(capsys):
    """A --set value without '=' must fail cleanly and name the value."""
    exit_code = main(["design", "--set", "N"])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.err.startswith("pta: error:")
    assert "--set expects key=value" in captured.err
    assert "'N'" in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""


@pytest.mark.parametrize(
    "order",
    [
        ("drc_min_width=1.0", "wg_width=2.0"),
        ("wg_width=2.0", "drc_min_width=1.0"),
    ],
)
def test_cli_accepts_interacting_set_overrides(order, tmp_path, capsys):
    """A pair that is valid together must pass in either argument order."""
    exit_code = main(
        [
            "metrics",
            "--set",
            order[0],
            "--set",
            order[1],
            "--out",
            str(tmp_path / "artifacts"),
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ""
    assert "written:" in captured.out
    # The analytic build has no ingested core, and the printed metrics must say so
    # instead of keeping the count only in metrics.json.
    assert '"port_pads": 0' in captured.out


def test_cli_reports_invalid_set_value(capsys):
    """A known --set key with an invalid value must name the key and value."""
    exit_code = main(["design", "--set", "N=abc"])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.err.startswith("pta: error:")
    assert "--set N=abc" in captured.err
    assert "N must be an integer" in captured.err
    assert "invalid config" not in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""


def test_cli_reports_unknown_set_key(capsys):
    """An unknown --set key must name the key and value, not the config file."""
    exit_code = main(["design", "--set", "no_such_key=1"])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.err.startswith("pta: error:")
    assert "--set no_such_key=1" in captured.err
    assert "unknown configuration key" in captured.err
    assert "'no_such_key'" in captured.err
    assert "invalid config" not in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""


def test_cli_reports_malformed_set_override(capsys):
    """A bad --set value must name itself, not be reported as a config YAML error."""
    exit_code = main(["design", "--set", "N=[unclosed"])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.err.startswith("pta: error:")
    assert "--set" in captured.err
    assert "N=[unclosed" in captured.err
    assert "not valid YAML" in captured.err
    assert "cannot read config" not in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""


def test_cli_reports_missing_config_file(tmp_path, capsys):
    """A --config path that does not exist must fail cleanly, not with a traceback."""
    missing = tmp_path / "missing.yaml"

    exit_code = main(["design", "--config", str(missing)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.err.startswith("pta: error:")
    assert "config file not found" in captured.err
    assert str(missing) in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""


def test_cli_reports_malformed_config_file(tmp_path, capsys):
    """Invalid YAML in --config must fail cleanly, not with a traceback."""
    malformed = tmp_path / "malformed.yaml"
    malformed.write_text("N: [unclosed", encoding="utf-8")

    exit_code = main(["design", "--config", str(malformed)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.err.startswith("pta: error:")
    assert "cannot read config" in captured.err
    assert "not valid YAML" in captured.err
    assert str(malformed) in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""


def test_cli_reports_missing_inputs_file(tmp_path, capsys):
    """A --inputs path that does not exist must fail cleanly, not with a traceback."""
    missing = tmp_path / "no_inputs.npz"

    exit_code = main(["design", "--inputs", str(missing), "--out", str(tmp_path / "artifacts")])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.err.startswith("pta: error:")
    assert "inputs file not found" in captured.err
    assert str(missing) in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""


def test_cli_reports_malformed_inputs_file(tmp_path, capsys):
    """A file that is not an npz must fail cleanly, not with a traceback."""
    malformed = tmp_path / "malformed_inputs.npz"
    malformed.write_text("this is not an npz", encoding="utf-8")

    exit_code = main(["design", "--inputs", str(malformed), "--out", str(tmp_path / "artifacts")])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.err.startswith("pta: error:")
    assert "cannot read inputs" in captured.err
    assert "not a valid npz" in captured.err
    assert "allow_pickle" not in captured.err
    assert str(malformed) in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""


def test_cli_reports_wrong_inputs_shape(tmp_path, capsys):
    """A readable npz with the wrong shape must fail cleanly, not with a traceback."""
    wrong = tmp_path / "wrong_shape.npz"
    np.savez(wrong, inputs=np.zeros((2, 2)))

    exit_code = main(["design", "--inputs", str(wrong), "--out", str(tmp_path / "artifacts")])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.err.startswith("pta: error:")
    assert "inputs must have shape" in captured.err
    assert "got (2, 2)" in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""


def test_cli_reports_core_npz_missing_required_arrays(tmp_path, capsys):
    """A valid npz without the core arrays is a schema error, not a traceback."""
    incomplete = tmp_path / "incomplete_core.npz"
    np.savez(incomplete, backend=np.asarray("analytic"), note=np.asarray("no arrays"))

    exit_code = main(["design", "--core", str(incomplete), "--out", str(tmp_path / "artifacts")])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.err.startswith("pta: error:")
    assert "cannot read core" in captured.err
    assert "not a valid npz" in captured.err
    assert str(incomplete) in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""


def test_cli_reports_core_from_a_different_design_region(tmp_path, cfg, capsys):
    """A core solved on another design region must name the mismatch, not traceback.

    The shipped 6 x 6 um replica ingested with the golden 18 x 20 um config made
    ``polygons.density_to_polygons`` raise its raw shape ``ValueError``; the CLI must
    name both grids, point at the override that resolves it and exit without a traceback.
    """
    core = build_core(cfg, backend="tidy3d")
    core.density = np.zeros((2, 2))
    path = core.save(tmp_path / "foreign_design_region.npz")

    exit_code = main(["all", "--core", str(path), "--out", str(tmp_path / "artifacts")])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.err.startswith("pta: error:")
    assert str(path) in captured.err
    assert "2 x 2 density map" in captured.err
    assert f"{cfg.nx} x {cfg.ny}" in captured.err
    assert "different design region" in captured.err
    assert "--set design_lx=" in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""
    assert not (tmp_path / "artifacts" / "core_smatrix.npz").exists()


def test_cli_metrics_reports_core_from_a_different_design_region(tmp_path, cfg, capsys):
    """``pta metrics --core`` must name the same mismatch, not traceback.

    It pads ports through ``pipeline.port_pad_count`` rather than the full run, so it
    needs its own coverage that the shared ingest guard reaches this command too.
    """
    core = build_core(cfg, backend="tidy3d")
    core.density = np.zeros((2, 2))
    path = core.save(tmp_path / "foreign_design_region.npz")

    exit_code = main(["metrics", "--core", str(path), "--out", str(tmp_path / "artifacts")])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.err.startswith("pta: error:")
    assert str(path) in captured.err
    assert "2 x 2 density map" in captured.err
    assert f"{cfg.nx} x {cfg.ny}" in captured.err
    assert "different design region" in captured.err
    assert "--set design_lx=" in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""


def test_cli_reports_core_from_a_smaller_region_with_the_same_grid(tmp_path, cfg, capsys):
    """A same-shaped density map from another region must be refused, not traceback.

    A 9 x 10 um core on a 0.02 um grid holds a 450 x 500 map like the golden 18 x 20
    um config, so the shape check alone let it through and ``blocks.freeform_core``
    raised
    its raw port-landing ``ValueError``; the recorded design region must name the
    physical mismatch instead.
    """
    golden = Path(__file__).resolve().parents[1] / "configs" / "pta.yaml"
    solved = load_config(
        golden,
        design_lx=9.0,
        design_ly=10.0,
        dl_opt=0.02,
        artifacts_dir=tmp_path / "solved_artifacts",
    )
    core = build_core(solved, backend="tidy3d")
    assert core.density.shape == (cfg.nx, cfg.ny)
    path = core.save(tmp_path / "same_grid_smaller_region.npz")

    exit_code = main(["all", "--core", str(path), "--out", str(tmp_path / "artifacts")])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.err.startswith("pta: error:")
    assert str(path) in captured.err
    assert "9 x 10 um design region" in captured.err
    assert f"{cfg.design_lx:g} x {cfg.design_ly:g} um" in captured.err
    assert "same shape but cover different areas" in captured.err
    assert "--set dl_opt=" in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""
    assert not (tmp_path / "artifacts" / "core_smatrix.npz").exists()


def test_cli_reports_core_from_a_different_comb(tmp_path, cfg, capsys):
    """A core with another comb-line count must be refused, not relabelled.

    ``run_pipeline`` used to substitute ``cfg.freqs_hz`` when the core's frequencies
    did not fit, so a core solved on two lines slipped past both guards and died
    later in ``blocks.freeform_core``; the count must be named instead.
    """
    golden = Path(__file__).resolve().parents[1] / "configs" / "pta.yaml"
    solved = load_config(
        golden,
        wavelengths_um=[1.55, 1.56],
        artifacts_dir=tmp_path / "solved_artifacts",
    )
    core = build_core(solved, backend="tidy3d")
    assert core.K == 2
    assert core.density.shape == (cfg.nx, cfg.ny)
    path = core.save(tmp_path / "two_line_core.npz")

    exit_code = main(["all", "--core", str(path), "--out", str(tmp_path / "artifacts")])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.err.startswith("pta: error:")
    assert str(path) in captured.err
    assert "2 comb lines" in captured.err
    assert f"{cfg.K} lines" in captured.err
    assert "1550 nm" in captured.err
    assert "--set wavelengths_um=" in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""
    assert not (tmp_path / "artifacts" / "core_smatrix.npz").exists()


def test_cli_metrics_reports_core_from_a_different_comb(tmp_path, cfg, capsys):
    """``pta metrics --core`` must name the comb mismatch in one error line.

    It pads ports through ``pipeline.port_pad_count`` rather than the full run, so
    the shared ingest guard reaching ``pta all`` does not pin this command; the
    refusal must stay a single ``pta: error:`` line, not a traceback.
    """
    golden = Path(__file__).resolve().parents[1] / "configs" / "pta.yaml"
    solved = load_config(
        golden,
        wavelengths_um=[1.55, 1.56],
        artifacts_dir=tmp_path / "solved_artifacts",
    )
    core = build_core(solved, backend="tidy3d")
    assert core.K == 2
    assert core.density.shape == (cfg.nx, cfg.ny)
    path = core.save(tmp_path / "two_line_core.npz")

    exit_code = main(["metrics", "--core", str(path), "--out", str(tmp_path / "artifacts")])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.err.startswith("pta: error:")
    assert len(captured.err.splitlines()) == 1
    assert str(path) in captured.err
    assert "2 comb lines" in captured.err
    assert f"{cfg.K} lines" in captured.err
    assert "1550 nm" in captured.err
    assert "--set wavelengths_um=" in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""


def test_ingest_core_rejects_old_random_weights_under_shared_hadamard(tmp_path, cfg):
    """A core saved for the old random target must not pass the shared-Hadamard guard."""
    assert cfg.target_mode == "shared_hadamard"
    old_cfg = cfg.with_overrides(target_mode="random")
    core = build_core(old_cfg, backend="tidy3d")
    path = core.save(tmp_path / "old_random_core.npz")

    with pytest.raises(CoreTargetError, match="target_mode='shared_hadamard'"):
        ingest_core(cfg, path)

    # The same file still ingests under the random mode it was built for.
    loaded = ingest_core(old_cfg, path)
    np.testing.assert_array_equal(loaded.weights, core.weights)


def test_cli_reports_core_with_old_random_weights(tmp_path, cfg, capsys):
    """``pta all --core`` must name the target mismatch and write no core artifact."""
    assert cfg.target_mode == "shared_hadamard"
    path = build_core(
        cfg.with_overrides(target_mode="random"), backend="tidy3d"
    ).save(tmp_path / "old_random_core.npz")

    exit_code = main(["all", "--core", str(path), "--out", str(tmp_path / "artifacts")])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.err.startswith("pta: error:")
    assert str(path) in captured.err
    assert "target weights that do not match" in captured.err
    assert "target_mode='shared_hadamard'" in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""
    assert not (tmp_path / "artifacts" / "core_smatrix.npz").exists()


def test_core_saved_without_a_design_region_still_ingests(tmp_path, cfg):
    """A core written before the region fields existed must still ingest.

    The fields only sharpen the mismatch error; they are not part of the required
    schema, so a legacy core whose density already matches the config grid must
    load instead of turning into a read error.
    """
    from pta import pipeline

    core = build_core(cfg)
    core.design_lx = core.design_ly = core.dl_opt = None
    path = core.save(tmp_path / "legacy_core.npz")
    assert "design_lx" not in np.load(path)

    loaded = pipeline.ingest_core(cfg, path)
    assert loaded.design_lx is None
    assert loaded.design_ly is None
    assert loaded.dl_opt is None
    assert loaded.density.shape == (cfg.nx, cfg.ny)
    np.testing.assert_allclose(loaded.density, core.density)


def test_core_stub_landing_is_reported(pipeline_result, small_cfg):
    landings = pipeline_result.drc_core["stub_landing_um"]
    expected = {f"{side}_{i}" for side in ("IN", "OUT") for i in range(small_cfg.N)}
    assert set(landings) == expected
    for name, depth in landings.items():
        assert 0.0 < depth <= small_cfg.stub_landing_max_um, name
    assert pipeline_result.drc_core["stub_landing_limit_um"] == small_cfg.stub_landing_max_um
    # The analytic fill may sit anywhere, so no port is reported as padded.
    assert pipeline_result.drc_core["warnings"] == []


def test_port_pad_needs_material_at_the_port_mouth(cfg):
    """A pad repairs a mask step; with nothing in reach the port must still fail.

    A blank pattern has no material near any port, so a pad there would be a floating
    island in front of the port: the floating waveguide the landing rule exists to stop.
    """
    from pta import pipeline

    box = pipeline.port_pad(cfg, cfg.port_y(0), -1.0)
    tolerance = cfg.port_pad_margin_um + cfg.drc_freeform_um + cfg.dl_opt
    blank = np.zeros((cfg.nx, cfg.ny))
    assert not pipeline._pad_fuses(cfg, blank, box, tolerance)

    at_mouth = blank.copy()
    at_mouth[0, :] = 1.0
    assert pipeline._pad_fuses(cfg, at_mouth, box, tolerance)

    far = blank.copy()
    far[int(round(0.6 / cfg.dl_opt)) :, :] = 1.0
    assert not pipeline._pad_fuses(cfg, far, box, tolerance)

    repaired, patches = pipeline.port_pad_repair(cfg, blank, cfg.stub_landing_em_max_um)
    assert patches == {}
    np.testing.assert_array_equal(repaired, blank)


def test_ingested_core_port_pad_is_repaired_and_warned(cfg):
    """A taper the 0.8 um stub cannot see is padded, landed and reported.

    The stub only sees the waveguide band, so material beside it is a port the pattern
    misses at the tight limit. The build pads the mouth, the port lands, and the core
    report states that the built geometry differs from the solved design there.
    """
    import gdstk

    from pta import blocks, pipeline, polygons

    density = np.zeros((cfg.nx, cfg.ny))
    inner = int(round(0.15 / cfg.dl_opt))
    for index in range(cfg.N):
        low = int(round((cfg.port_y(index) + 0.45 + cfg.design_ly / 2) / cfg.dl_opt))
        high = int(round((cfg.port_y(index) + 0.75 + cfg.design_ly / 2) / cfg.dl_opt))
        # 0.3 um of material beside each port's band, 0.15 um inside the boundary.
        density[inner:, low:high] = 1.0

    limit = cfg.stub_landing_em_max_um
    expected = {f"{side}_{i}" for side in ("IN", "OUT") for i in range(cfg.N)}
    islands = [gdstk.Polygon(points) for points in polygons.density_to_polygons(density, cfg)]
    for index in range(cfg.N):
        name = f"IN_{index}"
        assert not blocks.port_joins(cfg, islands, cfg.port_y(index), -1.0, name, limit)

    repaired, patches = pipeline.port_pad_repair(cfg, density, limit)
    assert set(patches) == expected
    core = build_core(cfg, backend="tidy3d")
    _, landings = blocks.freeform_core(
        cfg, core, polygons.density_to_polygons(repaired, cfg), cfg.freqs_hz
    )
    assert set(landings) == expected
    assert max(landings.values()) <= limit

    warnings = pipeline.port_pad_warnings(cfg, core, patches, limit)
    assert len(warnings) == len(patches)
    assert any("IN_0" in line for line in warnings)
    assert pipeline.port_pad_warnings(cfg, build_core(cfg), patches, cfg.stub_landing_max_um) == []


def test_layout_manifest_carries_the_core_report(pipeline_result):
    """The manifest's warnings are the core report, not a second, stale list."""
    manifest = json.loads(pipeline_result.artifacts["layout"].read_text())
    assert manifest["warnings"] == pipeline_result.drc_core["warnings"]
    # The analytic build has no ingested core, so no port needed a pad.
    assert pipeline_result.summary()["port_pads"] == 0
    assert pipeline_result.metrics["port_pads"] == 0


def test_padded_ingested_core_is_reported_everywhere(tmp_path, small_cfg, monkeypatch, capsys):
    """A port the build had to pad is counted in every upload-facing report.

    The ingested core stops 0.3 um short of its port bands, so the build pads every
    port. ``drc_core.json`` is not the only place that states it: the layout manifest
    carries the same report, ``pta layout`` prints it, ``metrics.json`` counts the pads
    and the portal bundle repeats the count in its summary and upload checklist, so the
    mask difference is visible without opening the JSON.
    """
    cfg = small_cfg.with_overrides(design_lx=6.0, design_ly=6.0)
    core = build_core(cfg, backend="tidy3d")
    density = np.zeros((cfg.nx, cfg.ny))
    inner = int(round(0.15 / cfg.dl_opt))
    for index in range(cfg.N):
        low = int(round((cfg.port_y(index) + 0.45 + cfg.design_ly / 2) / cfg.dl_opt))
        high = int(round((cfg.port_y(index) + 0.75 + cfg.design_ly / 2) / cfg.dl_opt))
        # 0.3 um of material beside each port's band, 0.15 um inside the boundary.
        density[inner:, low:high] = 1.0
    core.density = density
    path = core.save(tmp_path / "padded_core.npz")
    config_path = cfg.save(tmp_path / "config.yaml")
    monkeypatch.chdir(tmp_path)

    exit_code = main(
        ["all", "--config", str(config_path), "--core", str(path), "--out", str(tmp_path / "run")]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    run = tmp_path / "run"
    manifest = json.loads((run / "layout_manifest.json").read_text(encoding="utf-8"))
    drc_core = json.loads((run / "drc_core.json").read_text(encoding="utf-8"))
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    bundle_manifest = json.loads((tmp_path / "run" / "portal_manifest.json").read_text(encoding="utf-8"))
    readme = (tmp_path / "run" / "README_UPLOAD.md").read_text(encoding="utf-8")
    pads = len(drc_core["port_pads"])

    assert pads
    assert drc_core["warnings"]
    assert manifest["warnings"] == drc_core["warnings"]
    assert any("IN_0" in line for line in manifest["warnings"])
    assert metrics["port_pads"] == pads
    # A solved core is the one block allowed to claim em_verified, and it must claim it.
    core_block = next(b for b in manifest["blocks"] if b["kind"] == "freeform_core")
    assert manifest["core_backend"] == "tidy3d"
    assert core_block["status"] == "em_verified"
    assert manifest["model_status"]["freeform_core"] == "em_verified"
    assert bundle_manifest["summary"]["port_pads"] == pads
    assert "Padded core" in readme
    assert f"padded {pads} port(s)" in readme
    assert f"port pads       {pads} on the ingested core" in captured.out
    for line in drc_core["warnings"]:
        assert line in captured.out

    # ``pta metrics`` on the same core must print the padded count it records,
    # not the analytic zero, since the terminal is the only place a reviewer who
    # re-runs the metrics sees the mask difference.
    exit_code = main(
        [
            "metrics",
            "--config",
            str(config_path),
            "--core",
            str(path),
            "--out",
            str(tmp_path / "metrics_run"),
        ]
    )
    captured = capsys.readouterr()
    metrics_only = json.loads(
        (tmp_path / "metrics_run" / "metrics.json").read_text(encoding="utf-8")
    )
    assert exit_code == 0
    assert metrics_only["port_pads"] == pads
    assert f'"port_pads": {pads}' in captured.out

    # ``pta bundle`` repackages without a summary, so it reads the packaged report
    # and writes the bundle beside those artifacts, not into ``dist``.
    for name in ("portal_manifest.json", "README_UPLOAD.md", "pta_portal_bundle.zip"):
        (tmp_path / "run" / name).unlink(missing_ok=True)
    assert main(["bundle", "--config", str(config_path), "--out", str(tmp_path / "run")]) == 0
    readme = (tmp_path / "run" / "README_UPLOAD.md").read_text(encoding="utf-8")
    assert f"padded {pads} port(s)" in readme


def test_bundle_without_out_packs_the_shipped_dist(tmp_path, monkeypatch):
    """``pta bundle`` with no ``--out`` still writes ``dist/pta_portal_bundle.zip``.

    ``--out`` moves the bundle beside the artifacts it reads, so the default that
    README.md and the upload checklist name has to be pinned on its own: the
    padded-core test always passes ``--out`` and no longer reaches it.
    """
    monkeypatch.chdir(tmp_path)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    report = {"passes": True, "port_pads": {"IN_0": [0.0, 1.0, -1.1, -0.9]}}
    (artifacts / "drc_core.json").write_text(json.dumps(report), encoding="utf-8")

    assert main(["bundle"]) == 0

    dist = tmp_path / "dist"
    assert (dist / "pta_portal_bundle.zip").exists()
    assert (dist / "portal_manifest.json").exists()
    readme = (dist / "README_UPLOAD.md").read_text(encoding="utf-8")
    assert "padded 1 port(s)" in readme
    assert not (artifacts / "pta_portal_bundle.zip").exists()


def test_bundle_lists_files_where_the_zip_holds_them(tmp_path, monkeypatch):
    """``portal_manifest.json`` names the archive path, so subfolders are not lost.

    The zip keeps ``tidy3d/`` (and ``touchstone/``) as folders, so a base-name entry
    would leave a reader unable to find the file it describes.
    """
    import zipfile

    monkeypatch.chdir(tmp_path)
    artifacts = tmp_path / "artifacts"
    (artifacts / "tidy3d").mkdir(parents=True)
    (artifacts / "drc_core.json").write_text(json.dumps({"passes": True}), encoding="utf-8")
    (artifacts / "tidy3d" / "tidy3d_verify_in0.json").write_text("{}", encoding="utf-8")

    assert main(["bundle"]) == 0

    manifest = json.loads((tmp_path / "dist" / "portal_manifest.json").read_text())
    names = [entry["name"] for entry in manifest["files"]]
    assert names == ["drc_core.json", "tidy3d/tidy3d_verify_in0.json"]
    with zipfile.ZipFile(tmp_path / "dist" / "pta_portal_bundle.zip") as archive:
        assert sorted(archive.namelist()) == sorted(
            names + ["portal_manifest.json", "README_UPLOAD.md"]
        )


def test_plain_bundle_keeps_the_tidy3d_handoff_in_its_own_folder(tmp_path, monkeypatch):
    """`pta bundle` puts the tidy3d/*.json handoff under ``tidy3d/``, not at the root.

    The manifest tells the portal which path to fetch, so the folder is part of what the
    bundle promises; flattening it would collide with the root-level design spec and hide
    which JSONs are finished 3D simulations.
    """
    import zipfile

    monkeypatch.chdir(tmp_path)
    artifacts = tmp_path / "artifacts"
    (artifacts / "tidy3d").mkdir(parents=True)
    handoff = [
        "tidy3d_validate_straight.json",
        "tidy3d_verify_in0.json",
        "tidy3d_verify_in1.json",
    ]
    for name in handoff:
        (artifacts / "tidy3d" / name).write_text("{}", encoding="utf-8")
    (artifacts / "tidy3d_design_spec.json").write_text("{}", encoding="utf-8")
    (artifacts / "metrics.json").write_text("{}", encoding="utf-8")

    assert main(["bundle"]) == 0

    expected = sorted(
        ["metrics.json", "tidy3d_design_spec.json"] + [f"tidy3d/{name}" for name in handoff]
    )
    with zipfile.ZipFile(tmp_path / "dist" / "pta_portal_bundle.zip") as archive:
        packed = sorted(archive.namelist())
    assert packed == sorted(expected + ["README_UPLOAD.md", "portal_manifest.json"])

    manifest = json.loads((tmp_path / "dist" / "portal_manifest.json").read_text())
    assert sorted(entry["name"] for entry in manifest["files"]) == expected


def test_bundle_packs_the_em_reports(tmp_path, monkeypatch):
    """`pta bundle` carries both EM reports and indexes each with the other files.

    The bundle's file list is the one place that decides what a reviewer receives, so a
    report the pipeline writes but the list omits would leave the zip without it, and the
    upload checklist would point at a file that is not there. The bytes are compared with
    each artifact, so an entry that packs some other file is caught too.

    Both reports are covered: the evidence file and the plan that orders the work it
    leaves open. They are separate entries in the list, so covering one would not catch the
    other being dropped.
    """
    import zipfile

    monkeypatch.chdir(tmp_path)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    reports = {
        "em_block_report.json": {
            "passes": True,
            "status": "local",
            "coverage": {"solved_kinds": [], "gaps": ["freeform_core"]},
        },
        "em_solve_plan_report.json": {
            "passes": True,
            "status": "local",
            "order": ["wdm_mux", "homodyne_hybrid", "tfln_mzm", "freeform_core"],
        },
        "throughput_report.json": {
            "passes": True,
            "status": "local",
            "best": "lanes_32",
            "assumed_baud_ghz": 25.0,
        },
    }
    sources = {}
    for name, report in reports.items():
        sources[name] = artifacts / name
        sources[name].write_text(json.dumps(report), encoding="utf-8")

    assert main(["bundle"]) == 0

    with zipfile.ZipFile(tmp_path / "dist" / "pta_portal_bundle.zip") as archive:
        for name, report in reports.items():
            assert archive.namelist().count(name) == 1, f"{name} is not in the zip once"
            assert json.loads(archive.read(name)) == report
    manifest = json.loads((tmp_path / "dist" / "portal_manifest.json").read_text())
    listed = {entry["name"]: entry for entry in manifest["files"]}
    for name in reports:
        assert name in listed, f"portal_manifest.json does not index {name}"
        assert listed[name]["bytes"] == sources[name].stat().st_size
        assert len(listed[name]["sha256"]) == 64


def test_tidy3d_handoff_is_portal_ready(pipeline_result):
    import tidy3d as td

    text = pipeline_result.artifacts["t3d_verify_in0"].read_text(encoding="utf-8")
    assert text.isascii()
    sim = td.Simulation.model_validate_json(text)
    assert sim.plot_length_units == "um"
    assert len(sim.structures) == 2


def test_metrics_are_physical(pipeline_result):
    metrics = pipeline_result.metrics
    assert metrics["tops"] > 0
    assert metrics["tops_per_w"] > 0
    assert 1.0 < metrics["enob_bits"] < 16.0
    breakdown = metrics["power_w"]
    parts = breakdown["laser"] + breakdown["rf_drive"] + breakdown["dac_adc"] + breakdown["thermal_tuning"]
    np.testing.assert_allclose(parts, breakdown["total"], rtol=1e-12)
