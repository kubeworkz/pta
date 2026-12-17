from __future__ import annotations

import json

import numpy as np
import pytest
import tidy3d as td
import xarray as xr

from pta import em_blocks as em_blocks_module
from pta import em_import, smodels
from pta.cli import main
from pta.config import load_config
from pta.pipeline import run_pipeline

from conftest import CONFIG_PATH


def _mode_data(freqs, amplitudes, monitor):
    amps = xr.DataArray(
        np.stack([amplitudes, np.zeros_like(amplitudes)], axis=1)[:, :, None],
        coords={"f": freqs, "direction": ["+", "-"], "mode_index": [0]},
        dims=("f", "direction", "mode_index"),
    )
    n_complex = xr.DataArray(
        np.ones((len(freqs), 1), dtype=complex),
        coords={"f": freqs, "mode_index": [0]},
        dims=("f", "mode_index"),
    )
    return td.ModeData(monitor=monitor, amps=amps, n_complex=n_complex)


def _mux_data(cfg, amplitudes, extra_monitors=None):
    """One ring case's SimulationData with an ``other_right`` monitor."""
    monitor_values = {"other_right": amplitudes}
    monitor_values.update(extra_monitors or {})
    monitors = []
    data = []
    for name, values in monitor_values.items():
        monitor = td.ModeMonitor(
            center=(21.0, 0.0, 0.0),
            size=(0.0, 2.5, cfg.t_sin + 1.5),
            freqs=cfg.freqs_hz,
            mode_spec=td.ModeSpec(num_modes=1),
            name=name,
        )
        monitors.append(monitor)
        data.append(
            _mode_data(cfg.freqs_hz, np.asarray(values, dtype=complex), monitor)
        )
    simulation = td.Simulation(
        size=(46.0, 33.0, 2.8),
        run_time=1e-12,
        grid_spec=td.GridSpec.uniform(dl=0.1),
        boundary_spec=td.BoundarySpec.all_sides(td.PML()),
        monitors=monitors,
        sources=[],
    )
    return td.SimulationData(simulation=simulation, data=tuple(data))


def _transfers(cfg):
    transfers = np.zeros((cfg.K, cfg.K), dtype=complex)
    for ring in range(cfg.K):
        transfers[ring, ring] = 0.75 * np.exp(0.2j * ring)
    return transfers


def _write_mux_archive(directory, cfg, transfers):
    directory.mkdir(parents=True, exist_ok=True)
    for ring in range(cfg.K):
        np.savez(
            directory / f"mux_k{ring}_in_drop.npz",
            amplitudes=transfers[ring],
            freqs_hz=cfg.freqs_hz,
        )


def test_extract_and_import_mux_smatrix(tmp_path, cfg):
    transfers = _transfers(cfg)
    drop_data = [_mux_data(cfg, row) for row in transfers]
    bus_data = [_mux_data(cfg, row) for row in transfers]

    extracted = em_import.extract_mux_results(
        cfg, drop_data, tmp_path / "mux_results", bus_data=bus_data
    )
    imported = em_import.import_mux(
        cfg, extracted.monitors_dir, tmp_path / "mux_smatrix.npz"
    )

    assert imported.path == tmp_path / "mux_smatrix.npz"
    assert imported.model.backend == "tidy3d"
    assert imported.model.ports == (
        "CH_IN_0",
        "CH_IN_1",
        "CH_IN_2",
        "BUS_OUT",
    )
    assert imported.model.s_matrix.shape == (cfg.K, cfg.K + 1, cfg.K + 1)
    assert imported.report["reciprocal"] and imported.report["passive"]

    loaded = smodels.MuxSMatrix.from_npz(imported.path)
    normalized = smodels.validate_mux_smatrix(cfg, loaded)
    bus_index = cfg.K
    for line in range(cfg.K):
        expected = transfers[line, line]
        assert normalized.s_matrix[line, bus_index, line] == pytest.approx(expected)
        assert normalized.s_matrix[line, line, bus_index] == pytest.approx(expected)
        for ring in range(cfg.K):
            if ring != line:
                assert normalized.s_matrix[line, bus_index, ring] == 0.0

    model = smodels.mux_model(cfg, cfg.freqs_hz, mux=normalized)
    flat = np.asarray(model.s_array)
    for ring in range(cfg.K):
        element = flat[model.keys[(f"CH_IN_{ring}@0", "BUS_OUT@0")]]
        assert element[ring] == pytest.approx(transfers[ring, ring])


def test_imported_mux_keeps_only_the_channel_and_bus_terms(tmp_path, cfg):
    """The imported model is the drawn-port subset, and says so in the artifact."""
    transfers = _transfers(cfg)
    extra = {
        "launch_right": np.full(cfg.K, 0.8 + 0.1j),
        "other_left": np.full(cfg.K, 0.4 - 0.2j),
        "launch_reflection": np.full(cfg.K, 0.2 + 0.05j),
    }
    drop_data = [_mux_data(cfg, row, extra_monitors=extra) for row in transfers]
    extracted = em_import.extract_mux_results(cfg, drop_data, tmp_path / "mux_results")
    imported = em_import.import_mux(
        cfg, extracted.monitors_dir, tmp_path / "mux_smatrix.npz"
    )

    loaded = smodels.MuxSMatrix.from_npz(imported.path)
    assert loaded.model_scope == smodels.MUX_MODEL_SCOPE
    assert "not imported" in loaded.model_scope
    matrix = loaded.s_matrix
    bus = cfg.K
    for line in range(cfg.K):
        for out_index in range(cfg.K + 1):
            for in_index in range(cfg.K + 1):
                value = matrix[line, out_index, in_index]
                if out_index == bus and in_index < cfg.K:
                    assert value == pytest.approx(transfers[in_index, line])
                elif in_index == bus and out_index < cfg.K:
                    assert value == pytest.approx(transfers[out_index, line])
                else:
                    assert value == 0.0, (
                        "reflection/cross/continuation monitors must not leak into the "
                        "reduced mux S-matrix"
                    )

    model = smodels.mux_model(cfg, cfg.freqs_hz, mux=loaded)
    expected_keys = {
        (f"CH_IN_{k}@0", "BUS_OUT@0") for k in range(cfg.K)
    } | {
        ("BUS_OUT@0", f"CH_IN_{k}@0") for k in range(cfg.K)
    }
    assert set(model.keys) == expected_keys


def test_import_mux_rejects_non_passive_amplitudes(tmp_path, cfg):
    transfers = _transfers(cfg) * 2.0
    _write_mux_archive(tmp_path / "monitors", cfg, transfers)
    with pytest.raises(em_import.EmImportError, match="not passive"):
        em_import.import_mux(cfg, tmp_path / "monitors", tmp_path / "mux.npz")


def test_import_mux_rejects_mismatched_launch_columns(tmp_path, cfg):
    transfers = _transfers(cfg)
    _write_mux_archive(tmp_path / "monitors", cfg, transfers)
    for ring in range(cfg.K):
        np.savez(
            tmp_path / "monitors" / f"mux_k{ring}_in_bus.npz",
            amplitudes=np.zeros(cfg.K, dtype=complex),
            freqs_hz=cfg.freqs_hz,
        )
    with pytest.raises(em_import.EmImportError, match="launch columns differ"):
        em_import.import_mux(cfg, tmp_path / "monitors", tmp_path / "mux.npz")


def test_cli_import_mux_writes_smatrix(tmp_path, cfg, capsys):
    transfers = _transfers(cfg)
    monitors = tmp_path / "monitors"
    _write_mux_archive(monitors, cfg, transfers)
    out = tmp_path / "mux_smatrix.npz"

    exit_code = main(
        [
            "import-mux",
            "--monitors",
            str(monitors),
            "--mux-out",
            str(out),
            "--out",
            str(tmp_path / "artifacts"),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 0, captured.err
    assert "backend tidy3d" in captured.out
    assert "reciprocal | passive" in captured.out
    assert out.is_file()


def test_pipeline_marks_imported_mux_em_verified(tmp_path):
    cfg = load_config(
        CONFIG_PATH,
        N=2,
        wavelengths_um=[1.545, 1.550],
        artifacts_dir=tmp_path / "run",
    )
    transfers = _transfers(cfg)
    imported = em_import.assemble_mux(cfg, transfers, backend="tidy3d")
    imported.save(cfg.path("mux_npz"))

    run_pipeline(cfg, run_drc=False)

    manifest = json.loads(cfg.path("layout").read_text(encoding="utf-8"))
    assert manifest["model_status"]["wdm_mux"] == "em_verified"
    mux_blocks = [block for block in manifest["blocks"] if block["kind"] == "wdm_mux"]
    assert mux_blocks
    assert all(block["status"] == "em_verified" for block in mux_blocks)
    assert all(block["model"] == "tidy3d_mux" for block in mux_blocks)

    report = json.loads(cfg.path("em_blocks").read_text(encoding="utf-8"))
    assert report["passes"], report["failures"]
    assert report["mux_backend"] == "tidy3d"
    assert report["mux_model_scope"] == smodels.MUX_MODEL_SCOPE
    assert "not imported" in report["mux_model_scope"]
    evidence_check = next(
        check for check in report["checks"] if check["check"] == "evidence"
    )
    assert "scope:" in evidence_check["detail"]
    assert "wdm_mux" in report["coverage"]["solved_kinds"]
    assert "wdm_mux" not in report["coverage"]["gaps"]
    assert em_blocks_module.summarize(report).startswith("PASS")
