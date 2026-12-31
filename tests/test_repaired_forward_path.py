from __future__ import annotations

import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MEEP = ROOT / "meep"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _fake_meep():
    meep = types.ModuleType("meep")
    meep.__version__ = "test"
    meep.__path__ = []
    adjoint = types.ModuleType("meep.adjoint")
    meep.adjoint = adjoint

    class Vector3:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

    class Volume:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

    class MaterialGrid:
        pass

    class DesignRegion:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

    class EigenmodeCoefficient:
        def __init__(self, *args, **kwargs):
            self.value = 1.0

        def __call__(self):
            return np.array([[self.value]], dtype=complex)

    class OptimizationProblem:
        def __init__(self, *args, **kwargs):
            self.objective_arguments = kwargs.get("objective_arguments", [])
            self.objective_functions = kwargs.get("objective_functions", [])

        def prepare_forward_run(self):
            pass

        def forward_run(self):
            pass

    meep.Vector3 = Vector3
    meep.Volume = Volume
    meep.MaterialGrid = MaterialGrid
    adjoint.DesignRegion = DesignRegion
    adjoint.EigenmodeCoefficient = EigenmodeCoefficient
    adjoint.OptimizationProblem = OptimizationProblem
    return meep


def test_forward_optimizer_repaired_forward_uses_dynamic_repair(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(MEEP))
    for key in ("PTA_REPAIR_DELTA", "PTA_WEIGHT_BIAS", "PTA_REPAIRED_MASK"):
        monkeypatch.delenv(key, raising=False)

    meep = _fake_meep()
    monkeypatch.setitem(sys.modules, "meep", meep)
    monkeypatch.setitem(sys.modules, "meep.adjoint", meep.adjoint)
    resource = types.ModuleType("resource")
    resource.RUSAGE_SELF = 0
    resource.getrusage = lambda *_args: types.SimpleNamespace(ru_maxrss=0)
    monkeypatch.setitem(sys.modules, "resource", resource)
    epoch1 = _load_module("epoch1_test_path", MEEP / "epoch1.py")
    monkeypatch.setitem(sys.modules, "epoch1", epoch1)
    monkeypatch.setitem(sys.modules, "adjoint_probe", _load_module(
        "adjoint_probe_test_path", MEEP / "adjoint_probe.py"
    ))
    g6 = types.ModuleType("g6_objective_4x4")
    g6.G6_PENALTY_WEIGHT = 1.0
    g6.g6_entry_penalty = lambda *_args: 0.0
    monkeypatch.setitem(sys.modules, "g6_objective_4x4", g6)
    monkeypatch.setitem(sys.modules, "grad_check", types.ModuleType("grad_check"))

    design = _load_module("design_4x4_shared_h4_test_path", MEEP / "design_4x4_shared_h4.py")
    import repaired_geometry

    dynamic_weights = np.full((72, 80, 1), 0.123456, dtype=float)
    helper_calls = []

    def fake_repaired_weights(projected, resolution):
        helper_calls.append((np.array(projected, copy=True), resolution))
        return dynamic_weights.copy()

    monkeypatch.setattr(repaired_geometry, "repaired_weights", fake_repaired_weights)

    built_weights = []

    class FakeSim:
        geometry = [types.SimpleNamespace(material=meep.MaterialGrid())]
        dft_objects = []

    def fake_build_simulation(line, index, weights, resolution, input_monitor=False, monitor_width=2.0):
        built_weights.append(np.array(weights, copy=True))
        return FakeSim(), None

    monkeypatch.setattr(epoch1, "build_simulation", fake_build_simulation)

    setup = tmp_path / "setup.npz"
    np.savez(
        setup,
        weights=np.ones((3, 4, 4), dtype=float),
        phi_ref=np.zeros(3, dtype=float),
        alpha=np.array(1.0),
        wavelengths_um=np.array([1.545, 1.550, 1.555], dtype=float),
        freqs_hz=np.array([2.99792458e14 / 1.545, 2.99792458e14 / 1.550, 2.99792458e14 / 1.555]),
        initial_density=np.full((450, 500), 0.5, dtype=float),
        target_transmission=np.ones((3, 4, 4), dtype=complex),
    )

    code = design.main([
        "--setup", str(setup),
        "--out-dir", str(tmp_path),
        "--tag", "forward_path",
        "--steps", "0",
        "--resolution", "4",
        "--beta", "5",
        "--jobs", "1",
        "--repaired-forward",
    ])
    assert code == 0
    assert os.environ.get("PTA_REPAIRED_MASK") == "1"
    assert os.environ.get("PTA_REPAIR_DELTA") is None
    assert os.environ.get("PTA_WEIGHT_BIAS") is None
    assert len(helper_calls) == 12
    assert len(built_weights) == 12
    for weights in built_weights:
        np.testing.assert_array_equal(weights, dynamic_weights)
    record = json.loads((tmp_path / "forward_path_record.json").read_text())
    assert record["score_only"]["resample"] == "repaired-dynamic"

    projected = helper_calls[0][0]
    fallback = epoch1.resample_area(epoch1.cleaned_mask(projected).astype(float), 4.0)
    assert not np.allclose(built_weights[0], fallback)
