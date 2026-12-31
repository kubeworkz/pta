"""Focused checks for the shared-H4 optimizer beta and learning-rate schedule."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_optimizer(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    for name in ("adjoint_probe", "epoch1", "g6_objective_4x4", "grad_check"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    meep = types.ModuleType("meep")
    meep.__path__ = []
    meep.adjoint = types.ModuleType("meep.adjoint")
    monkeypatch.setitem(sys.modules, "meep", meep)
    monkeypatch.setitem(sys.modules, "meep.adjoint", meep.adjoint)

    path = ROOT / "meep" / "design_4x4_shared_h4.py"
    spec = importlib.util.spec_from_file_location("design_4x4_shared_h4_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_shared_h4_beta_ramp_caps_at_3_2_and_holds(monkeypatch):
    shared = _load_optimizer(monkeypatch)
    steps = range(1, 61)
    expected = [min(2.0 * 1.08 ** step, 3.2) for step in steps]
    assert [shared.beta_for(step) for step in steps] == pytest.approx(expected)


def test_shared_h4_lr_drops_to_0_01_after_step_60(monkeypatch):
    shared = _load_optimizer(monkeypatch)
    expected = [0.05] * 10 + [0.03] * 50 + [0.01] * 20
    assert [shared.lr_for(step) for step in range(1, 81)] == pytest.approx(expected)
