"""Focused checks for the shared-H4 G6 entry penalty helper."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

autograd = pytest.importorskip("autograd")
anp = pytest.importorskip("autograd.numpy")

ROOT = Path(__file__).resolve().parents[1]
H4 = 0.5 * np.array(
    [[1.0, 1.0, 1.0, 1.0],
     [1.0, -1.0, 1.0, -1.0],
     [1.0, 1.0, -1.0, -1.0],
     [1.0, -1.0, -1.0, 1.0]],
    dtype=float,
)


def _load_helper():
    path = ROOT / "meep" / "g6_objective_4x4.py"
    spec = importlib.util.spec_from_file_location("g6_objective_4x4_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_g6_penalty_gradient_stays_strong_near_pi():
    helper = _load_helper()
    target = H4
    delta = np.zeros_like(target)
    delta[1, 0] = target[1, 0]

    def penalty(theta):
        measured = target + delta * (anp.exp(1j * theta) - 1.0)
        return helper.g6_entry_penalty(measured, target, anp)

    theta = np.pi - 0.05
    gradient = float(autograd.grad(penalty)(theta))
    eps = 1e-6
    finite_difference = (
        float(penalty(theta + eps)) - float(penalty(theta - eps))
    ) / (2.0 * eps)

    assert gradient == pytest.approx(finite_difference, rel=1e-5, abs=1e-6)
    assert gradient > 5.0
    mirrored = float(autograd.grad(penalty)(-theta))
    assert mirrored == pytest.approx(-gradient, rel=1e-9, abs=1e-9)
    assert mirrored < -5.0
