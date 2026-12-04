from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

MEEP_DIR = Path(__file__).resolve().parents[1] / "meep"


@pytest.fixture
def epoch1(monkeypatch):
    """`meep/epoch1.py`'s forward model, which imports Meep only for its simulation.

    Meep has no Windows build, so where it cannot be imported a stub is enough for
    `targets()`: the module imports Meep at module level but never calls it there.
    """
    monkeypatch.syspath_prepend(str(MEEP_DIR))
    try:
        import meep  # noqa: F401
    except ImportError:
        monkeypatch.setitem(sys.modules, "meep", types.ModuleType("meep"))
    import epoch1 as module

    return module


def test_three_line_targets_phase_the_middle_line(epoch1, monkeypatch):
    # The comb grid is a module constant, set by meep/to_core.py's configure().
    monkeypatch.setattr(epoch1, "K", 3)

    target = epoch1.targets()

    assert target.shape == (3, 2, 2)
    # One Hadamard matrix (peak element 0.5) shared by every line.
    np.testing.assert_allclose(np.abs(target), 0.5)
    # Each line is that matrix at its own global phase. Entry [0, 0] is the +0.5
    # element, so its angle is the line's phase: 0 / 0.175 / 0.35. The array form
    # [0.0, 0.35][:3] held only two entries and could not phase the middle line.
    np.testing.assert_allclose(
        np.angle(target[:, 0, 0]), [0.0, 0.175, 0.35], atol=1e-12
    )


def test_two_line_targets_are_unchanged(epoch1):
    target = epoch1.targets()

    assert target.shape == (2, 2, 2)
    # Line 0 keeps phase 0, line 1 keeps 0.35, and both keep the Hadamard signs:
    # 0.5 * [[1, 1], [1, -1]], i.e. [[0.5, 0.5], [0.5, -0.5]].
    np.testing.assert_allclose(
        target[0], [[0.5, 0.5], [0.5, -0.5]], atol=1e-12
    )
    np.testing.assert_allclose(
        target[1], np.array([[0.5, 0.5], [0.5, -0.5]]) * np.exp(0.35j), atol=1e-12
    )
