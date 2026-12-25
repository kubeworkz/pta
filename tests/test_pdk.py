"""Where a forgotten ``pdk.install`` fails: the guard, not ``pf.Port``.

The v8 adjoint run paid for its solved steps and only then died in
``blocks.freeform_core`` with ``ValueError: Port specification name not found in
technology``: ``pdk.port`` passed the name ``"SiN"``, PhotonForge resolved it against the
process-wide default technology, and that tree had never installed its own. These tests lock
both halves of the fix -- the port spec comes from the configured technology object, and a
block refuses to build until that technology is the installed default.
"""

from __future__ import annotations

import numpy as np
import photonforge as pf
import pytest
import tidy3d as td

from pta import blocks, layout, pdk

FOREIGN = "NOT_THE_PTA_TECHNOLOGY"


@pytest.fixture
def foreign_default():
    """Make the process default a technology that is not the project's, then restore it.

    Other tests install the project technology into this same process, so the un-installed
    state is simulated rather than assumed: the previous default is saved, replaced by a
    technology with neither the project's name nor an ``"SiN"`` port, and put back
    afterwards. The guard compares names, so this is the state a run that skipped
    ``pdk.install`` is in.
    """
    saved = pf.config.default_technology
    pf.config.default_technology = pf.Technology(
        FOREIGN,
        "1.0",
        layers={},
        extrusion_specs=[],
        ports={},
        background_medium=td.Medium(permittivity=1.0),
    )
    try:
        yield
    finally:
        pf.config.default_technology = saved


def test_block_without_install_fails_in_the_guard(cfg, foreign_default):
    """The old failure point is gone; the new one names the call that was skipped."""
    # The name form is what used to break here. It still does -- that is the bug, kept
    # visible so the test shows what the object form avoids.
    with pytest.raises(ValueError, match="not found in technology"):
        pf.Port(center=(0.0, 0.0), input_direction=0.0, spec=pdk.PORT_SPEC)

    port = pdk.port(cfg, (0.0, 0.0), 0.0)
    assert isinstance(port.spec, pf.PortSpec)
    assert port.spec.width == pytest.approx(cfg.wg_width + 2.0 * pdk.PORT_MARGIN_UM)

    with pytest.raises(RuntimeError, match=r"pdk\.install\(cfg\) was not called") as info:
        blocks.s_connector(cfg, "ROUTE_TEST", 100.0, 0.0, cfg.freqs_hz)
    assert FOREIGN in str(info.value)
    assert pdk.technology(cfg).name in str(info.value)


def test_installed_block_builds(cfg):
    """With the technology installed, the same block builds and carries it."""
    tech = pdk.install(cfg)
    route = blocks.s_connector(cfg, "ROUTE_TEST", 100.0, 0.0, cfg.freqs_hz)
    assert route.technology.name == tech.name
    assert set(route.ports) == {"A", "B"}


def test_manifest_bounds_exclude_the_port_cross_section(cfg):
    """Block bounds in the manifest follow the drawn shapes, not the port window."""
    pdk.install(cfg)
    route = blocks.s_connector(cfg, "ROUTE_BOUNDS", 100.0, 0.0, cfg.freqs_hz)
    port_half = 0.5 * route.ports["A"].spec.width
    # The heater is 2.4 um tall; the port window reaches further than that.
    assert port_half > 1.2
    assert route.bounds()[0][1] == pytest.approx(-port_half)

    bounds = layout._describe(route, "route", "route", "analytic")["bounds_um"]
    assert bounds == pytest.approx([0.0, -1.2, 100.0, 1.2], abs=1e-6)


def test_a_steep_connector_stays_inside_its_two_ports(cfg):
    """A wide lane fan-out must stay inside the die and never loop back in x or y."""
    pdk.install(cfg)
    dx, dy = 2130.0, 9400.0
    route = blocks.s_connector(cfg, "ROUTE_STEEP", dx, dy, cfg.freqs_hz)

    lower, upper = route.bounds()
    # The bounds include the port cross-section, which is wider than the core by the
    # port margin on each side; the heater still sets the 1.2 um floor.
    pad = max(1.2, 0.5 * route.ports["A"].spec.width)
    assert lower[0] >= -1e-6
    assert upper[0] <= dx + 1e-6
    assert lower[1] >= -pad - 1e-6
    assert upper[1] <= dy + pad + 1e-6

    for sign in (1.0, -1.0):
        spine = np.asarray(blocks._connector_path(cfg, dx, sign * dy).spine())
        assert np.all(np.diff(spine[:, 0]) >= -1e-9)
        assert np.all(sign * np.diff(spine[:, 1]) >= -1e-9)
        assert spine[0] == pytest.approx([0.0, 0.0], abs=1e-9)
        assert spine[-1] == pytest.approx([dx, sign * dy], abs=1e-6)
