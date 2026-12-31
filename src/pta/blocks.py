"""Physical building blocks of the accelerator, built as PhotonForge components.

Every block carries:

* real GDS geometry on the configured foundry layers,
* optical ports on the 800 nm SiN strip specification,
* a :class:`photonforge.DataModel` S-matrix from :mod:`pta.smodels`.

The freeform core is the only block whose S-matrix comes from a full electromagnetic
solve. The passive mux, MZM, hybrid and connectors use analytic models and are labelled as
such in the layout manifest so tapeout readiness is explicit.
"""

from __future__ import annotations

import gdstk
import numpy as np
import photonforge as pf

from . import drc, pdk, polygons as polygon_tools, smodels
from .config import AcceleratorConfig

# PhotonForge samples a curve adaptively. The default leaves vertices ~5 um apart on a
# 300 um bend, which cuts up to 12 nm off the inner edge of an 800 nm waveguide -- enough to
# trip a width rule that is exact to 1 nm. Ask for a dense sampling so the drawn polygon is
# the prescribed geometry, not a coarse chord of it.
PATH_EVALS = 200

# The drop waveguides leave each ring, run left at their own port height, then climb to the
# drop plane. The first ring sits this far from the cell edge so every climb gets 200 um of
# horizontal run; 35 um (the old value) made the outer drops self-intersect.
MUX_X0 = 380.0
MUX_LEAD = 240.0

# GSG trace geometry inside the MZM: the ground traces sit this far either side of the
# centreline, and the splitter and combiner slabs (which carry no metal) start and end the
# drawn traces. ``layout`` anchors the RF pads on these, so a pad lands on the electrode
# rather than on the free space beside it.
MZM_GROUND_OFFSET = 18.0
MZM_SPLIT_X = 50.0

# The hybrid's LO-arm trimmer, in cell coordinates; ``layout`` puts its heater pad above it.
HYBRID_LO_HEATER = (-45.0, -6.0)
HYBRID_LO_HEATER_SIZE = (20.0, 2.4)

#: Hybrid geometry shared by the cell and the LO edge route that feeds it. The LO and SIG
#: inputs sit 12 um apart on the left face, which is 70 um from the hybrid centre.
HYBRID_PORT_PITCH = 12.0
HYBRID_HALF_LENGTH = 70.0

#: LO edge route: the hairpin's drop is twice its bend radius (40 um, the configured minimum
#: bend radius), keeping the two legs 80 um apart. The bend is a cubic Bezier whose horizontal
#: controls are 60 um past the turn point; that gives a 40 um minimum radius at the tip.
LO_ROUTE_RADIUS_UM = 40.0
LO_ROUTE_DROP_UM = 2.0 * LO_ROUTE_RADIUS_UM
LO_ROUTE_CONTROL_UM = 60.0
LO_ROUTE_RETURN_UM = 70.0

#: 1 x N on-chip LO MMI star splitter geometry, in cell coordinates.
LO_SPLITTER_TAPER_UM = 20.0
LO_SPLITTER_MMI_UM = 120.0
LO_SPLITTER_PITCH_UM = 12.0
LO_SPLITTER_SLAB_MARGIN_UM = 3.2
LO_SPLITTER_LENGTH_UM = 2.0 * LO_SPLITTER_TAPER_UM + LO_SPLITTER_MMI_UM

#: On-die photodiode drawn inside the hybrid cell at each of its output ports. The
#: waveguide stub runs from the PD port plane into the absorber; the absorber sits on the
#: photodiode layer and the top-metal contact gives the detector pad a surface to reach.
#: Local coordinates: the PD port plane is at x = +HYBRID_HALF_LENGTH and the absorber
#: extends PD_CELL_EXTENSION_UM to the right of it.
PD_STUB_LENGTH_UM = 4.0
PD_ABSORBER_LENGTH_UM = 14.0
PD_CELL_EXTENSION_UM = PD_STUB_LENGTH_UM + PD_ABSORBER_LENGTH_UM
PD_HALF_HEIGHT_UM = 2.4
PD_CONTACT_LENGTH_UM = 10.0
PD_CONTACT_HALF_HEIGHT_UM = 3.0


def hybrid_pd_contact(cfg: AcceleratorConfig, sign: float) -> tuple[float, float]:
    """Hybrid cell-local centre of the top-metal contact on the POS or NEG photodiode."""
    return (
        HYBRID_HALF_LENGTH + PD_STUB_LENGTH_UM + 6.0,
        sign * HYBRID_PORT_PITCH / 2.0,
    )


def mzm_electrode_span(cfg: AcceleratorConfig) -> tuple[float, float]:
    """x range the drawn GSG traces occupy inside the MZM cell, slabs excluded."""
    return MZM_SPLIT_X, cfg.mod_length_um - MZM_SPLIT_X


#: Local mode index of the 0.8 x 0.3 um SiN strip at the comb lines, from the
#: Tidy3D mode solve in docs/mux-em-solve-plan.md.  Used to offset each mux ring
#: onto its comb line while the drawn gap to the shared bus stays 0.3 um.
MUX_RING_INDEX_CALIBRATION = (
    (1.545, 1.663809),
    (1.550, 1.663055),
    (1.555, 1.662305),
)


def _mux_mode_neff(wavelength_um: float) -> float:
    """Linear interpolation (extrapolation at the ends) of the strip mode index."""
    points = MUX_RING_INDEX_CALIBRATION
    if wavelength_um <= points[0][0]:
        (l0, n0), (l1, n1) = points[0], points[1]
    elif wavelength_um >= points[-1][0]:
        (l0, n0), (l1, n1) = points[-2], points[-1]
    else:
        for (l0, n0), (l1, n1) in zip(points, points[1:]):
            if l0 <= wavelength_um <= l1:
                break
    return n0 + (n1 - n0) * (wavelength_um - l0) / (l1 - l0)


def mux_ring_radii(cfg: AcceleratorConfig) -> list[float]:
    """Centreline radius of each mux ring, one per comb line.

    The config carries an explicit offset per ring from each ring's wide-band
    Meep fits and fresh slope trial: +34.6, +81.8 and +129.2 nm from
    ``ring_radius_um`` at the golden comb. Verification trials at the final radii
    keep all three rings within 20 pm (ring 0 +15.3 pm, ring 1 -5.6 pm, ring 2
    +0.3 pm), and ring 1 also includes its second fit. When the offsets do not
    match the comb-line count, the older mode-index estimate is used. The through
    and drop buses move with each ring, so the 0.3 um gap to both buses is kept.
    """
    wavelengths = [float(value) for value in cfg.wavelengths_um]
    if not wavelengths:
        return []
    offsets = tuple(float(value) for value in cfg.ring_radius_offsets_nm)
    if len(offsets) == len(wavelengths):
        return [cfg.ring_radius_um + offset * 1e-3 for offset in offsets]
    estimate = 2.0 * np.pi * cfg.ring_radius_um * _mux_mode_neff(wavelengths[0]) / wavelengths[0]
    order = max(1, int(round(estimate)))
    return [order * wavelength / (2.0 * np.pi * _mux_mode_neff(wavelength)) for wavelength in wavelengths]


def mux_ring_heaters(cfg: AcceleratorConfig) -> list[tuple[float, float]]:
    """Centre of each ring's TiN heater in the mux cell, one per comb line."""
    gap = cfg.drc_min_gap + 0.05
    pitch_x = 2.0 * cfg.ring_radius_um + 120.0
    centres = []
    for k, radius in enumerate(mux_ring_radii(cfg)):
        y_ring = -(radius + gap + cfg.wg_width)
        centres.append((MUX_X0 + k * pitch_x, y_ring + radius + 2.0))
    return centres


def route_lead_in(dx: float) -> float:
    """Length of the straight lead-in a connector starts with; its TiN trimmer sits here."""
    return min(60.0, 0.5 * max(dx, 1.0))


def mux_bus_span(cfg: AcceleratorConfig) -> tuple[float, float]:
    """x extent of the through bus inside the mux cell, for the floorplan."""
    pitch = 2.0 * cfg.ring_radius_um + 120.0
    return MUX_X0 - 80.0, MUX_X0 + (cfg.K - 1) * pitch + 60.0


MIN_STUB_JOIN_UM2 = 0.1
STUB_LANDING_STEP_UM = 0.1


def stub_landing_limit(cfg: AcceleratorConfig, core) -> float:
    """Furthest an access stub may extend into the design region.

    The analytic surrogate is a random fill whose islands can sit microns from the
    boundary, so it gets the loose limit. An ingested Tidy3D core is a real optimized
    design, so it gets the tight limit: a multi-micron lead there would reach for material
    far from the port and hide a design that is not port-connected.

    The tight limit is about the solved design, not the built mask. Thresholding a solved
    density cuts a sub-micron step off the taper at a port mouth (the step-43 core's IN_0
    mouth ends 0.26 um below its port band and OUT_1 0.18 um below), and that is a mask
    artifact the build repairs rather than a design error: ``pipeline.port_pad_repair``
    pads the port mouth (``port_pad_depth_um`` deep) where the pattern reaches within a
    minimum feature of it. The build records every pad in ``drc_core["port_pads"]`` and
    states it in ``drc_core["warnings"]``: the built geometry differs from the solved
    design at that port, while the S-matrix, and so the MVM, stay the core's solve. A port
    whose mask the pad cannot reach is not padded, and ``_stub_landing`` then fails the
    build instead of shipping a floating waveguide.
    """
    if core.backend == "analytic":
        return cfg.stub_landing_max_um
    return cfg.stub_landing_em_max_um


def _stub_landing(
    cfg: AcceleratorConfig,
    islands: list[gdstk.Polygon],
    y: float,
    side: float,
    port_name: str,
    max_extension_um: float,
) -> tuple[gdstk.Polygon, float]:
    """Extend an access stub from the design boundary until it joins an island.

    The thresholded surrogate has a void in front of some ports, and the nearest material
    can be a thin corner, so a fixed overlap cannot guarantee a connection. The stub walks
    inward until it shares at least ``MIN_STUB_JOIN_UM2`` with the pattern; a port that
    reaches ``max_extension_um`` without meeting material fails the build instead of
    shipping a floating waveguide.
    """
    half = 0.5 * cfg.wg_width
    boundary = side * 0.5 * cfg.design_lx
    start = boundary + side * cfg.stub_len
    depth = STUB_LANDING_STEP_UM
    while depth <= max_extension_um:
        tip = boundary - side * depth
        stub = gdstk.rectangle((min(start, tip), y - half), (max(start, tip), y + half))
        shared = gdstk.boolean([stub], islands, "and", precision=1e-4) or []
        join = sum(float(polygon.area()) for polygon in shared)
        if join >= MIN_STUB_JOIN_UM2:
            return stub, depth
        depth += STUB_LANDING_STEP_UM
    raise ValueError(
        f"core port {port_name} finds no island within {max_extension_um:.1f} um; "
        "the stub would be floating"
    )


def port_joins(
    cfg: AcceleratorConfig,
    islands: list[gdstk.Polygon],
    y: float,
    side: float,
    port_name: str,
    max_extension_um: float,
) -> bool:
    """Whether the access stub at ``port_name`` reaches an island within the limit.

    The same walk ``_stub_landing`` uses for the drawn stub, on the pattern the density
    produces, so the build can tell a port it can reach from one it cannot.
    """
    try:
        _stub_landing(cfg, islands, y, side, port_name, max_extension_um)
    except ValueError:
        return False
    return True


def _trim_near_stubs(
    cfg: AcceleratorConfig,
    islands: list[gdstk.Polygon],
    stubs: list[gdstk.Polygon],
) -> list[gdstk.Polygon]:
    """Keep non-joining islands at least the freeform gap rule away from the stubs.

    The stubs are added after the density cleaning, so an island can sit closer than
    ``drc_freeform_um`` to a stub without overlapping it. Islands that join a stub are
    left alone; every other island is trimmed by the keepout offset so the gap rule
    still holds after the stub is drawn.
    """
    if not stubs:
        return islands
    radius = cfg.drc_freeform_um + cfg.dl_opt
    keepout = gdstk.offset(
        stubs, radius, join="round", tolerance=1e-4, precision=1e-3, use_union=False
    )
    result: list[gdstk.Polygon] = []
    for island in islands:
        if any(gdstk.boolean([island], [stub], "and", precision=1e-3) for stub in stubs):
            result.append(island)
            continue
        result.extend(
            piece
            for piece in (gdstk.boolean([island], keepout, "not", precision=1e-3) or [])
            if piece.area() > 1e-6
        )
    return result


def freeform_core(
    cfg: AcceleratorConfig,
    core,
    polygons: list[list[tuple[float, float]]],
    freqs_hz: np.ndarray,
    repair_report: dict | None = None,
) -> tuple[pf.Component, dict[str, float]]:
    """Inverse-designed SiN scatterer with access waveguides and the bonded TFLN slab.

    The eight stubs are access waveguides: each runs from its chip port into the design
    region until it shares at least ``MIN_STUB_JOIN_UM2`` with an island. The landing depth
    per port is returned for the core report. The extension limit is 6 um for the analytic
    surrogate but 0.6 um for an ingested Tidy3D core, where a multi-micron lead would mean
    the design is not port-connected. The pipeline has already padded a mask step the tight
    limit cannot bridge (``pipeline.port_pad_repair``, named in ``drc_core["warnings"]``);
    a port still floating here has no island within the limit even after that repair, and
    the build fails instead of shipping a floating waveguide.
    """
    comp = pf.Component("FREEFORM_CORE", technology=pdk.require_installed(cfg))
    layer = cfg.layer("sin_core")

    # The stub must reach into the design region until it shares real area with an island.
    # A fixed 0.3 um overlap left four of the eight ports floating: the pattern has a void
    # in front of them, and the old "0.190 um minimum gap" was the stub-to-island gap, not
    # a pattern gap. The landing is now part of the build assertion, so a port cannot be
    # shipped unless its stub actually joins material.
    islands = [gdstk.Polygon(points) for points in polygons]
    if not islands:
        raise ValueError("the freeform core has no pattern polygons")
    landings: dict[str, float] = {}
    limit = stub_landing_limit(cfg, core)
    placed: list[tuple[gdstk.Polygon, float, float, str]] = []
    for i in range(cfg.N):
        y = cfg.port_y(i)
        for sign, port_name in ((-1.0, f"IN_{i}"), (1.0, f"OUT_{i}")):
            stub, depth = _stub_landing(cfg, islands, y, sign, port_name, limit)
            landings[port_name] = depth
            placed.append((stub, y, sign, port_name))

    stubs = [stub for stub, _, _, _ in placed]
    trimmed = _trim_near_stubs(cfg, islands, stubs)
    material = drc.merge(list(trimmed) + list(stubs))
    repaired, report = polygon_tools.repair_freeform_material(cfg, material)
    if repair_report is not None:
        repair_report.clear()
        repair_report.update(report)
    edited = bool(report["disks_added"] or report["residuals_trimmed"])
    if edited:
        # The repair can trim a port mouth or split its boundary edge. Draw the design
        # interior from the repaired polygons and add clean external access leads on
        # top; the leads lie outside the design box, so the solved mask weights do not
        # change and PhotonForge sees a single 0.8 um edge at every port.
        half_lx = 0.5 * cfg.design_lx
        design_box = gdstk.rectangle(
            (-half_lx, -0.5 * cfg.design_ly), (half_lx, 0.5 * cfg.design_ly)
        )
        inside = gdstk.boolean(repaired, [design_box], "and", precision=drc.GRID) or []
        for piece in inside:
            comp.add(layer, pf.Polygon(piece.points))
        for _stub, y, sign, _port_name in placed:
            x0 = sign * half_lx
            x1 = sign * (half_lx + cfg.stub_len)
            comp.add(
                layer,
                pf.Rectangle(
                    center=(0.5 * (x0 + x1), y),
                    size=(abs(x1 - x0), cfg.wg_width),
                ),
            )
    else:
        for island in trimmed:
            comp.add(layer, pf.Polygon(island.points))
        for stub, y, sign, port_name in placed:
            (x0, _), (x1, _) = stub.bounding_box()
            comp.add(
                layer,
                pf.Rectangle(
                    center=(0.5 * (x0 + x1), y), size=(x1 - x0, cfg.wg_width)
                ),
            )
    for stub, y, sign, port_name in placed:
        angle = 0.0 if sign < 0 else 180.0
        comp.add_port(
            pdk.port(cfg, (sign * (cfg.design_lx / 2 + cfg.stub_len), y), angle),
            port_name=port_name,
        )

    comp.add(
        cfg.layer("tfln_slab"),
        pf.Rectangle(center=(0.0, 0.0), size=(cfg.design_lx + 6.0, cfg.design_ly + 6.0)),
    )
    # Device marker: the freeform region is governed by the 140 nm scatterer rule, not the
    # 800 nm routing rule, so the chip-level waveguide DRC must skip it.
    comp.add(
        cfg.layer("exclude"),
        pf.Rectangle(
            center=(0.0, 0.0),
            size=(cfg.design_lx + 2 * cfg.stub_len + 1.0, cfg.design_ly + 1.0),
        ),
    )
    comp.add_model(smodels.core_model(core, freqs_hz), model_name="tidy3d_core")
    return comp, landings


def tfln_mzm(cfg: AcceleratorConfig, name: str, transmission: np.ndarray, freqs_hz: np.ndarray) -> pf.Component:
    """Push-pull TFLN Mach-Zehnder modulator with GSG travelling-wave electrodes."""
    comp = pf.Component(name, technology=pdk.require_installed(cfg))
    layer = cfg.layer("sin_core")
    width = cfg.wg_width
    length = cfg.mod_length_um
    arm_offset = 5.0          # push-pull arm separation / 2
    slab_width = 12.0         # 1x2 MMI splitter width
    slab_half = 15.0          # splitter / combiner slab length / 2
    taper_len = 20.0

    # Splitter: input taper into a multimode slab, then two tapered arms. Compared with a
    # point-to-point Y, the slab never narrows to zero, so the geometry is DRC clean.
    in_taper = pf.Path(origin=(0.0, 0.0), width=width)
    in_taper.segment(endpoint=(taper_len, 0.0), width=3.0)
    comp.add(layer, in_taper)
    comp.add(
        layer,
        pf.Rectangle(center=(taper_len + slab_half, 0.0), size=(2 * slab_half, slab_width)),
    )
    split_x = taper_len + 2 * slab_half
    for sign in (1.0, -1.0):
        out_taper = pf.Path(origin=(split_x, sign * arm_offset), width=3.0)
        out_taper.segment(endpoint=(split_x + taper_len, sign * arm_offset), width=width)
        comp.add(layer, out_taper)
        arm = pf.Path(origin=(split_x + taper_len, sign * arm_offset), width=width)
        arm.segment(endpoint=(length - split_x - taper_len, sign * arm_offset))
        comp.add(layer, arm)
        in_taper_out = pf.Path(origin=(length - split_x - taper_len, sign * arm_offset), width=width)
        in_taper_out.segment(endpoint=(length - split_x, sign * arm_offset), width=3.0)
        comp.add(layer, in_taper_out)

    comp.add(
        layer,
        pf.Rectangle(center=(length - taper_len - slab_half, 0.0), size=(2 * slab_half, slab_width)),
    )
    out_taper = pf.Path(origin=(length - taper_len, 0.0), width=3.0)
    out_taper.segment(endpoint=(length, 0.0), width=width)
    comp.add(layer, out_taper)

    # Bonded TFLN slab over the active section.
    comp.add(
        cfg.layer("tfln_slab"),
        pf.Rectangle(center=(length / 2, 0.0), size=(length - 2 * split_x, 2 * arm_offset + 24.0)),
    )

    # GSG electrodes: signal trace between the arms (push-pull field), grounds outside.
    comp.add(
        cfg.layer("rf_metal"),
        pf.Rectangle(center=(length / 2, 0.0), size=(length - 2 * split_x, 6.0)),
    )
    for sign in (1.0, -1.0):
        comp.add(
            cfg.layer("rf_metal"),
            pf.Rectangle(
                center=(length / 2, sign * MZM_GROUND_OFFSET),
                size=(length - 2 * split_x, 12.0),
            ),
        )

    comp.add_port(pdk.port(cfg, (0.0, 0.0), 0.0), port_name="OPT_IN")
    comp.add_port(pdk.port(cfg, (length, 0.0), 180.0), port_name="OPT_OUT")
    comp.add_model(smodels.two_port("OPT_IN", "OPT_OUT", transmission, freqs_hz), model_name="mzm")
    return comp


def wdm_mux(
    cfg: AcceleratorConfig,
    name: str,
    freqs_hz: np.ndarray,
    mux: smodels.MuxSMatrix | None = None,
) -> pf.Component:
    """Add-drop microring WDM multiplexer, one ring per comb line.

    Rings sit below a straight through bus. Each ring has its own radius offset
    (``mux_ring_radii``) so its cold resonance falls on its comb line; its drop
    waveguide and heater move with it, keeping the 0.3 um gap to the ring and to
    the shared through bus. Each drop waveguide leaves the ring plane downwards
    and exits on the left edge, with the ports ordered so the leftmost ring owns
    the highest port. That ordering keeps every drop path planar with no
    crossings.  The drop-port y positions stay on their original grid; the
    s-bend absorbs the small per-ring drop-plane shift.
    """
    comp = pf.Component(name, technology=pdk.require_installed(cfg))
    layer = cfg.layer("sin_core")
    width = cfg.wg_width
    gap = cfg.drc_min_gap + 0.05  # 50 nm margin over the foundry rule
    base_radius = cfg.ring_radius_um
    radii = mux_ring_radii(cfg)
    pitch_x = 2.0 * base_radius + 120.0
    x0 = MUX_X0
    # Distance from a ring centre to the centre of the adjacent bus: the ring's outer
    # radius, the coupler gap, and the bus's own half-width. Omitting the last term puts
    # the bus 0.1 um inside the ring, which shorts the resonator to both buses.
    nominal_y_ring = -(base_radius + gap + width)
    nominal_y_drop = nominal_y_ring - (base_radius + gap + width)

    ring_heaters = mux_ring_heaters(cfg)

    bus_x0 = x0 - 80.0
    bus_x1 = x0 + (cfg.K - 1) * pitch_x + 60.0
    comp.add(
        layer,
        pf.Rectangle(center=((bus_x0 + bus_x1) / 2, 0.0), size=(bus_x1 - bus_x0, width)),
    )
    comp.add_port(pdk.port(cfg, (bus_x1, 0.0), 180.0), port_name="BUS_OUT")

    for k in range(cfg.K):
        x_center = x0 + k * pitch_x
        radius = radii[k] if k < len(radii) else base_radius
        y_ring = -(radius + gap + width)
        y_drop = y_ring - (radius + gap + width)
        comp.add(
            layer,
            pf.Circle(
                center=(x_center, y_ring),
                radius=radius + width / 2,
                inner_radius=radius - width / 2,
                min_evals=PATH_EVALS,
            ),
        )
        # TiN heater over the top of the ring for resonance trimming onto the ITU grid.
        # Its drawn size stays at the nominal bore so every ring has one heater footprint.
        heater_x, heater_y = ring_heaters[k]
        comp.add(
            cfg.layer("heater"),
            pf.Rectangle(center=(heater_x, heater_y), size=(1.4 * base_radius, 2.4)),
        )

        # Ports descend with k so no drop path crosses another: the leftmost ring owns the
        # highest port and each path rises to the drop plane to the right of the previous
        # ring's coupling section.
        y_port = nominal_y_drop - 40.0 - k * 40.0
        drop = pf.Path(origin=(0.0, y_port), width=width)
        drop.segment(endpoint=(x_center - MUX_LEAD, y_port))
        drop.s_bend(endpoint=(x_center - 40.0, y_drop), euler_fraction=0.5, min_evals=PATH_EVALS)
        drop.segment(endpoint=(x_center + 35.0, y_drop))
        comp.add(layer, drop)
        comp.add_port(pdk.port(cfg, (0.0, y_port), 0.0), port_name=f"CH_IN_{k}")

    comp.add_model(
        smodels.mux_model(cfg, freqs_hz, mux=mux),
        model_name="ring_mux" if mux is None else "tidy3d_mux",
    )
    return comp


def homodyne_hybrid(cfg: AcceleratorConfig, name: str, freqs_hz: np.ndarray) -> pf.Component:
    """2x2 3 dB directional coupler acting as a 180 degree balanced homodyne hybrid."""
    comp = pf.Component(name, technology=pdk.require_installed(cfg))
    layer = cfg.layer("sin_core")
    width = cfg.wg_width
    center_sep = width + cfg.drc_min_gap + 0.05
    port_pitch = HYBRID_PORT_PITCH
    coupler_half = 20.0
    half_length = HYBRID_HALF_LENGTH  # 50 um per transition: the 20 um version bent at R ~ 10 um

    for sign in (1.0, -1.0):
        path = pf.Path(origin=(-half_length, sign * port_pitch / 2), width=width)
        path.s_bend(endpoint=(-coupler_half, sign * center_sep / 2), euler_fraction=0.5, min_evals=PATH_EVALS)
        path.segment(endpoint=(coupler_half, sign * center_sep / 2))
        path.s_bend(endpoint=(half_length, sign * port_pitch / 2), euler_fraction=0.5, min_evals=PATH_EVALS)
        comp.add(layer, path)

    # Thermo-optic phase trimmer on the LO arm to lock the homodyne reference phase.
    comp.add(
        cfg.layer("heater"),
        pf.Rectangle(center=HYBRID_LO_HEATER, size=HYBRID_LO_HEATER_SIZE),
    )

    # On-die balanced photodiodes: each output port ends on a waveguide stub and an
    # absorber on the photodiode layer, with a top-metal contact. The optical model still
    # sees the hybrid's two PD ports as the detector planes, so the chip S-matrix and its
    # port names do not move; the detector pads are drawn in the top cell by ``layout``.
    for sign in (1.0, -1.0):
        y = sign * port_pitch / 2.0
        comp.add(
            layer,
            pf.Rectangle(
                center=(half_length + 0.5 * PD_STUB_LENGTH_UM, y),
                size=(PD_STUB_LENGTH_UM, width),
            ),
        )
        comp.add(
            cfg.layer("photodiode"),
            pf.Rectangle(
                center=(half_length + PD_STUB_LENGTH_UM + 0.5 * PD_ABSORBER_LENGTH_UM, y),
                size=(PD_ABSORBER_LENGTH_UM, 2.0 * PD_HALF_HEIGHT_UM),
            ),
        )
        contact_x, contact_y = hybrid_pd_contact(cfg, sign)
        comp.add(
            cfg.layer("rf_metal"),
            pf.Rectangle(
                center=(contact_x, contact_y),
                size=(PD_CONTACT_LENGTH_UM, 2.0 * PD_CONTACT_HALF_HEIGHT_UM),
            ),
        )

    comp.add_port(pdk.port(cfg, (-half_length, port_pitch / 2), 0.0), port_name="SIG_IN")
    comp.add_port(pdk.port(cfg, (-half_length, -port_pitch / 2), 0.0), port_name="LO_IN")
    comp.add_port(pdk.port(cfg, (half_length, port_pitch / 2), 180.0), port_name="PD_POS")
    comp.add_port(pdk.port(cfg, (half_length, -port_pitch / 2), 180.0), port_name="PD_NEG")
    comp.add_model(smodels.hybrid_model(cfg, freqs_hz), model_name="hybrid")
    return comp


def lo_edge_route(
    cfg: AcceleratorConfig,
    name: str,
    freqs_hz: np.ndarray,
    edge_offset_um: float = 0.0,
) -> pf.Component:
    """Edge launch that brings one hybrid's LO input out to the right die edge.

    The hybrid's ``LO_IN`` port is on its left face and faces ``+x``. An edge fibre enters
    from the right going ``-x``, so the route leaves the edge at ``EDGE``, runs left below
    the hybrid, turns through a hairpin and comes back right into ``LO`` on the hybrid's
    left face. The two legs are ``LO_ROUTE_DROP_UM`` (80 um) apart, which is twice the
    40 um minimum bend radius. Local coordinates put ``EDGE`` at the origin, so placing the
    component at the right edge puts ``LO`` exactly on the hybrid's port. ``edge_offset_um``
    is how far the die edge sits past the hybrid's PD port plane (the detector pads push it
    out), and lengthens the first leg by the same amount.
    """
    comp = pf.Component(name, technology=pdk.require_installed(cfg))
    layer = cfg.layer("sin_core")
    width = cfg.wg_width
    drop = LO_ROUTE_DROP_UM
    lo_x = -(2.0 * HYBRID_HALF_LENGTH + edge_offset_um)
    turn_x = 2.0 * HYBRID_HALF_LENGTH + edge_offset_um + LO_ROUTE_RETURN_UM
    path = pf.Path(origin=(0.0, 0.0), width=width)
    path.segment(endpoint=(-turn_x, 0.0))
    path.bezier(
        [
            (-turn_x - LO_ROUTE_CONTROL_UM, 0.0),
            (-turn_x - LO_ROUTE_CONTROL_UM, drop),
            (-turn_x, drop),
        ],
        min_evals=PATH_EVALS,
    )
    path.segment(endpoint=(lo_x, drop))
    comp.add(layer, path)
    comp.add_port(pdk.port(cfg, (0.0, 0.0), 180.0), port_name="EDGE")
    comp.add_port(pdk.port(cfg, (lo_x, drop), 180.0), port_name="LO")
    length = float(path.length())
    comp.add_model(
        smodels.route_model(cfg, length, freqs_hz, ports=("EDGE", "LO")),
        model_name="route",
    )
    return comp


def lo_splitter(cfg: AcceleratorConfig, name: str, count: int, freqs_hz: np.ndarray) -> pf.Component:
    """1 x N MMI star coupler used to fan a single LO comb out to every hybrid.

    Kept as a standalone component in this revision: the golden-build chip takes the LO
    comb through per-hybrid fibre ports, which keeps the photonic layer crossing free. The
    splitter is DRC-checked and exported for the next revision.
    """
    comp = pf.Component(name, technology=pdk.require_installed(cfg))
    layer = cfg.layer("sin_core")
    width = cfg.wg_width
    taper_len = LO_SPLITTER_TAPER_UM
    mmi_len = LO_SPLITTER_MMI_UM
    pitch = LO_SPLITTER_PITCH_UM
    slab_width = (count - 1) * pitch + LO_SPLITTER_SLAB_MARGIN_UM
    x_slab0 = taper_len
    x_slab1 = taper_len + mmi_len

    in_taper = pf.Path(origin=(0.0, 0.0), width=width)
    in_taper.segment(endpoint=(taper_len, 0.0), width=3.2)
    comp.add(layer, in_taper)
    comp.add(
        layer,
        pf.Rectangle(center=((x_slab0 + x_slab1) / 2, 0.0), size=(mmi_len, slab_width)),
    )

    for i in range(count):
        y = (i - (count - 1) / 2) * pitch
        taper = pf.Path(origin=(x_slab1, y), width=3.2)
        taper.segment(endpoint=(x_slab1 + taper_len, y), width=width)
        comp.add(layer, taper)
        comp.add_port(pdk.port(cfg, (x_slab1 + taper_len, y), 180.0), port_name=f"LO_OUT_{i}")

    comp.add_port(pdk.port(cfg, (0.0, 0.0), 0.0), port_name="LO_IN")
    comp.add_model(smodels.lo_splitter_model(cfg, count, freqs_hz), model_name="mmi_star")
    return comp


def _connector_path(cfg: AcceleratorConfig, dx: float, dy: float) -> pf.Path:
    """Monotonic connector spine from ``(0, 0)`` to ``(dx, dy)``.

    PhotonForge's Euler S-bend loops backwards inside its bounding box when the vertical
    offset is many times the horizontal run. A cubic Bezier with horizontal tangents at
    both ends stays monotonic in x and y for every offset, so lanes with the same dx keep
    their vertical order and cannot cross.
    """
    lead_in = route_lead_in(dx)
    path = pf.Path(origin=(0.0, 0.0), width=cfg.wg_width)
    path.segment(endpoint=(lead_in, 0.0))
    if abs(dy) < 1e-9:
        path.segment(endpoint=(dx, 0.0))
    else:
        control = 0.5 * (dx - lead_in)
        path.bezier(
            [(lead_in + control, 0.0), (dx - control, dy), (dx, dy)],
            min_evals=PATH_EVALS,
        )
    return path


def s_connector(cfg: AcceleratorConfig, name: str, dx: float, dy: float, freqs_hz: np.ndarray) -> pf.Component:
    """Planar connector between two collinear-facing ports: straight or monotonic S-bend.

    Port ``A`` sits at the origin facing ``+x`` and port ``B`` at ``(dx, dy)`` facing ``-x``,
    so placing the reference at the start port lands ``B`` exactly on the target.
    """
    comp = pf.Component(name, technology=pdk.require_installed(cfg))
    lead_in = route_lead_in(dx)
    path = _connector_path(cfg, dx, dy)
    comp.add(cfg.layer("sin_core"), path)
    # TiN phase trimmer on the straight lead-in: every lane needs an independent phase
    # reference at the core input, because lithographic path-length errors are far larger
    # than a wavelength even when the layout is nominally matched.
    comp.add(
        cfg.layer("heater"),
        pf.Rectangle(center=(0.5 * lead_in, 0.0), size=(0.8 * lead_in, 2.4)),
    )
    comp.add_port(pdk.port(cfg, (0.0, 0.0), 0.0), port_name="A")
    comp.add_port(pdk.port(cfg, (dx, dy), 180.0), port_name="B")
    length = float(path.length())
    comp.add_model(smodels.route_model(cfg, length, freqs_hz, ports=("A", "B")), model_name="route")
    return comp
