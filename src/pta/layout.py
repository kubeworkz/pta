"""Full-chip assembly: floorplan, connections, DRC and GDSII export.

The floorplan is a left-to-right dataflow:

``COMB_SIG_IN_i_k -> TFLN MZM -> ring WDM mux -> freeform core -> homodyne hybrid -> PD``

with the LO comb delivered to each hybrid's ``COMB_LO_IN_i`` port. Every connection between
blocks is an explicit Euler S-bend of known length, so the layout has no crossings, no
overlaps between unrelated waveguides and a deterministic S-matrix.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import photonforge as pf

from . import blocks, pdk, smodels
from .config import AcceleratorConfig

# -- pads ---------------------------------------------------------------------
# §6's proposed terminals, drawn so the electrical contract has something to land on.
# A pad is a square of metal on the layer its own device already uses, plus the passivation
# opening over it, joined to that device by a lead that starts inside the device's shape and
# ends inside the pad. Nothing is placed outside the existing die: the RF pads go into the
# free row above or below their modulator and the heater pads sit within their own lane, so
# ``bounds_um`` does not move and no pad is an island (the heater count is the merged
# layer-(10, 0) component count, and a detached pad would raise it).
PAD_UM = 40.0
PAD_ROW_UM = 63.0  # MZM pad row, from the modulator centreline
RING_PAD_DROP_UM = 55.0  # ring pad row, below the mux centreline

#: Half-height of the drawn MZM cell, um: the electrode slab and its ground traces reach this
#: far past the waveguide stack, so the outermost lane's envelope ends on it. ``blocks.tfln_mzm``
#: draws ``2 * arm_offset + 24.0`` across, which is 24 um either side of the centreline.
MZM_HALF_HEIGHT_UM = 24.0

#: Wafer the die-count figure is quoted on, and the exclusion its grid is fitted inside.
WAFER_DIAMETER_MM = 200.0
WAFER_EDGE_EXCLUSION_MM = 3.0

#: What :func:`dies_per_wafer` counts, in one line. The sweep writes it beside every
#: ``dies_per_200mm_wafer`` so the number cannot be read as a square grid drawn around the
#: wafer -- the grid it replaced overcounted by a third for a die this elongated.
DIE_COUNT_BASIS = (
    "rows laid along the wafer edge in both orientations, alternate rows set back half a die, "
    "die counted when all four corners are inside the usable radius; gross count, no kerf or "
    "edge die, no per-die rotation within a row"
)
LO_PAD_RISE_UM = 24.0  # LO-arm pad row, above the hybrid centreline
RF_LEAD_UM = 6.0
HEATER_LEAD_UM = 4.0


@dataclass
class LayoutResult:
    component: pf.Component
    blocks: list[dict[str, Any]] = field(default_factory=list)
    connections: list[dict[str, Any]] = field(default_factory=list)
    ports: dict[str, dict[str, Any]] = field(default_factory=dict)
    terminals: list[dict[str, Any]] = field(default_factory=list)
    nets: list[dict[str, Any]] = field(default_factory=list)
    floorplan: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return _bounds_of(self.component)

    def declared_joints(self) -> dict[tuple[str, str], list[tuple[float, float]]]:
        """Reference pairs the floorplan declares jointed, and where.

        A connection record names the route cell, the two blocks it joins, and the port
        coordinates at both ends. The material joints are route-to-block at those ports, so
        each pair is declared together with the coordinate it is allowed to touch at. The
        DRC uses this to reject two unrelated nets drawn edge to edge *and* a declared route
        that happens to touch its block somewhere other than the port it was routed to.
        """
        joints: dict[tuple[str, str], list[tuple[float, float]]] = {}
        for connection in self.connections:
            route = str(connection["name"])
            source, _, _ = str(connection["from"]).partition(".")
            target, _, _ = str(connection["to"]).partition(".")
            source_point = tuple(float(v) for v in connection["source_um"])
            target_point = tuple(float(v) for v in connection["target_um"])
            for first, second, point in (
                (route, source, source_point),
                (route, target, target_point),
            ):
                joints.setdefault(tuple(sorted((first, second))), []).append(point)  # type: ignore[arg-type]
        return joints

    def manifest(self) -> dict[str, Any]:
        x0, y0, x1, y1 = self.bounds
        return {
            "chip": self.component.name,
            "bounds_um": {"x_min": x0, "y_min": y0, "x_max": x1, "y_max": y1,
                          "width": x1 - x0, "height": y1 - y0},
            "floorplan_um": self.floorplan,
            "blocks": self.blocks,
            "connections": self.connections,
            "ports": self.ports,
            "terminals": self.terminals,
            "nets": self.nets,
            "warnings": self.warnings,
        }


def _bounds_of(component: pf.Component) -> tuple[float, float, float, float]:
    values = np.asarray(component.bounds(), dtype=float).reshape(-1)
    if values.size != 4:
        raise ValueError(f"unexpected bounds shape from PhotonForge: {values}")
    return tuple(float(value) for value in values)  # type: ignore[return-value]


def _describe(component: pf.Component, kind: str, model: str, status: str) -> dict[str, Any]:
    x0, y0, x1, y1 = _bounds_of(component)
    return {
        "name": component.name,
        "kind": kind,
        "model": model,
        "status": status,
        "ports": {name: {"center": [float(c) for c in port.center],
                         "direction": float(port.input_direction)}
                  for name, port in component.ports.items()},
        "bounds_um": [x0, y0, x1, y1],
    }


def die_envelope_um(cfg: AcceleratorConfig) -> dict[str, float]:
    """Drawn width and height of the chip, from the floorplan arithmetic, drawing nothing.

    ``build_chip`` places the blocks left to right and the envelope falls out of that chain,
    so the cost of a longer electrode becomes a number a sweep can afford: ``mod_length_mm``
    only moves x, the lane bank only moves y. Every term below is a floorplan offset, not a
    fit: ``tests/test_metrics.py`` holds the result to the bounds of a real build at two
    electrode lengths, so a floorplan change that is not mirrored here fails instead of
    quietly mis-costing the trade.
    """
    width = (
        cfg.mod_length_um
        + 600.0  # mux_x: ring-bus clearance after the MZM bank
        + blocks.mux_bus_span(cfg)[1]  # x extent of the mux through-bus
        + 3200.0  # lane fan-in into the core
        + cfg.design_lx  # freeform region
        + 2.0 * cfg.stub_len  # access stubs either side of it
        + 2200.0  # core output to the hybrid
        + 70.0  # PD reference plane past the hybrid
    )
    height = (
        (cfg.N - 1) * cfg.lane_pitch
        + (cfg.K - 1) * cfg.fiber_pitch
        + 2.0 * MZM_HALF_HEIGHT_UM
    )
    return {"width_um": width, "height_um": height}


def dies_per_wafer(
    width_mm: float,
    height_mm: float,
    diameter_mm: float = WAFER_DIAMETER_MM,
    edge_mm: float = WAFER_EDGE_EXCLUSION_MM,
) -> int:
    """Gross dies placeable on a round wafer, laid out in rows that follow the edge.

    A die counts only when all four of its corners are inside the usable radius, so the
    figure is a placement rather than a square grid drawn around the wafer: for an 11.8 x
    2.2 mm die the grid overcounts by about a third -- 1408 against the 1059 placed here --
    because the grid's corners sit outside the circle. Rows are laid in both orientations,
    alternate rows are set back half a die (the
    brick offset a saw street uses anyway), and the row phase is searched instead of being
    fixed at the centre. It is still a gross count: no kerf, no edge die, no per-die rotation
    inside a row, which is worth a few percent for a die this elongated and is not modelled.

    ``tests/test_metrics.py`` checks the result against an independent corner-by-corner
    placement, so a layout change here cannot quietly ship a number the wafer cannot hold.
    """
    if width_mm <= 0.0 or height_mm <= 0.0:
        return 0
    radius = diameter_mm / 2.0 - edge_mm
    best = 0
    for w, h in ((width_mm, height_mm), (height_mm, width_mm)):
        for phase in range(8):
            y = -radius + phase * h / 8.0
            total = 0
            row = 0
            while y + h <= radius + 1e-9:
                outer = max(abs(y), abs(y + h))
                half = math.sqrt(max(0.0, radius * radius - outer * outer))
                # Alternate rows are set back half a die; the row's dies start at the edge.
                usable = 2.0 * half - (0.5 * w if row % 2 else 0.0)
                total += int(usable // w) if usable > 0.0 else 0
                y += h
                row += 1
            best = max(best, total)
    return best


def core_status(backend: str) -> str:
    """Manifest status for the core block, from the S-matrix's backend string.

    ``em_verified`` is reserved for a core a solve produced. The analytic surrogate is
    ``analytic`` like every other block, and a legacy npz with no backend string is
    ``unverified``: it is in the build, but it is neither a solve nor a model we can name,
    so the manifest must not pass it off as either.
    """
    if backend == "analytic":
        return "analytic"
    if backend == "unknown":
        return "unverified"
    return "em_verified"


def build_chip(
    cfg: AcceleratorConfig,
    core,
    polygons: list[list[tuple[float, float]]],
    freqs_hz: np.ndarray,
    warnings: list[str] | None = None,
) -> LayoutResult:
    """Assemble the full accelerator chip.

    Every MZM is evaluated at a single point, ``V = V_pi``, where its field transmission is
    1, so the solved S-matrix is the linear kernel of the machine; the operand is applied as
    a signed modulation depth during verification. That keeps one layout valid for every
    input vector. ``V = V_pi`` is that evaluation point -- one end of the drive range -- and
    not a bias held under the operand: ``weights.drive_voltages`` swings about the null.

    Args:
        cfg: build configuration.
        core: :class:`pta.core.CoreModel` for the freeform core.
        polygons: DRC-clean freeform polygons in micrometres.
        freqs_hz: comb frequencies used for every model.
        warnings: core-report lines (``pipeline.port_pad_warnings``) naming every port the
            build had to pad. The manifest carries them, so a padded ingested core is
            visible without opening ``drc_core.json``.
    """
    pdk.install(cfg)

    result = LayoutResult(
        component=pf.Component("PTA_GOLDEN_BUILD"),
        warnings=[str(line) for line in warnings or ()],
    )
    top = result.component

    core_comp, _ = blocks.freeform_core(cfg, core, polygons, freqs_hz)
    hybrid_comp = blocks.homodyne_hybrid(cfg, "HOMODYNE_HYBRID", freqs_hz)
    result.blocks.append(
        _describe(core_comp, "freeform_core", "tidy3d", core_status(core.backend))
    )
    result.blocks.append(_describe(hybrid_comp, "homodyne_hybrid", "ideal_2x2", "analytic"))

    # -- floorplan ---------------------------------------------------------
    mzm_x = 0.0
    mzm_len = cfg.mod_length_um
    mux_x = mzm_len + 600.0
    mux_bus_x1 = blocks.mux_bus_span(cfg)[1]
    # The lane fan-in has to absorb up to (N-1)/2 lane pitches of vertical offset. Keep the
    # horizontal run long enough that the S-bends stay gentle: steep S-bends fold their own
    # inner edge and violate the width rule.
    core_in_x = mux_x + mux_bus_x1 + 3200.0
    core_center_x = core_in_x + cfg.design_lx / 2 + cfg.stub_len
    core_out_x = core_center_x + cfg.design_lx / 2 + cfg.stub_len
    hybrid_x = core_out_x + 2200.0
    result.floorplan = {
        "mzm_x": mzm_x,
        "mzm_length": mzm_len,
        "mux_x": mux_x,
        "core_in_x": core_in_x,
        "core_center_x": core_center_x,
        "core_out_x": core_out_x,
        "hybrid_x": hybrid_x,
        "lane_pitch": cfg.lane_pitch,
    }

    core_ref = top.add_reference(core_comp).translate((core_center_x, 0.0))

    def terminal(
        name: str,
        kind: str,
        role: str,
        anchor: str,
        attach: tuple[float, float],
        pad: tuple[float, float],
        lead_width: float,
        jog_y: float | None = None,
        **extra: Any,
    ) -> None:
        """Draw one pad with a lead into its device, and record it for the manifest.

        ``attach`` is a point inside the device's own drawn shape (an electrode trace, a
        heater, a ground plane) and ``pad`` the pad centre. The lead runs from the attach
        point into the pad, so the pad is the same net as the device: it adds no isolated
        polygon to the layer and no electrical model of its own. The passivation opening
        goes on the pad layer, which is what makes it a bondable opening rather than a
        metal patch.
        """
        layer_name = "rf_metal" if kind == "rf" else "heater"
        layer = cfg.layer(layer_name)
        (ax, ay), (px, py) = attach, pad
        if jog_y is not None and px != ax:
            # Down (or up) from the device, across, then down again. The routes fanning
            # out of one block use this so their leads nest instead of meeting: each jog
            # sits at its own height and each drop at its own x.
            top.add(
                layer,
                pf.Rectangle(center=(ax, 0.5 * (ay + jog_y)), size=(lead_width, abs(jog_y - ay))),
            )
            top.add(
                layer,
                pf.Rectangle(
                    center=(0.5 * (ax + px), jog_y), size=(abs(px - ax) + lead_width, lead_width)
                ),
            )
            top.add(
                layer,
                pf.Rectangle(center=(px, 0.5 * (jog_y + py)), size=(lead_width, abs(py - jog_y))),
            )
        else:
            if px != ax:
                top.add(
                    layer,
                    pf.Rectangle(
                        center=(0.5 * (ax + px), ay), size=(abs(px - ax) + lead_width, lead_width)
                    ),
                )
            if abs(py - ay) > 1e-9:
                top.add(
                    layer,
                    pf.Rectangle(center=(px, 0.5 * (ay + py)), size=(lead_width, abs(py - ay))),
                )
        top.add(layer, pf.Rectangle(center=(px, py), size=(PAD_UM, PAD_UM)))
        top.add(cfg.layer("oxide_open"), pf.Rectangle(center=(px, py), size=(PAD_UM, PAD_UM)))
        result.terminals.append(
            {
                "name": name,
                "net": f"NET_{name}",
                "kind": kind,
                "role": role,
                "anchor": anchor,
                "layer": layer_name,
                "layer_xy": [int(value) for value in cfg.layer(layer_name)],
                "center_um": [float(px), float(py)],
                "pad_size_um": [PAD_UM, PAD_UM],
                "attach_um": [float(ax), float(ay)],
                "lead_width_um": lead_width,
                **extra,
            }
        )

    def connect(
        ref_a: pf.Reference,
        port_a: str,
        ref_b: pf.Reference,
        port_b: str,
        name: str,
    ) -> tuple[tuple[float, float], float]:
        """Route from ``ref_a.port_a`` to ``ref_b.port_b`` and record the declared joint.

        The target is resolved from the destination port, not passed as bare coordinates, so
        the manifest names both references and the DRC can verify that every butt joint on
        the chip is one the floorplan intended.
        """
        port = ref_a[port_a]
        target_port = ref_b[port_b]
        source = (float(port.center[0]), float(port.center[1]))
        target = (float(target_port.center[0]), float(target_port.center[1]))
        dx = target[0] - source[0]
        dy = target[1] - source[1]
        if dx <= 1.0:
            raise ValueError(f"{name}: no horizontal room to route ({dx:.1f} um)")
        connector = blocks.s_connector(cfg, name, dx, dy, freqs_hz)
        top.add_reference(connector).translate(port.center)
        result.connections.append(
            {
                "name": name,
                "from": f"{ref_a.component_name}.{port_a}",
                "to": f"{ref_b.component_name}.{port_b}",
                "source_um": [source[0], source[1]],
                "target_um": [target[0], target[1]],
                "dx_um": dx,
                "dy_um": dy,
            }
        )
        return source, dx

    for i in range(cfg.N):
        lane_y = (i - (cfg.N - 1) / 2.0) * cfg.lane_pitch

        mux = blocks.wdm_mux(cfg, f"WDM_MUX_L{i}", freqs_hz)
        mux_ref = top.add_reference(mux).translate((mux_x, lane_y))
        result.blocks.append(_describe(mux, "wdm_mux", "ring_lorentzian", "analytic"))

        # One heater pad per mux ring, hanging below its trimmer inside this lane.
        for k, (ring_x, ring_y) in enumerate(blocks.mux_ring_heaters(cfg)):
            terminal(
                f"HEAT_RING_L{i}_C{k}",
                "thermal",
                "mux_ring",
                f"WDM_MUX_L{i}",
                attach=(mux_x + ring_x, lane_y + ring_y - 1.2),
                pad=(mux_x + ring_x, lane_y + ring_y - RING_PAD_DROP_UM),
                lead_width=HEATER_LEAD_UM,
                lane=i,
                line=k,
            )

        # -- input lanes: K modulators, one per comb line -------------------
        # Rows descend with k because the mux drops descend with k (each drop must pass
        # below the coupling section of the ring to its left). Ascending rows here made the
        # three connectors cross each other in every lane.
        for k in range(cfg.K):
            mzm_y = lane_y - (k - (cfg.K - 1) / 2.0) * cfg.fiber_pitch
            transfer = smodels.mzm_transfer(cfg, np.full(cfg.K, cfg.v_pi), freqs_hz)
            mzm = blocks.tfln_mzm(cfg, f"MZM_L{i}_C{k}", transfer, freqs_hz)
            mzm_ref = top.add_reference(mzm).translate((mzm_x, mzm_y))
            top.add_port(mzm_ref["OPT_IN"], port_name=f"COMB_SIG_IN_{i}_{k}")
            result.blocks.append(_describe(mzm, "tfln_mzm", "analytic_push_pull", "analytic"))

            # RF_P lands on the signal trace (the travelling-wave line between the arms),
            # RF_N on the ground plane either side of it, because a differential drive is
            # what the GSG drawing applies. The signal trace ends at the combiner slab, so
            # the pad reaches it from beyond that end rather than crossing the grounds.
            # The bottom modulator's pads go below it and the other two above, which keeps
            # every pad inside the die.
            _, electrode_x1 = blocks.mzm_electrode_span(cfg)
            pad_side = -1.0 if k == 0 else 1.0
            terminal(
                f"RF_P_MZM_L{i}_C{k}",
                "rf",
                "mzm_rf_p",
                f"MZM_L{i}_C{k}",
                attach=(mzm_x + electrode_x1 - 10.0, mzm_y),
                pad=(mzm_x + electrode_x1 + 20.0, mzm_y + pad_side * PAD_ROW_UM),
                lead_width=RF_LEAD_UM,
                lane=i,
                line=k,
            )
            terminal(
                f"RF_N_MZM_L{i}_C{k}",
                "rf",
                "mzm_rf_n",
                f"MZM_L{i}_C{k}",
                attach=(
                    mzm_x + electrode_x1 - 30.0,
                    mzm_y + pad_side * blocks.MZM_GROUND_OFFSET,
                ),
                pad=(mzm_x + electrode_x1 - 30.0, mzm_y + pad_side * PAD_ROW_UM),
                lead_width=RF_LEAD_UM,
                lane=i,
                line=k,
            )

            source, dx = connect(
                mzm_ref, "OPT_OUT", mux_ref, f"CH_IN_{k}", f"ROUTE_MZM_L{i}_C{k}"
            )
            # The route's lead-in trimmer is at the flat start of the connector, and the pad
            # is the trimmer's own centre widened to bondable size: it surrounds the heater,
            # so it needs no lead and cannot grow the die.
            lead_in = blocks.route_lead_in(dx)
            terminal(
                f"HEAT_ROUTE_MZM_L{i}_C{k}",
                "thermal",
                "route_lead_in",
                f"ROUTE_MZM_L{i}_C{k}",
                attach=(source[0] + 0.5 * lead_in, source[1]),
                pad=(source[0] + 0.5 * lead_in, source[1]),
                lead_width=HEATER_LEAD_UM,
                lane=i,
                line=k,
            )

        # -- mux bus into core input --------------------------------------
        source, dx = connect(mux_ref, "BUS_OUT", core_ref, f"IN_{i}", f"ROUTE_IN_{i}")
        lead_in = blocks.route_lead_in(dx)
        terminal(
            f"HEAT_ROUTE_IN_{i}",
            "thermal",
            "route_lead_in",
            f"ROUTE_IN_{i}",
            attach=(source[0] + 0.5 * lead_in, source[1]),
            pad=(source[0] + 0.5 * lead_in, source[1]),
            lead_width=HEATER_LEAD_UM,
            lane=i,
        )

        # -- core output into homodyne hybrid -----------------------------
        hybrid_ref = top.add_reference(hybrid_comp).translate((hybrid_x, lane_y))
        source, dx = connect(core_ref, f"OUT_{i}", hybrid_ref, "SIG_IN", f"ROUTE_OUT_{i}")
        # The core's output ports sit within a few micrometres of each other, so a pad hung
        # straight below its trimmer would land on its neighbour. These leads leave from the
        # left edge of the trimmer, run left at the trimmer's own height and then drop in
        # their own column, the leftmost pad belonging to the highest lane: a lead only ever
        # crosses a column to the left of its own, and those belong to lanes above it.
        column = source[0] - 80.0 - 60.0 * i
        terminal(
            f"HEAT_ROUTE_OUT_{i}",
            "thermal",
            "route_lead_in",
            f"ROUTE_OUT_{i}",
            attach=(source[0] + 6.0, source[1]),
            pad=(column, source[1] - 120.0 - 60.0 * i),
            # 2 um, not 4: the core's output ports are 4 um apart, so a wider lead would
            # touch the neighbouring lead along its own edge.
            lead_width=2.0,
            lane=i,
        )

        # The hybrid's LO-arm trimmer gets its pad above the coupler, clear of the LO
        # waveguide and of the route trimmers below the signal line.
        lo_x, lo_y = blocks.HYBRID_LO_HEATER
        terminal(
            f"HEAT_LO_{i}",
            "thermal",
            "hybrid_lo_arm",
            hybrid_comp.name,
            attach=(hybrid_x + lo_x, lane_y + lo_y + 0.5 * blocks.HYBRID_LO_HEATER_SIZE[1]),
            pad=(hybrid_x + lo_x, lane_y + LO_PAD_RISE_UM),
            lead_width=HEATER_LEAD_UM,
            lane=i,
        )

        top.add_port(hybrid_ref["LO_IN"], port_name=f"COMB_LO_IN_{i}")
        top.add_port(hybrid_ref["PD_POS"], port_name=f"PD_POS_{i}")
        top.add_port(hybrid_ref["PD_NEG"], port_name=f"PD_NEG_{i}")

    # -- nets ---------------------------------------------------------------
    # One net per pad. The chip draws a single pad for each drive, return and trimmer, so the
    # netlist's job is to say what a pad *is* electrically — which device, which side — not
    # to merge pads. It is the list to extend when two pads come to share a net, a common
    # ground or a daisy-chained heater bus being the obvious candidates.
    net_kind = {"mzm_rf_p": "rf_signal", "mzm_rf_n": "rf_return"}
    result.nets = [
        {
            "name": terminal["net"],
            "kind": net_kind.get(terminal["role"], "thermal"),
            "pads": [terminal["name"]],
            "device": terminal["anchor"],
            "role": terminal["role"],
        }
        for terminal in result.terminals
    ]

    top.add_model(pf.CircuitModel(), model_name="accelerator_circuit")

    for name, port in top.ports.items():
        result.ports[name] = {
            "center": [float(c) for c in port.center],
            "direction": float(port.input_direction),
        }
    return result


def export_gds(component: pf.Component, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    component.write_gds(str(path))
    return path


def save_manifest(payload: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    return path
