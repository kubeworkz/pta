"""Is the 2.0 um port monitor reading a guided mode, or the slab it sits on?

The epoch objective is `adjoint_probe.make_objective`, which for every row of the schedule record
reduces to the plain overlap: the throughput shortfall never binds. That overlap is phase- and
gain-invariant, so it can be high while the two port amplitudes are not the device at all. The
chain's later maps make that suspicion concrete -- `pta`'s `blocks.freeform_core` refuses them
because `IN_0` and `OUT_1` have no SiN within 0.6 um -- and this probe measures the mechanism
instead of arguing it:

  * `port_connection` reads a projected map and reports, for each of the four ports, how much
    SiN sits in the stub's 0.8 um footprint at the design edge and how far the nearest material
    is. A port with nothing there is a floating stub: the monitor behind it can only be fed
    through the unpatterned TFLN slab.
  * `run_task` re-runs one task on the schedule's own simulation and adds flux monitors on the
    same output plane (x = 4.0 um) and on a plane just outside the design edge (x = 3.02 um),
    split across y and across z: the stub footprint (+-0.4 um) against the rest of the 2.0 um
    window, and the SiN layer (z 0..0.3) against the TFLN layer (z 0.35..0.65). Unlike the mode
    amplitude, flux is additive over disjoint regions, so these splits need no mode bookkeeping
    and are directly comparable between bands.

The reported shares per lane are: `cov` = |a|^2 / flux(window), the solid-slab coverage ratio
`solid_probe.py` calibrates (0.91 / 0.38 at 2.0 um), which is 1 for a pure mode; `in` = the fraction
of the window's power inside the 0.8 um stub footprint; `tfln` = the fraction of the window's power
carried in the TFLN layer, which no SiN mode can account for. At the design edge the band's flux is
reported beside the flux of the 1.2 um of slab on either side, so the port footprint can be compared
with the slab it sits in.

    micromamba run -n meep python meep/slab_path_probe.py \\
        --from-map meep/epoch_schedule_continuation_10px_step26.npz --beta 5.0 \\
        --json meep/slab_path_step26.json

Measured on `epoch_schedule_continuation_10px_step26.npz` projected at beta 5.0, four tasks over two
processes (the continuation was running on the same box, hence ~1080 s per task -- twice the
unshared time). The overlaps reproduce the record's own_beta row to 0.001 (0.6597 / 0.8310 / 0.6372
/ 0.8785 against 0.6589 / 0.8301 / 0.6363 / 0.8779). The |a| here are on
`get_eigenmode_coefficients`' scale and read 4.8% below the record's, which is the
`EigenmodeCoefficient` normalisation constant `to_core.py` documents; the overlap is invariant to it.

Landing, by the build's own rule (0.1 um^2 shared): IN_0 none (0.032 um^2 at the 0.6 um limit), IN_1
0.30 um, OUT_0 0.20 um, OUT_1 none (0.000). So the two `in0` tasks are excited through a stub that
dead-ends at the design edge and released into the slab, and every task's lane 1 output is collected
by a stub with no material behind it -- which is exactly the pair `freeform_core` rejects.

At the 2.0 um monitor plane (x = 4.0 um), per task and lane:

    task       lane  |a|    cov   in-band  SiN layer  TFLN layer   window flux
    line0_in0   0    4.97   0.78    0.35      0.29       0.45          31.6
    line0_in0   1    3.97   0.50    0.38      0.36       0.43          31.8
    line0_in1   0    3.82   0.29    0.49      0.34       0.44          50.4
    line0_in1   1    5.00   0.82    0.42      0.39       0.38          30.4
    line1_in0   0    4.99   0.78    0.36      0.29       0.44          31.8
    line1_in0   1    3.99   0.50    0.38      0.36       0.43          32.0
    line1_in1   0    3.84   0.29    0.49      0.34       0.44          50.7
    line1_in1   1    5.00   0.82    0.42      0.39       0.38          30.5

42% of the power crossing an output window, on average, is carried in the TFLN layer, where a SiN
mode has no power; on average only 41% of it is inside the stub's own 0.8 um footprint, so most of
what the window sees never enters the stub at all. The coverage ratio sits between 0.29 and 0.82,
against 1.0 for a clean mode and 0.91 / 0.38 for `solid_probe.py`'s filled slab: these windows are
reading a slab-and-stub mixture, which is what a floating stub fed from below produces.

At the design edge (x = 3.02 um) the 0.8 um port footprint carries 9.8-10.0 on the two `in0` tasks
(12 per um) and 15.9-18.0 on the two `in1` tasks (20-22 per um), while the 1.2 um of slab beside it
carries 21.5-28.4 (18-24 per um). The footprint never carries more per um than the slab it sits in,
so nothing is concentrated into the output stub at the boundary, on either lane: on the `in0` tasks
the footprint is a hole in the slab flux, and on the `in1` tasks it is level with it.

Share of each task's overlap numerator |sum conj(t) a| that the floating lane alone carries: 0.700
(line0_in0), 0.496 (line0_in1), 0.726 (line1_in0), 0.552 (line1_in1); weighted by each task's
objective that is 0.376 of the summed 3.0064. The two tasks whose input is unconnected are 0.431 of
the total, and for them the whole excitation is slab-delivered, however their outputs score.

The connected lane is decomposed by amputating its landing, which the build's own rule makes well
defined: clearing the pattern under OUT_0's 0.8 um stub out to the 0.6 um limit makes the port
floating (`--amputate out0`, and the probe refuses to run if the port still lands).
`--amputate-reach` sets how deep that clearing goes. The 0.2 um the build calls OUT_0's landing is
the depth at which its 0.1 um^2 test first passes, not where the pattern ends: `join_um2_at_reach`
is 0.4800 um^2, the full 0.8 x 0.6 um footprint, so the 0.4 um beyond the landing is patterned
SiN, and a cut at 0.2 um leaves the port landing again at 0.40 um. The two cuts therefore bracket
the landing from both sides: 0.6 um floats the port and bounds the landing from above, 0.2 um
removes only the strip the rule calls the landing and leaves the material behind it conducting,
which bounds it from below. The hole is cleared after the conic filter (and after
`e1.project`), not before it: the conic filter has a finite footprint, so filtering a cleared
hole would smear slab material back into it, and clearing a filtered map is not the filter of
a hole. The amputated map is the build's filtered, projected map with a hole cut in it.
The TFLN slab spans the whole cell and the access stubs are separate SiN blocks, so an
amputated port keeps its stub on the slab, and its monitor then measures slab-delivered
power only.

    micromamba run -n meep python meep/slab_path_probe.py --from-map meep/epoch_schedule_continuation_10px_step26.npz --beta 5.0 --amputate out0 --compare meep/slab_path_step26.json --json meep/slab_path_step26_amputated.json

Four tasks, four workers, 1831-1847 s per task. With no SiN within 0.6 um of any output port,
|N| = |sum_i conj(t_i) a_i| and the objectives are:

    task        |N| before  |N| after   overlap before -> after    change
    line0_in0      1.5643     1.4860     0.659745 -> 0.640728      -2.9%
    line0_in1      2.7708     2.7333     0.830982 -> 0.790596      -4.9%
    line1_in0      2.7204     2.5957     0.637159 -> 0.623648      -2.1%
    line1_in1      2.9131     2.8652     0.878523 -> 0.830746      -5.4%
    summed         9.9685     9.6801     3.006409 -> 2.885718      -4.0%

So with every port floating by the build's own rule the four tasks still score 0.6407 / 0.7906 /
0.6236 / 0.8307, 96.0% of the original summed objective: the 2.0 um monitors are collecting
slab-delivered power. 97.1% of the summed numerator magnitude survives without the landing. The
0.376 above is the floating lane's share of the numerator, not a slab fraction of the connected
lane.

The other side of the bracket cuts only the 0.2 um the build reports as the landing:

    micromamba run -n meep python meep/slab_path_probe.py --from-map meep/epoch_schedule_continuation_10px_step26.npz --beta 5.0 --amputate out0 --amputate-reach 0.2 --compare meep/slab_path_step26.json --json meep/slab_path_step26_landing02.json

Four tasks, four workers, 1742-1786 s per task. OUT_0's edge fill falls to 0.000 and its stub lands
again at 0.40 um on the pattern behind the strip (join@0.6 0.4800 -> 0.3200), so this port is not
floating and what survives it still carries guided power:

    task        |N| before  |N| after   overlap before -> after    change
    line0_in0      1.5643     1.5288     0.659745 -> 0.650749      -1.4%
    line0_in1      2.7708     2.7595     0.830982 -> 0.813582      -2.1%
    line1_in0      2.7204     2.6629     0.637159 -> 0.630391      -1.1%
    line1_in1      2.9131     2.8972     0.878523 -> 0.857716      -2.4%
    summed         9.9685     9.8484     3.006409 -> 2.952438      -1.8%

So the one landing the chip has is worth 1.1-2.4% of each task's objective from below and 2.1-5.4%
from above; summed, 1.8% to 4.0%, and the objective surviving is 98.2% for the strip cut against
96.0% with the port floating. The 2.2 points between them are the patterned SiN from 0.2 to 0.6 um
inside the stub footprint, which the build's 0.1 um^2 test never asks for: deleting it as well
takes the summed numerator from 9.8484 to 9.6801, a further 1.7%. The slab's share of the
objectives is bracketed too, between the 96.0% measured with nothing in reach and the 98.2%
measured with only the landing strip cut, so 96.0% remains its lower bound rather than its value.

The bracket is also measured between its ends, at 0.3, 0.4 and 0.5 um (the same run with
`--amputate-reach 0.3`, `0.4` and `0.5` into `meep/slab_path_step26_landing03.json`,
`...landing04.json` and `...landing05.json`; four tasks, four workers, 1743-1754 s per task):

    reach um  summed |N|  surviving  change    per task (in0/in1 on lane 0, in0/in1 on lane 1)
    0.2       2.9524      98.20%     -1.80%     -1.4 -2.1 -1.1 -2.4
    0.3       2.9261      97.33%     -2.67%     -1.9 -3.2 -1.5 -3.6
    0.4       2.9165      97.01%     -2.99%     -2.1 -3.6 -1.6 -4.0
    0.5       2.9005      96.48%     -3.52%     -2.5 -4.3 -1.9 -4.8
    0.6       2.8857      95.99%     -4.01%     -2.9 -4.9 -2.1 -5.4

The 2.2-point gap is close to linear in the SiN depth: against the chord from 98.20% at 0.2 um
to 95.99% at 0.6 um (97.65 / 97.10 / 96.54% at 0.3 / 0.4 / 0.5) each point sits below the
chord and at most 0.32 points (15% of the gap) away, at the shallowest step. It is not monotone
in the slot, though: the 0.2-0.3 slot costs 8.8 points per um, the 0.3-0.4 slot 3.2, then 5.3
and 4.9, so the loss is front-loaded into the first 0.1 um past the strip, flattens at 0.3-0.4
and picks up again in the last 0.2 um. It is not sitting at the landing either: at 0.5 um the
port stops landing (`join@0.6` 0.0960, `still_lands_um` empty) and the objectives still keep
96.5%, so the loss keeps growing over the stub's depth rather than sitting in the 0.1 um^2 the
build's landing test asks for. It is not spread across the lanes, though: lane 1's numerator
moves by -0.5% to +0.75% per task (99.5-100.75% kept) and 95.6-98.3% of what the cut takes
from a lane is lane 0's, while each lane's summed |n| rises (lane 0 +0.13-0.28%, lane 1
+0.01-0.13%), so even lane 0's numerator is turned by phase (-6.5% to +3.9% per task) rather
than lost in the footprint.

How local the experiment is: the untouched lane's numerator moves by at most 0.8% (1.0952 ->
1.1034 on line0_in0, 1.9756 -> 1.9901 on line1_in0), so the difference is the landing's and not a
global field change. Lane 0's own numerator falls 6.5% on the two `in0` tasks but rises 3.9% on
the two `in1` tasks: there the landing was subtracting from that lane, and the objective falls
through the relative phase of the two lanes instead. It is a difference, not an additive budget:
|N| is complex, so the removed part does not sum with what survives, and the overlap also
divides by |a| (lane 1 moves +0.7% to -0.5%, lane 0 -6.5% to +3.9%). The strip cut is more local
still: the untouched lane's numerator moves by at most 0.2% there (1.0952 -> 1.0965 on line0_in0,
1.9756 -> 1.9775 on line1_in0), and lane 0 falls 2.7% on the two `in0` tasks while rising 1.9% on
the two `in1` tasks, the same pattern at about two fifths of the size.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import epoch1 as e1  # noqa: E402

import meep as mp  # noqa: E402

X_MON = e1.DESIGN_LX / 2 + 1.0           # 4.0 um: the epoch's port monitors sit here
X_EDGE = e1.DESIGN_LX / 2 + 0.02         # 3.02 um: just outside the design edge
BAND = 0.5 * e1.WG_WIDTH                 # 0.4 um: half the stub's 0.8 um footprint
MIN_STUB_JOIN_UM2 = 0.1                  # blocks.MIN_STUB_JOIN_UM2, which the build requires
LANDING_STEP_UM = 0.1                    # blocks.STUB_LANDING_STEP_UM
Z_SIN = (0.5 * e1.T_SIN, e1.T_SIN)                                                # 0 .. 0.3
Z_TFLN = (e1.T_SIN + e1.T_GAP + 0.5 * e1.T_TFLN, e1.T_TFLN)                       # 0.35 .. 0.65
Z_ALL = (0.0, e1.T_SIN + 1.5)            # the port monitor's own cross-section
STUB_REACH_UM = 0.6                      # cfg.stub_landing_em_max_um, the build's landing limit


def band_rows(y0: float, y1: float, n_y: int) -> np.ndarray:
    """Rows of the design grid whose pixel centres fall inside [y0, y1] um."""
    j0 = int(np.ceil((y0 + e1.DESIGN_LY / 2) / e1.PIXEL - 0.5))
    j1 = int(np.floor((y1 + e1.DESIGN_LY / 2) / e1.PIXEL - 0.5))
    return np.arange(max(j0, 0), min(j1 + 1, n_y))


def port_connection(projected: np.ndarray, reach: float = STUB_REACH_UM) -> dict:
    """For each port, whether the map puts material under its stub, the way the build asks.

    `blocks._stub_landing` walks the access stub inward in 0.1 um steps until it shares at least
    ``MIN_STUB_JOIN_UM2`` (0.1 um^2) with the pattern, and fails the port if 0.6 um is not enough
    (`cfg.stub_landing_em_max_um`). This repeats that test on the projected map: `join_um2` is the
    material area the band would share at that depth, so `landing_um` is directly comparable with
    the depth the build reports.     The pipeline smooths and morphologically cleans the map before
    thresholding (`polygons.clean_density`), and its three steps move material differently: the
    Gaussian smoothing blurs values across the 0.5 level in both directions, the opening removes
    islands below the 0.14 um feature rule, and the closing fills the pinholes the opening leaves,
    which adds material back. So neither verdict implies the other and this probe is an approximation: at step
    40 IN_0 reads 0.0080 um^2 here against 0.0194 um^2 on the cleaned map, and
    `blocks._stub_landing` on the cleaned polygons is the build's own test.

    """
    mat = projected > 0.5
    nx, ny = mat.shape
    out = {}
    for side, col, step in (("in", 0, +1), ("out", nx - 1, -1)):
        for index in range(e1.N):
            y = e1.port_y(index)
            rows = band_rows(y - BAND, y + BAND, ny)
            join, landing = {}, None
            for k in range(1, int(round(reach / LANDING_STEP_UM)) + 1):
                depth = k * LANDING_STEP_UM
                n_cols = max(1, int(round(depth / e1.PIXEL)))
                cols = np.arange(col, col + step * n_cols, step)
                cols = cols[(cols >= 0) & (cols < nx)]
                area = float(mat[np.ix_(cols, rows)].sum()) * e1.PIXEL ** 2
                join[round(depth, 3)] = area
                if landing is None and area >= MIN_STUB_JOIN_UM2:
                    landing = depth
            out[f"{side}{index}"] = {
                "edge_fill": float(projected[col, rows].mean()),
                "edge_material_fraction": float(mat[col, rows].mean()),
                "join_um2_at_0.1": _num(join.get(round(0.1, 6), 0.0)),
                "join_um2_at_reach": _num(join[max(join)]),
                "landing_um": _num(landing),
                "reach_um": reach,
                "connected": landing is not None,
            }
    return out


def amputate(projected: np.ndarray, ports, reach: float = STUB_REACH_UM) -> np.ndarray:
    """Remove the SiN under a port's access stub, leaving only the TFLN slab to feed it.

    `port_connection` calls a port floating when its 0.8 um stub reaches `reach` without
    sharing ``MIN_STUB_JOIN_UM2`` with the pattern, so clearing the pattern under the whole
    reach makes the port floating by the build's own rule and leaves the rest of the map
    untouched. A `reach` shallower than the build's 0.6 um limit clears only the depth the
    build reports as the landing and leaves the pattern behind it, so the port can land again
    on material deeper than `reach`: that is a deliberate sub-landing cut, and `main` reports
    where the port then lands instead of refusing the run. In `epoch1.build_simulation` the
    access stub is a separate SiN block that is always present and the TFLN slab spans the
    whole cell, so an amputated port still has its stub and still sits on the slab: what its
    monitor then measures is delivered through the slab alone, because there is no SiN left
    for the guided path to land on.
    """
    out = np.array(projected, dtype=float, copy=True)
    nx, ny = out.shape
    n_cols = max(1, int(round(reach / e1.PIXEL)))
    for name in ports:
        name = name.strip()
        if name.startswith("in"):
            edge, step, index = 0, +1, int(name[2:])
        elif name.startswith("out"):
            edge, step, index = nx - 1, -1, int(name[3:])
        else:
            raise ValueError(f"unknown port {name!r}; expected in<i> or out<i>")
        y = e1.port_y(index)
        rows = band_rows(y - BAND, y + BAND, ny)
        cols = np.arange(edge, edge + step * n_cols, step)
        cols = cols[(cols >= 0) & (cols < nx)]
        out[np.ix_(cols, rows)] = 0.0
    return out


def run_task(payload) -> dict:
    """One task with the epoch's monitors plus the band/layer flux split."""
    line, index, weights, resolution, periods, monitor_width = payload
    name = f"line{line}_in{index}"
    started = time.perf_counter()
    sim, monitors = e1.build_simulation(line, index, weights, resolution, True, monitor_width)
    freq = float(e1.FREQS_MEEP[line])

    handles = {}

    def add(key, x, y0, y1, z):
        handles[key] = sim.add_flux(
            freq, 0, 1,
            mp.FluxRegion(
                center=mp.Vector3(x, 0.5 * (y0 + y1), z[0]),
                size=mp.Vector3(0.0, y1 - y0, z[1]),
            ),
        )

    for i in range(e1.N):
        y = e1.port_y(i)
        add(f"out{i}_win", X_MON, y - 1.0, y + 1.0, Z_ALL)
        add(f"out{i}_in", X_MON, y - BAND, y + BAND, Z_ALL)
        add(f"out{i}_lo", X_MON, y - 1.0, y - BAND, Z_ALL)
        add(f"out{i}_hi", X_MON, y + BAND, y + 1.0, Z_ALL)
        add(f"out{i}_win_sin", X_MON, y - 1.0, y + 1.0, Z_SIN)
        add(f"out{i}_win_tfln", X_MON, y - 1.0, y + 1.0, Z_TFLN)
        add(f"edge_out{i}_win", X_EDGE, y - 1.0, y + 1.0, Z_ALL)
        add(f"edge_out{i}_in", X_EDGE, y - BAND, y + BAND, Z_ALL)
        add(f"edge_out{i}_lo", X_EDGE, y - 1.0, y - BAND, Z_ALL)
        add(f"edge_out{i}_hi", X_EDGE, y + BAND, y + 1.0, Z_ALL)
        add(f"edge_out{i}_in_sin", X_EDGE, y - BAND, y + BAND, Z_SIN)
        add(f"edge_out{i}_in_tfln", X_EDGE, y - BAND, y + BAND, Z_TFLN)
    yi = e1.port_y(index)
    add("edge_in_win", -X_EDGE, yi - 1.0, yi + 1.0, Z_ALL)
    add("edge_in_in", -X_EDGE, yi - BAND, yi + BAND, Z_ALL)
    add("edge_in_in_sin", -X_EDGE, yi - BAND, yi + BAND, Z_SIN)
    add("plane", X_MON, -6.2, 6.2, Z_ALL)

    sim.init_sim()
    sim.run(until=periods / freq)

    amplitudes = []
    for mon in monitors:
        alpha = np.asarray(sim.get_eigenmode_coefficients(mon, [1]).alpha)
        amplitudes.append(complex(alpha[0, 0, 0]))
    fluxes = {key: float(mp.get_fluxes(handle)[0]) for key, handle in handles.items()}
    return {
        "task": name,
        "line": line,
        "input": index,
        "seconds": time.perf_counter() - started,
        "amplitudes": [[c.real, c.imag] for c in amplitudes],
        "fluxes": fluxes,
    }


def _num(value):
    """numpy scalar -> Python float, so a record can be written out as JSON."""
    return None if value is None else float(value)


def lane_report(record: dict) -> dict:
    """Derived per-lane shares from one task's raw record."""
    f = record["fluxes"]
    a = [complex(*c) for c in record["amplitudes"]][1:]
    lanes = {}
    for i in range(e1.N):
        window = f[f"out{i}_win"]
        edge_band = f[f"edge_out{i}_in"]
        edge_slab = 0.5 * (f[f"edge_out{i}_lo"] + f[f"edge_out{i}_hi"]) / (1.0 - BAND)
        lanes[str(i)] = {
            "abs_a": float(abs(a[i])),
            "window_flux": _num(window),
            "coverage": _num(abs(a[i]) ** 2 / window if window else None),
            "in_share": _num(f[f"out{i}_in"] / window if window else None),
            "sin_share": _num(f[f"out{i}_win_sin"] / window if window else None),
            "tfln_share": _num(f[f"out{i}_win_tfln"] / window if window else None),
            "edge_band_flux": _num(edge_band),
            "edge_band_sin": _num(f[f"edge_out{i}_in_sin"]),
            "edge_band_tfln": _num(f[f"edge_out{i}_in_tfln"]),
            "edge_uniform_density": _num(edge_slab),
            "edge_guided_flux": _num(edge_band - 2 * BAND * edge_slab),
        }
    return lanes


def amputated_split(before: list[dict], after: list[dict]) -> dict:
    """Split each task's overlap numerator by what amputating the landing removed.

    The overlap numerator is linear in the measured amplitudes, `N = sum_i conj(t_i) a_i`, so
    the same targets on the amputated map separate it exactly: `N_before - N_after` is what the
    removed SiN landing carried into that lane, and `N_after` is what the port still collects
    with no SiN inside the build's 0.6 um reach, i.e. through the TFLN slab. The split is exact
    only if the amputation leaves every other lane unchanged, so each lane's own before/after
    change is reported beside it; the non-amputated lane's row is that perturbation, not a slab
    share. `slab_fraction` is the fraction of the numerator magnitude that survives, so it is
    additive in magnitude but not in phase: the overlap difference is reported as well.
    """
    targets = e1.targets()
    old = {record["task"]: record for record in before}
    split = {}
    for record in after:
        reference = old.get(record["task"])
        if reference is None:
            continue
        t = targets[record["line"]][:, record["input"]]
        a_before = np.array([complex(*c) for c in reference["amplitudes"]])[1:]
        a_after = np.array([complex(*c) for c in record["amplitudes"]])[1:]
        lanes = []
        for i in range(e1.N):
            n_before = complex(np.conj(t[i]) * a_before[i])
            n_after = complex(np.conj(t[i]) * a_after[i])
            lanes.append({
                "lane": i,
                "abs_before": float(abs(n_before)),
                "abs_after": float(abs(n_after)),
                "abs_guided": float(abs(n_before - n_after)),
            })
        n_before = complex(sum(np.conj(t) * a_before))
        n_after = complex(sum(np.conj(t) * a_after))
        split[record["task"]] = {
            "abs_n_before": float(abs(n_before)),
            "abs_n_after": float(abs(n_after)),
            "abs_n_guided": float(abs(n_before - n_after)),
            "slab_fraction": float(abs(n_after) / abs(n_before)) if n_before else None,
            "overlap_before": e1.overlap(t, a_before),
            "overlap_after": e1.overlap(t, a_after),
            "lanes": lanes,
            "abs_a_before": [float(abs(a)) for a in a_before],
            "abs_a_after": [float(abs(a)) for a in a_after],
        }
    return split


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-map", type=Path, required=True)
    parser.add_argument("--beta", type=float, default=5.0)
    parser.add_argument("--resolution", type=float, default=10.0)
    parser.add_argument("--monitor-width", type=float, default=2.0)
    parser.add_argument("--periods", type=float, default=e1.PERIODS,
                        help="optical periods to run (default 500, the schedule's own run)")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--only", default=None, help="run a single task, e.g. line0_in0")
    parser.add_argument("--connectivity-only", action="store_true",
                        help="print the port-connection table and exit without running Meep")
    parser.add_argument("--reanalyse", type=Path, default=None,
                        help="re-derive the summary from a previous --json record's raw solves "
                             "instead of running Meep again; use with --from-map so the landing "
                             "test is rebuilt by the current code")
    parser.add_argument("--amputate", default=None,
                        help="ports whose SiN landing to remove before the run, e.g. out0 or out0,in1")
    parser.add_argument("--amputate-reach", type=float, default=STUB_REACH_UM,
                        help="depth in um the amputation clears (default 0.6, the build's own "
                             "limit); a shallower reach cuts only the landing the build reports "
                             "and reports where the port lands behind it")
    parser.add_argument("--compare", type=Path, default=None,
                        help="a previous record on the same map and beta (un-amputated) whose raw "
                             "amplitudes are split against this amputated run")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    density = np.load(args.from_map)["density"].astype(float)
    step = int(np.load(args.from_map)["step"]) if "step" in np.load(args.from_map).files else None
    projected = e1.project(e1.conic_filter(density, e1.FILTER_RADIUS / e1.PIXEL), beta=args.beta)
    amputated = [] if args.amputate is None else [p.strip() for p in args.amputate.split(",") if p.strip()]
    if amputated:
        projected = amputate(projected, amputated, reach=args.amputate_reach)
    connection = port_connection(projected)
    still_lands = {}
    for name in amputated:
        if not connection[name]["connected"]:
            continue
        still_lands[name] = connection[name]["landing_um"]
        if args.amputate_reach >= STUB_REACH_UM:
            raise SystemExit(
                f"amputating {name} left the port connected at "
                f"{connection[name]['landing_um']} um: the cleared reach does not cover the "
                f"build's {STUB_REACH_UM} um limit"
            )
    if still_lands:
        print(f"  clearing {args.amputate_reach:.2f} um leaves "
              + ", ".join(f"{k} landing at {v:.2f} um" for k, v in still_lands.items())
              + ": the pattern behind the landing still feeds the stub")

    print(f"map {args.from_map.name} (after step {step}) projected at beta {args.beta:.2f} | "
          f"resolution {args.resolution:.0f} px/um | monitors {args.monitor_width:.1f} um "
          f"| {args.periods:.0f} periods")
    print("  port | edge fill | join@0.1 | join@0.6 | landing um | connected")
    for key, entry in connection.items():
        landing = "none" if entry["landing_um"] is None else f"{entry['landing_um']:.2f}"
        print(f"  {key:5s} | {entry['edge_fill']:9.3f} | {entry['join_um2_at_0.1']:8.4f} "
              f"| {entry['join_um2_at_reach']:8.4f} | {landing:>10s} | {entry['connected']}")

    if args.connectivity_only:
        if args.json is not None:
            args.json.write_text(json.dumps({"from_map": str(args.from_map), "step": step,
                                             "beta": args.beta, "connection": connection}, indent=1))
        return 0

    weights = e1.resample(projected, args.resolution)
    tasks = [(line, index, weights, args.resolution, args.periods, args.monitor_width)
             for line, index in e1.TASKS
             if args.only is None or f"line{line}_in{index}" == args.only]
    if args.reanalyse is not None:
        # the solves are the expensive part and the derived shares are a function of them, so a
        # change to `port_connection` (or to the target) can be applied without re-running Meep
        records = json.loads(args.reanalyse.read_text())["raw"]
        print(f"  re-deriving {len(records)} task(s) from {args.reanalyse.name}, no solves run")
    else:
        workers = min(args.jobs, len(tasks))
        if workers > 1:
            for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                        "NUMEXPR_NUM_THREADS"):
                os.environ.setdefault(var, "1")
            context = multiprocessing.get_context("spawn")
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=workers, mp_context=context
            ) as pool:
                records = list(pool.map(run_task, tasks))
        else:
            records = [run_task(task) for task in tasks]

    target_matrix = e1.targets()
    summary = {}
    for record in records:
        line, index = record["line"], record["input"]
        target = target_matrix[line][:, index]
        amplitudes = [complex(*c) for c in record["amplitudes"]]
        incident, measured = amplitudes[0], np.array(amplitudes[1:])
        inner = complex(np.sum(np.conj(target) * measured))
        norm2 = float(np.sum(np.abs(measured) ** 2))
        target_norm2 = float(np.sum(np.abs(target) ** 2))
        overlap = abs(inner) ** 2 / (target_norm2 * norm2)
        unit = np.sqrt(norm2) / 10.1685            # adjoint_probe.INCIDENT
        shortfall = max(0.0, 0.5 * 0.45 * np.sqrt(target_norm2) - unit)
        objective = overlap - 10.0 * shortfall ** 2 / (0.45 ** 2 * target_norm2)
        lanes = lane_report(record)
        # every lane whose output stub is not attached to the map was fed through the slab
        floating = [i for i in range(e1.N) if not connection[f"out{i}"]["connected"]]
        slab_inner = complex(sum(np.conj(target[i]) * measured[i] for i in floating))
        input_connected = connection[f"in{index}"]["connected"]
        summary[record["task"]] = {
            "incident": float(abs(incident)),
            "amplitudes": [float(abs(c)) for c in measured],
            "overlap": _num(overlap),
            "objective": _num(objective),
            "shortfall_active": bool(shortfall > 0.0),
            "lanes": lanes,
            "floating_outputs": [int(i) for i in floating],
            "input_connected": bool(input_connected),
            "slab_inner_fraction": _num(abs(slab_inner) / abs(inner) if inner else None),
            "seconds": float(record["seconds"]),
        }
        print(f"  {record['task']}: |a_in| {abs(incident):.4f} |a| "
              f"{np.round(np.abs(measured), 4).tolist()} overlap {overlap:.6f} "
              f"obj {objective:.6f} ({record['seconds']:.0f} s)")
        for i in range(e1.N):
            lan = lanes[str(i)]
            print(f"    lane {i}: cov {lan['coverage']:.4f} | in-band {lan['in_share']:.4f} | "
                  f"SiN layer {lan['sin_share']:.4f} | TFLN layer {lan['tfln_share']:.4f} | "
                  f"edge band {lan['edge_band_flux']:.3f}, guided est {lan['edge_guided_flux']:.3f}")
        print(f"    floating outputs {floating} | input connected {input_connected} | "
              f"slab share of the overlap numerator "
              f"{summary[record['task']]['slab_inner_fraction']}")

    split = None
    if args.compare is not None and amputated:
        previous = json.loads(args.compare.read_text())["raw"]
        split = amputated_split(previous, records)
        print("  amputation split, |N| of the overlap numerator "
              f"({args.compare.name} -> this run):")
        print("    task      |N| before |N| slab-fed |N| guided | overlap before -> after | slab fraction")
        for name, entry in split.items():
            print(f"    {name:9s} | {entry['abs_n_before']:10.4f} | {entry['abs_n_after']:10.4f} | "
                  f"{entry['abs_n_guided']:10.4f} | {entry['overlap_before']:.6f} -> "
                  f"{entry['overlap_after']:.6f} | {entry['slab_fraction']:.4f}")
            for lane in entry["lanes"]:
                print(f"      lane {lane['lane']}: |N| {lane['abs_before']:.4f} -> "
                      f"{lane['abs_after']:.4f}, guided part {lane['abs_guided']:.4f}")
        total_before = sum(e["abs_n_before"] for e in split.values())
        total_after = sum(e["abs_n_after"] for e in split.values())
        print(f"    summed |N| {total_before:.4f} -> {total_after:.4f} "
              f"({total_after / total_before:.4f} slab-fed)")

    if args.json is not None:
        args.json.write_text(json.dumps({
            "from_map": str(args.from_map), "step": step, "beta": args.beta,
            "resolution": args.resolution, "periods": args.periods,
            "monitor_width": args.monitor_width, "connection": connection,
            "amputation": {"ports": amputated, "reach_um": args.amputate_reach,
                           "still_lands_um": still_lands, "split": split}
                          if amputated else None,
            "tasks": summary, "raw": records,
        }, indent=1))
        print(f"  -> wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
