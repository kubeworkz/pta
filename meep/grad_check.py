"""Check that the adjoint gradient is *right*, not merely finite.

`meep/adjoint_probe.py` reports a gradient norm. A norm cannot tell a correct gradient from a
transposed or mis-scaled one, and an epoch schedule that steps along a wrong gradient would just
produce a trajectory nobody can interpret. This script grades the gradient that the probe (and any
epoch driver built on it) would use, at one task and a low resolution where the solves are cheap:

1. **Per-parameter central differences, from Meep itself.** `OptimizationProblem.calculate_fd_gradient`
   perturbs one MaterialGrid weight at a time and reruns the forward solve, so it checks the
   adjoint solve plus the `MaterialGrid` -> objective chain with no code of ours in the loop. Each
   sampled weight is compared with the same entry of `calculate_gradient()`.
2. **Operator adjoints, exactly.** `epoch1.conic_filter` and `epoch1.resample` are the map from the
   150 x 150 density to the simulation weights. Their transposes here are checked against the
   inner-product identity `<A a, b> = <a, A^T b>` with random `a`, `b`, which is a property of the
   code rather than of a tolerance on a finite difference.
Every solve stops at the same simulated time (`--fixed-periods`), because the stopping rule is not
neutral between geometries: a 1e-3 change in one weight moved the decay-stopped run time enough to
shift the objective by 5e-3, twenty times the 2e-4 gradient signal, and read as a sign error before
this was pinned down. A control evaluation at the unperturbed weights through the perturbed-weights
code path is printed with the direction results, so path error cannot be mistaken for a derivative.

3. **End to end along density directions.** The objective is evaluated at `rho + eps v` and
   `rho - eps v` (two forward solves each) and compared with the chain-rule prediction
   `<g_rho, v>`, where `g_rho = filter^T(proj'(u) * resample^T(g_w))`. This is the only check that
   exercises the filter and resample transposes against the solver, and it is what the epoch
   schedule actually steps along. `v` is either random over the whole density (`--directions`) or a
   block of a few pixels (`--local-pixels`), which decides whether the disagreement can be blamed
   on particular weights or only on the collective direction.

The analytic gradient is `d(objective)/d(weights)`, so check 1 grades the solver and check 3 grades
the pre-processing on top of it.

Measured at `line0_in0`, 6 px/um, 500 fixed periods -- `grad_check_line0_in0_6px_avg.{log,json}`
with the `MaterialGrid`'s subpixel averaging on (what `build_simulation` did before this check) and
`grad_check_line0_in0_6px.{log,json}` with it off (what `build_simulation` does now):

* The transposes are exact: filter 3.7e-16, resample 1.3e-15, proj' vs FD 6.7e-12 (relative), and a
  control evaluation at the unperturbed weights reproduces the forward run exactly (delta 0).
* The solver gradient is right. Meep's own per-weight central differences on 6 weights (db 1e-3,
  none of them on the 0/1 boundary) give slope 0.9305, cosine 0.999997, median |rel| 7.8%, max 20%
  against `calculate_gradient()`.
* The density direction does **not** converge with subpixel averaging on: FD -2.14e-1 and -1.77
  against chain rule -1.31e-1 at eps 3e-3 and 3e-4, and the objective is 3-7e-3 *above* the base
  point on both sides of the step, so it is not a derivative at all. Cause: `do_averaging=True`
  makes eps a discontinuous function of the weights where the projected density is flat -- a 1e-9
  weight change (max |dw| 3.4e-9) moves eps by 2.3e-2 across 2775 cells -- so the design point sits
  on a staircase, and the gradient it induces is also inflated (norm 0.6365 vs 0.0440 with
  averaging off).
* With averaging off the same direction gives FD 1.15649e-3 against chain rule 1.20348e-3: 4.1%
  error, and step independent (eps 3e-3 -> 1.156488e-3, eps 3e-4 -> 1.156476e-3). The eps map is
  then linear in the weights (2.9e-9 for a 3.4e-9 step, 0 cells above 1e-6). So the chain including
  both transposes is correct; what fails with averaging on is the material map, not the algebra.
* At 10 px/um with averaging off -- the resolution and map the schedule now uses, 7 solves in ~53
  minutes, `grad_check_line0_in0_10px.{log,json}` -- the same direction gives FD -5.88984e-4 against
  chain rule -5.30298e-4 at eps 3e-3 and -5.87487e-4 at 3e-4: right sign and scale, step
  independent to 0.3%, 10% short in magnitude. Base objective 0.337549 (0.3288 with averaging on,
  the committed 10 px/um record), gradient norm 0.008907, eps linear again (2.8e-9 for a 3.7e-9
  step, 0 cells).
* The per-weight stage at that same resolution does not share the 10%: on 4 weights (db 1e-3, 2915
  s, `grad_check_line0_in0_10px_fd.{log,json}`) Meep's own central differences against
  `calculate_gradient()` give slope 0.9998, cosine 1.000000, max |rel| 2.1e-4, median 1.8e-4 -- 400x
  tighter than the same test at 6 px/um. So the gradient the schedule steps along is right, and the
  10% sits in the directional finite difference that grades it. `MaterialGrid`'s clipping is not the
  cause: 66 of 10800 weights sit on a bound and carry 0.06% of the step's squared mass (clipped vs
  raw step cosine 0.99993, norm ratio 0.9998).
* That 10% belongs to full-field directions, not to the gradient or to the step size. At the same
  resolution and the same eps 3e-4 (`grad_check_line0_in0_10px_local.{log,json}`, 3 directions), a
  random full-field direction reproduces it exactly -- FD -5.875127e-4 against chain rule
  -5.302983e-4, 9.74%, all 10800 weights moved -- while directions confined to a few density pixels
  agree with the chain rule to 1e-4: one pixel gives FD -1.618051e-4 against -1.618200e-4 (9.2e-5,
  27 weights moved, 11 effective) and a 5 x 5 block gives -3.435595e-3 against -3.435895e-3 (8.7e-5,
  63 weights moved, 22 effective). The block moves its largest single weight 3.2x further than the
  random direction does (max |dw| 3.4e-4 against 1.1e-4), so the gap is not a per-weight step size or
  a nonlinearity in one weight; it tracks how many weights move together, and disappears when that
  number is a handful. Per-weight FD (2e-4), the gradient applied to the weight step (exact to the
  printed digits) and the block directions (1e-4) all agree, so the map and gradient the schedule
  steps with are right to 1e-4 and the residual 10% is a full-field finite-difference artifact.

So the gradient is usable, and what a 40-epoch schedule needed was eps to be a function of the
weights: `epoch1.build_simulation` now sets `do_averaging=False`, which is why this script's default
is averaging off (`--averaging` reproduces the old one). Averaging off moves the base objective from
0.48395 to 0.49830 at 6 px/um and from 0.3288 to 0.33755 at 10 px/um, so records built on the old
map are not comparable with these.

    export MAMBA_ROOT_PREFIX=~/.mamba
    micromamba run -n meep python meep/grad_check.py --only line0_in0 --resolution 6

A block-direction run at the schedule's own resolution, one random direction kept as a control:

    LOCAL_PIXELS="0 2" NAME_SUFFIX=local EPS_LIST=0.0003 \
        bash meep/run_grad_check.sh line0_in0 10 0 1

The resolution defaults to 6 px/um on purpose: the check is about derivatives, and at 6 px/um one
forward solve is ~0.1 of the 100 nm one, so all the solves fit in a few minutes. Numbers from this
script are a gradient check, not a physics result, and must not be compared with the committed
overlaps at 10 or 14 px/um.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import adjoint_probe as ap  # noqa: E402
import epoch1 as e1  # noqa: E402

import meep as mp  # noqa: E402
import meep.adjoint as mpa  # noqa: E402

#: `epoch1.conic_filter`'s kernel radius, in density pixels (0.140 um at the 40 nm pixel).
RADIUS_PX = e1.FILTER_RADIUS / e1.PIXEL


# ---------------------------------------------------------------------------------------------
# transposes of the density -> weights map, written out rather than autodiffed
# ---------------------------------------------------------------------------------------------
def conic_kernel(radius_px: float = RADIUS_PX):
    """The same kernel `epoch1.conic_filter` builds, and its half-width."""
    n = int(np.ceil(radius_px))
    y, x = np.mgrid[-n : n + 1, -n : n + 1]
    kernel = np.clip(1.0 - np.hypot(x, y) / radius_px, 0.0, None)
    return kernel / kernel.sum(), n


def conic_filter_transpose(g: np.ndarray, radius_px: float = RADIUS_PX) -> np.ndarray:
    """Adjoint of `epoch1.conic_filter`.

    The forward filter is a correlation with `kernel` over an edge-replicated image, so the adjoint
    is the same sum with the output as input, and every contribution that landed on one of the `n`
    replicated border rows or columns is folded back onto the edge pixel it was copied from.
    """
    kernel, n = conic_kernel(radius_px)
    rows, cols = g.shape
    acc = np.zeros((rows + 2 * n, cols + 2 * n))
    for dy in range(-n, n + 1):
        for dx in range(-n, n + 1):
            weight = kernel[dy + n, dx + n]
            if weight:
                acc[n + dy : n + dy + rows, n + dx : n + dx + cols] += weight * g
    # fold the replicated top/bottom rows, then the left/right columns (corners included)
    interior = acc[n : n + rows].copy()
    interior[0] += acc[:n].sum(axis=0)
    interior[-1] += acc[n + rows :].sum(axis=0)
    out = interior[:, n : n + cols].copy()
    out[:, 0] += interior[:, :n].sum(axis=1)
    out[:, -1] += interior[:, n + cols :].sum(axis=1)
    return out


def project_derivative(u: np.ndarray, beta: float, eta: float = 0.5) -> np.ndarray:
    """d/dx of `epoch1.project`, elementwise."""
    den = np.tanh(beta * eta) + np.tanh(beta * (1.0 - eta))
    return beta * (1.0 - np.tanh(beta * (u - eta)) ** 2) / den


def interp_pairs(query: np.ndarray, grid: np.ndarray):
    """Indices and weights of linear interpolation: `interp(query, grid, y) = (1-t) y[i] + t y[i+1]`."""
    i = np.clip(np.searchsorted(grid, query) - 1, 0, grid.size - 2)
    t = np.clip((query - grid[i]) / (grid[i + 1] - grid[i]), 0.0, 1.0)
    return i, t


def resample_transpose(g: np.ndarray, projected_shape: tuple[int, int]) -> np.ndarray:
    """Adjoint of `epoch1.resample`: (nx, ny, nz) weights gradient -> 150 x 150 density gradient.

    `epoch1.resample` interpolates along x for every column, then along y for every row, then
    repeats the same 2D map through the slab; the adjoint sums over z and scatters each output
    entry back onto the two input pixels it was interpolated from, in the reverse order.
    """
    rows, cols = projected_shape
    nx, ny, nz = g.shape
    x = np.linspace(0.0, 1.0, rows)
    y = np.linspace(0.0, 1.0, cols)
    xi = np.linspace(0.0, 1.0, nx)
    yi = np.linspace(0.0, 1.0, ny)

    planar = g.sum(axis=2)                                    # undo the z repeat
    jy, ty = interp_pairs(yi, y)                              # undo the y interpolation
    mid = np.zeros((nx, cols))
    row_index = np.arange(nx)[:, None]
    mid[row_index, jy] += planar * (1.0 - ty)
    mid[row_index, jy + 1] += planar * ty

    jx, tx = interp_pairs(xi, x)                              # undo the x interpolation
    mid_t = mid.T                                            # (cols, nx), so columns are rows
    out_t = np.zeros((cols, rows))
    col_index = np.arange(cols)[:, None]
    out_t[col_index, jx] += mid_t * (1.0 - tx)
    out_t[col_index, jx + 1] += mid_t * tx
    return out_t.T


def resample_area_transpose(g: np.ndarray, projected_shape: tuple[int, int]) -> np.ndarray:
    """Adjoint of `epoch1.resample_area`: area-average weights gradient -> dense map."""
    rows, cols = projected_shape
    nx, ny, nz = g.shape
    planar = g.sum(axis=2)
    wx = e1._overlap_1d(rows, nx, e1.DESIGN_LX)
    wy = e1._overlap_1d(cols, ny, e1.DESIGN_LY)
    return wx.T @ planar @ wy


def chain_gradient(g_weights: np.ndarray, density: np.ndarray, beta: float) -> np.ndarray:
    """Pull a weights gradient back to the density through resample^T, proj' and filter^T."""
    u = e1.conic_filter(density, RADIUS_PX)
    if os.environ.get("PTA_AREA_RESAMPLE") == "1":
        g_projected = resample_area_transpose(g_weights, u.shape)
    else:
        g_projected = resample_transpose(g_weights, u.shape)
    if os.environ.get("PTA_NO_PROJ_WEIGHT") == "1":
        return conic_filter_transpose(g_projected)
    return conic_filter_transpose(project_derivative(u, beta) * g_projected)


def local_direction(g_rho: np.ndarray, half_width: int):
    """A density step confined to a (2*half_width+1)^2 block, centred on the largest gradient.

    The full-field random directions move all 10800 weights, so a disagreement between their
    finite difference and the chain rule cannot be attributed to any weight in particular. A block
    of a few density pixels moves only the weights under it (plus the filter's 3.5-pixel skirt), so
    the same comparison becomes weight-by-weight. The block is centred on the largest `|g_rho|`
    rather than on the steepest `proj'`: that is what makes the objective change large enough for a
    small, strictly linear step, and `g_rho` already carries `proj'` at whatever pixel it picks.

    The value inside the block is 1 rather than `g_rho` itself, so the direction is a plain
    rectangle and `eps` means the same thing it does for the random directions.
    """
    pad = half_width + 1
    interior = np.abs(g_rho)[pad:-pad, pad:-pad]
    ci, cj = np.unravel_index(int(np.argmax(interior)), interior.shape)
    ci += pad
    cj += pad
    v = np.zeros_like(g_rho)
    v[ci - half_width : ci + half_width + 1, cj - half_width : cj + half_width + 1] = 1.0
    return (int(ci), int(cj)), v


# ---------------------------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------------------------
def forward_value(opt, objective, weights: np.ndarray) -> tuple[float, float]:
    """Set the MaterialGrid weights, run one forward solve, return (objective, simulated time).

    The simulated time comes back with the value because the solve stops on `decay_by`: if two
    geometries stop at very different times their objectives differ by truncation as well as by the
    perturbation, and that would be read as a gradient error.
    """
    opt.sim.reset_meep()
    opt.sim.change_sources(opt.forward_sources)
    opt.design_regions[0].update_design_parameters(np.asarray(weights).ravel())
    opt.forward_monitors = [
        m.register_monitors(opt.frequencies) for m in opt.objective_arguments
    ]
    opt.sim.run(
        *opt.step_funcs,
        until_after_sources=mp.stop_when_dft_decayed(
            opt.decay_by,
            opt.minimum_run_time or 0.0,
            opt.maximum_run_time or float("inf"),
        ),
    )
    results = [m() for m in opt.objective_arguments]
    return float(np.real(objective(*results))), float(opt.sim.meep_time())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default="line0_in0", help="task to check, e.g. line0_in0")
    parser.add_argument("--resolution", type=float, default=6.0, help="pixels per um for the check")
    parser.add_argument("--beta", type=float, default=2.16, help="epoch-1 projection steepness")
    parser.add_argument("--checkpoint", type=Path, default=Path("two_line_checkpoints_0101/epoch_01.npz"))
    parser.add_argument("--decay-by", type=float, default=1e-11)
    parser.add_argument(
        "--maximum-run-time",
        type=float,
        default=2000.0,
        help="cap on each solve in Meep time units. At 6 px/um the PML is only 3.6 cells thick "
        "and a perturbed weight sometimes leaves a field tail that never reaches decay_by; without "
        "a cap one solve can outlast the whole check. 2000 is 2.6x the 775 time units of the 500 "
        "periods `epoch1.py` runs, and the record keeps the cap so the truncation is on the books",
    )
    parser.add_argument("--monitor-width", type=float, default=2.0)
    parser.add_argument("--num-gradients", type=int, default=6, help="weights sampled by Meep's FD")
    parser.add_argument("--db", type=float, default=1e-3, help="weight FD step")
    parser.add_argument("--directions", type=int, default=2, help="density directions, 2 solves each")
    parser.add_argument(
        "--eps",
        type=float,
        nargs="+",
        default=[3e-3],
        help="density FD step(s) along a direction; a list sweeps the step, which separates \"the "
        "gradient is wrong\" from \"the step crossed a kink or left the linear regime\"",
    )
    parser.add_argument(
        "--fixed-periods",
        type=float,
        default=0.0,
        help="run every solve for exactly this many optical periods by setting decay_by to 1e-30 "
        "and the run-time cap to the matching Meep time. The decay criterion is why this check "
        "started out wrong: a 1e-3 change in one weight moved the stopping time, so two runs of "
        "the same objective differed by 5e-3 in value while the gradient signal is 2e-4",
    )
    parser.add_argument(
        "--weight-eps",
        type=float,
        default=0.0,
        help="also evaluate the objective at weights +/- this much along a random weight direction; "
        "with a value small enough to be pure round-off this measures whether the objective is a "
        "function of the weights at all, or only piecewise one",
    )
    parser.add_argument(
        "--averaging",
        action="store_true",
        help="turn the MaterialGrid's subpixel averaging back on. `epoch1.build_simulation` builds "
        "it off because averaging is degenerate where the projected density is flat, which makes "
        "eps a discontinuous function of the weights; the flag exists to reproduce the old record",
    )
    parser.add_argument(
        "--local-pixels",
        type=int,
        nargs="*",
        default=[],
        help="also check directions that are a (2h+1)^2 block of density pixels, for each half-width "
        "h given. A full-field random direction moves every weight, so its 10%% disagreement with "
        "the chain rule cannot be pinned to anything; a block moves a handful of weights and the "
        "same comparison then grades them one at a time. Empty (the default) keeps a record "
        "comparable with the existing ones",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    line, index, sim, grid, weights, dropped = ap.build(
        args.only, args.resolution, args.checkpoint, args.beta, args.monitor_width
    )
    if args.averaging:
        grid.do_averaging = True
    density = np.load(args.checkpoint)["density"]
    target = e1.targets()[line][:, index]
    objective = ap.make_objective(target)
    region = ap.make_design_region(grid, weights.shape, args.resolution)
    ports = ap.make_ports(sim, args.monitor_width)
    freq = float(e1.FREQS_MEEP[line])

    if args.fixed_periods:
        decay_by = 1e-30                      # never met, so every solve runs to the cap
        maximum_run_time = args.fixed_periods / freq   # periods -> Meep time, as epoch1 does
    else:
        decay_by, maximum_run_time = args.decay_by, args.maximum_run_time

    opt = mpa.OptimizationProblem(
        simulation=sim,
        objective_functions=[objective],
        objective_arguments=ports,
        design_regions=[region],
        frequencies=[freq],
        decay_by=decay_by,
        maximum_run_time=maximum_run_time,
    )

    stop = (f"fixed {args.fixed_periods:g} periods ({maximum_run_time:.1f} Meep time), "
            f"decay_by {decay_by:g}") if args.fixed_periods else (
            f"decay_by {decay_by:g}, cap {maximum_run_time:g}")
    print(f"meep {mp.__version__} | task {args.only} | resolution {args.resolution:.2f} px/um "
          f"| weights {weights.shape} ({grid.num_params} params) | density {density.shape} "
          f"| beta {args.beta:.2f} | stop: {stop} | averaging {grid.do_averaging} "
          f"| dropped {dropped} monitor(s)")

    # 1. the density -> weights adjoints: exact inner-product identities, no solves. Done first
    #    because it is cheap, and a transposed filter would explain a bad end-to-end result.
    rng = np.random.default_rng(args.seed + 1)
    a = rng.standard_normal((density.shape[0], density.shape[1]))
    b = rng.standard_normal((density.shape[0], density.shape[1]))
    lhs = float(np.sum(e1.conic_filter(a, RADIUS_PX) * b))
    rhs = float(np.sum(a * conic_filter_transpose(b)))
    filter_rel = abs(lhs - rhs) / max(abs(lhs), 1e-300)

    a_r = rng.standard_normal((density.shape[0], density.shape[1]))
    b_r = rng.standard_normal(weights.shape)
    lhs_r = float(np.sum(e1.resample(a_r, args.resolution) * b_r))
    rhs_r = float(np.sum(a_r * resample_transpose(b_r, a_r.shape)))
    resample_rel = abs(lhs_r - rhs_r) / max(abs(lhs_r), 1e-300)

    # project is elementwise, so the chain-rule check has to carry the filter with it:
    # <P'(u) * (C delta), b> = <delta, C^T(P'(u) * b)>, with u = C(density)
    u = e1.conic_filter(density, RADIUS_PX)
    delta = rng.standard_normal(density.shape)
    delta /= np.max(np.abs(delta))
    b_p = rng.standard_normal(density.shape)
    lhs_p = float(np.sum((e1.project(e1.conic_filter(density + 1e-4 * delta, RADIUS_PX), args.beta)
                          - e1.project(e1.conic_filter(density - 1e-4 * delta, RADIUS_PX), args.beta))
                         / 2e-4 * b_p))
    rhs_p = float(np.sum(delta * conic_filter_transpose(project_derivative(u, args.beta) * b_p)))
    project_rel = abs(lhs_p - rhs_p) / max(abs(lhs_p), 1e-300)
    print(f"  adjoints: <Ca,b> vs <a,C^T b> rel {filter_rel:.2e} | "
          f"<Ra,b> vs <a,R^T b> rel {resample_rel:.2e} | "
          f"proj' vs FD rel {project_rel:.2e}")

    # 2. the analytic gradient this schedule would step along
    t0 = time.perf_counter()
    opt.prepare_forward_run()
    opt.forward_run()
    base_results = [m() for m in opt.objective_arguments]
    f_forward = float(np.real(objective(*base_results)))
    t_base = float(sim.meep_time())
    opt.adjoint_run()
    # `calculate_gradient` stores the result on the problem and returns None
    opt.calculate_gradient()
    gradient = np.asarray(opt.gradient, dtype=float).ravel()
    t_analytic = time.perf_counter() - t0
    if gradient.size != grid.num_params:
        raise SystemExit(f"gradient has {gradient.size} entries, grid has {grid.num_params}")
    print(f"  analytic: objective {f_forward:.8f}, gradient norm {np.linalg.norm(gradient):.6f}, "
          f"{t_analytic:.1f} s for forward+adjoint+gradient")
    g_weights = gradient.reshape(weights.shape)

    # Which branch of the throughput `max(0, ...)` the base point sits on: on the kink the
    # objective is only piecewise smooth, and a central difference across it reports the average
    # of the two slopes rather than the gradient, so the direction check has to be read with this.
    base_amplitudes = np.array([complex(np.asarray(c).ravel()[0]) for c in base_results])
    target_norm2 = float(np.sum(np.abs(target) ** 2))
    base_norm2 = float(np.sum(np.abs(base_amplitudes) ** 2))
    base_overlap = float(
        abs(np.sum(np.conj(target) * base_amplitudes)) ** 2 / (target_norm2 * base_norm2)
    )
    base_unit = float(np.sqrt(base_norm2) / ap.INCIDENT)
    floor = float(ap.THROUGHPUT_FLOOR * ap.ALPHA_SCALE * np.sqrt(target_norm2))
    print(f"  base point: overlap {base_overlap:.6f} | |a|/incident {base_unit:.6f} vs throughput "
          f"floor {floor:.6f} -> shortfall term "
          f"{'ACTIVE' if floor > base_unit else 'inactive'}")
    print(f"  base solve ran to t {t_base:.1f} ({stop})")

    # 2b. Is eps even a smooth function of the weights here? Cheap (no time stepping): rebuild the
    #     structure at the base weights and again after a round-off-sized weight change. The
    #     per-weight FD below and the direction check further down are only meaningful if it is.
    sim.reset_meep()
    sim.init_sim()
    eps_base = sim.get_array(component=mp.Dielectric)
    weight_probe = rng.standard_normal(weights.shape)
    grid.update_weights((weights + 1e-9 * weight_probe).ravel())
    sim.reset_meep()
    sim.init_sim()
    eps_probe = sim.get_array(component=mp.Dielectric)
    eps_jump = float(np.max(np.abs(eps_probe - eps_base)))
    eps_cells = int(np.sum(np.abs(eps_probe - eps_base) > 1e-6))
    grid.update_weights(weights.ravel())
    sim.reset_meep()
    print(f"  eps map: a 1e-9 weight change (max |dw| {1e-9 * np.abs(weight_probe).max():.1e}) "
          f"moves eps by up to {eps_jump:.2e} in {eps_cells} cells")

    # 3. Meep's own per-parameter central differences on a random sample of weights
    np.random.seed(args.seed)
    t0 = time.perf_counter()
    if args.num_gradients:
        fd, indices = opt.calculate_fd_gradient(num_gradients=args.num_gradients, db=args.db)
        fd_values = np.array([float(np.squeeze(v)) for v in fd])
        indices = np.atleast_1d(np.asarray(indices))
    else:
        fd_values, indices = np.zeros(0), np.zeros(0, dtype=int)
    t_fd = time.perf_counter() - t0
    analytic_values = gradient[indices]
    if fd_values.size:
        scale = max(float(np.max(np.abs(fd_values))), 1e-30)
        rel = np.abs(analytic_values - fd_values) / np.maximum(np.abs(fd_values), 1e-3 * scale)
        slope = float(np.dot(analytic_values, fd_values) / max(np.dot(fd_values, fd_values), 1e-300))
        cosine = float(
            np.dot(analytic_values, fd_values)
            / max(np.linalg.norm(analytic_values) * np.linalg.norm(fd_values), 1e-300)
        )
        print(f"  meep FD: {len(indices)} weights, db {args.db:g}, {t_fd:.1f} s "
              f"(2 solves each) -> slope {slope:.4f}, cosine {cosine:.6f}, "
              f"max |rel| {rel.max():.3e}, median |rel| {np.median(rel):.3e}")
        for k, value, fd_value, error in zip(indices, analytic_values, fd_values, rel):
            print(f"    k {int(k):6d}  analytic {value:+.6e}  FD {fd_value:+.6e}  rel {error:.2e}")
    else:
        rel, slope, cosine = np.zeros(0), None, None
        print("  meep FD: skipped (--num-gradients 0)")

    # put the MaterialGrid back where the probe left it (`calculate_fd_gradient` ends on a
    # perturbed weight vector and does not restore it)
    opt.design_regions[0].update_design_parameters(weights.ravel())
    opt.sim.reset_meep()
    opt.sim.change_sources(opt.forward_sources)

    if args.weight_eps:
        w_dir = rng.standard_normal(weights.shape)
        w_dir *= args.weight_eps / np.max(np.abs(w_dir))
        f_wp, _ = forward_value(opt, objective, weights + w_dir)
        f_wm, _ = forward_value(opt, objective, weights - w_dir)
        print(f"  weight probe: +/-{args.weight_eps:g} along a random weight direction gives "
              f"f {f_wp:.9f} / {f_wm:.9f} vs {f_forward:.9f} "
              f"(even shift {(f_wp + f_wm) / 2 - f_forward:+.2e}, "
              f"odd part {(f_wp - f_wm) / 2:+.2e})")
    else:
        f_wp = f_wm = None

    # 4. end to end: does stepping along the chain-rule gradient match the objective?
    g_rho = chain_gradient(g_weights, density, args.beta)
    # Control: the unperturbed weights through the same evaluation path as the perturbed ones. Any
    # difference from `f_forward` is path or truncation error, not a derivative, so the direction
    # results cannot be read without it.
    f_control, t_control = forward_value(opt, objective, weights)
    print(f"  control: unperturbed weights re-evaluated {f_control:.9f} vs forward_run {f_forward:.9f} "
          f"(delta {f_control - f_forward:+.2e}, ran to t {t_control:.1f} vs {t_base:.1f})")
    direction_set = []
    directions = rng.standard_normal((args.directions, *density.shape))
    for v in directions:
        v /= np.max(np.abs(v))
        direction_set.append((f"random {len(direction_set) + 1}", v))
    for half_width in args.local_pixels:
        center, v = local_direction(g_rho, half_width)
        direction_set.append((f"block hw {half_width} at ({center[0]},{center[1]}), "
                              f"{(2 * half_width + 1) ** 2} px", v))
    directional = []
    for n, (label, v) in enumerate(direction_set, start=1):
        chain_direction = float(np.sum(g_rho * v))
        for eps in args.eps:
            t0 = time.perf_counter()
            w_plus = e1.resample(e1.project(e1.conic_filter(density + eps * v, RADIUS_PX), args.beta),
                                 args.resolution)
            w_minus = e1.resample(e1.project(e1.conic_filter(density - eps * v, RADIUS_PX), args.beta),
                                  args.resolution)
            f_plus, t_plus = forward_value(opt, objective, w_plus)
            f_minus, t_minus = forward_value(opt, objective, w_minus)
            elapsed = time.perf_counter() - t0
            fd_direction = (f_plus - f_minus) / (2 * eps)
            map_direction = float(np.sum(g_weights * (w_plus - w_minus) / (2 * eps)))
            error = abs(chain_direction - fd_direction) / max(abs(fd_direction), 1e-12)
            # How far the perturbation actually moves the weights, and its first-order prediction:
            # a big |dw| makes the second-order term (which is even in eps) swamp a 2e-4 signal.
            dw_rms = float(np.sqrt(np.mean((w_plus - weights) ** 2)))
            dw_max = float(np.max(np.abs(w_plus - weights)))
            first_order = float(np.sum(g_weights * (w_plus - weights)))
            # how many weights the step actually touches, and how concentrated it is: a block
            # direction should move a handful and nothing else, which is the point of checking it
            step = np.abs((w_plus - w_minus) / (2 * eps))
            moved = int(np.sum(step > 0))
            n_effective = float(step.sum() ** 2 / max(np.sum(step**2), 1e-300))
            directional.append({
                "direction": n,
                "label": label,
                "weights_moved": moved,
                "weights_effective": n_effective,
                "eps": eps,
                "fd": fd_direction,
                "chain": chain_direction,
                "map": map_direction,
                "rel_error": error,
                "f_plus": f_plus,
                "f_minus": f_minus,
                "f_base": f_forward,
                "f_control": f_control,
                "dw_rms": dw_rms,
                "dw_max": dw_max,
                "first_order": first_order,
                "t_plus": t_plus,
                "t_minus": t_minus,
                "t_base": t_base,
                "seconds": elapsed,
            })
            print(f"  direction {n} ({label}) eps {eps:g}: FD {fd_direction:+.6e} | chain rule "
                  f"{chain_direction:+.6e} | g_w . dw/deps {map_direction:+.6e} "
                  f"| rel error {error:.2e} | |dw| {dw_rms:.2e} rms {dw_max:.2e} max "
                  f"| {moved} weights moved ({n_effective:.1f} effective) "
                  f"| first order {first_order:+.2e} | f {f_plus:.9f} / {f_minus:.9f} "
                  f"| t {t_plus:.0f} / {t_minus:.0f} vs {t_base:.0f} ({elapsed:.0f} s)")

    # leave the grid on the unperturbed weights, so a later run starts where it expects to
    opt.design_regions[0].update_design_parameters(weights.ravel())

    record = {
        "task": args.only,
        "resolution": args.resolution,
        "beta": args.beta,
        "averaging": bool(grid.do_averaging),
        "decay_by": args.decay_by,
        "maximum_run_time": args.maximum_run_time,
        "weights_shape": list(weights.shape),
        "design_params": int(grid.num_params),
        "objective_forward": f_forward,
        "grad_norm": float(np.linalg.norm(gradient)),
        "analytic_seconds": t_analytic,
        "fd_step": args.db,
        "fd_indices": [int(k) for k in indices],
        "fd_analytic": analytic_values.tolist(),
        "fd_values": fd_values.tolist(),
        "fd_relative": rel.tolist(),
        "fd_slope": slope,
        "fd_cosine": cosine,
        "fd_seconds": t_fd,
        "eps_jump_1e-9": eps_jump,
        "eps_cells_moved": eps_cells,
        "weight_probe_plus": f_wp,
        "weight_probe_minus": f_wm,
        "filter_adjoint_rel": filter_rel,
        "resample_adjoint_rel": resample_rel,
        "project_derivative_rel": project_rel,
        "eps": list(args.eps),
        "local_pixels": list(args.local_pixels),
        "base_seconds_run" : t_base,
        "control_value": f_control,
        "control_time": t_control,
        "base_overlap": base_overlap,
        "base_unit": base_unit,
        "throughput_floor": floor,
        "shortfall_active": bool(floor > base_unit),
        "directions": directional,
    }
    if args.json:
        args.json.write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
