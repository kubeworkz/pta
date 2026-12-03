"""Re-baseline the two-line schedule on this machine: the notebook's Adam step, Meep's objective.

`notebooks/inverse_design_multi_two_line.ipynb` hands each epoch to tidy3d, takes one gradient per
job and steps the 150 x 150 density with Adam at `lr = 0.05`, rebuilding the design at the next
epoch's `beta`. The committed checkpoint carries the map, not the optimizer's moments or tidy3d's
gradients, so that exact trajectory cannot be continued here. What this file does instead is start
again from the checkpoint with fresh Adam state and the notebook's own schedule, and measure what
the map does -- which is the question the trajectory has to answer: at 10 px/um with the
MaterialGrid built the way `epoch1.build_simulation` now builds it, does the objective go up?

One epoch is four forward solves and four adjoints (`line0_in0`, `line0_in1`, `line1_in0`,
`line1_in1`), each stopping at exactly 500 periods like `epoch1.py`, and one Adam step on the
density. Each epoch prints the objective it measures at its own starting density, so `--epochs 3`
reports four points: the checkpoint, and the map after each of the three steps.

Measured, from the epoch-1 checkpoint at 10 px/um (`meep/epoch_schedule_epoch01_10px.{log,json}`,
which `--append` extends step by step instead of overwriting): the four-task objective starts at
**1.384546** (0.338465 / 0.331589 / 0.309521 / 0.404971, the checkpoint's map rebuilt at epoch 2's
beta 2.333) and one Adam step at lr 0.05 raises it to **1.547490** (`epochs[2].own_beta` in the
record) -- +0.162944 measured against
**+0.161721** predicted by `sum(g_rho * update)`, i.e. 0.8% apart. Every task rises (line0_in0
0.367126, line0_in1 0.384892, line1_in0 0.336991, line1_in1 0.458481).

Twenty-four steps are measured (steps 2-25). Steps 2-10 run at lr 0.05 with beta rising 2.333 ...
4.318; from step 11 the schedule holds beta at 3.2 and lr at 0.03. Each step's gain is
scored at *its own* beta, which is the only like-for-like way to set it against that step's
first-order prediction. The record holds both halves of that: `objective_total` is the map *before*
the step at this step's beta, and `own_beta` is the map *after* the step at the same beta, measured
right after the Adam step and stored on the step's entry (rank 0 only, like every other write). So
the gain of step N is one subtraction inside the record, with the projection held fixed across it:

    gain(N) = epochs[N].own_beta.objective_total - epochs[N].objective_total        (same beta)

and the table below needs nothing but the record. `--epochs 0 --from-map <map>` re-derives a row
from a saved map alone -- it scores that map at its own step's beta -- and with `--append` it fills
the same `own_beta` field. The own-beta score costs one extra forward pass per task (4 solves, about
230 s at 8 ranks), so a seven-step run is 84 solves rather than 60; the endpoint is not charged
twice, because the last step's own-beta score *is* the endpoint.

    step  beta    predicted    measured   measured/predicted   |g_rho|
    2     2.333   +0.161721    0.162944   1.008                2.994e-2
    3     2.519   +0.175360    0.173618   0.990                3.278e-2
    4     2.721   +0.181849    0.176475   0.970                3.478e-2
    5     2.939   +0.178645    0.169676   0.950                3.509e-2
    6     3.174   +0.164321    0.152716   0.929                3.313e-2
    7     3.428   +0.140238    0.128178   0.914                2.943e-2
    8     3.702   +0.112268    0.102121   0.910                2.588e-2
    9     3.998   +0.087683    0.080444   0.917                2.425e-2
   10     4.318   +0.070291    0.065315   0.929                2.452e-2
   11     3.200   +0.047408    0.034000   0.717                2.225e-2
   12     3.200   +0.045141    0.024078   0.533                2.157e-2
   13     3.200   +0.043970    0.021625   0.492                2.094e-2
   14     3.200   +0.042812    0.020368   0.476                2.016e-2
   15     3.200   +0.041517    0.018391   0.443                1.926e-2
   16     3.200   +0.040214    0.016758   0.417                1.832e-2
   17     3.200   +0.038903    0.015512   0.399                1.738e-2
   18     3.200   +0.037573    0.014210   0.378                1.647e-2
   19     3.200   +0.036272    0.012884   0.355                1.563e-2
   20     3.200   +0.035044    0.011528   0.329                1.490e-2
   21     3.600   +0.046337    0.015838   0.342                1.208e-2
       22     4.000   +0.034929    0.012159   0.348                9.235e-3
    23     4.400   +0.025776    0.009125   0.354                6.996e-3
    24     4.800   +0.018850    0.006776   0.359                5.352e-3
    25     5.000   +0.015225    0.005228   0.343                4.502e-3


The own-beta scores in that table were first measured by separate scoring runs; the record's
values were then filled in through the same field from the same maps, and the two sets agree to the
noise floor above (largest 7e-6, at step 5), which is what says the record is scoring the same map
the table describes.

Every task rises at every step and the total keeps climbing, 1.384546 -> 2.754252 across the nine.
The per-step gain turns over at step 4: 0.1629, 0.1736, **0.1765**, 0.1697, 0.1527, 0.1282, 0.1021,
0.0804, 0.0653. It rises for three steps and then falls 3.9%, 13.5%, 27.4%, 42.1%, 54.4% and 63.0%
below that peak, though the fall eased on the last step (-18.8% against step 9's -21.2%). The
first-order prediction falls faster still (0.1818 -> 0.0703, -61%), while |g_rho| peaks one step
after the gain at 3.509e-2, dips to 2.425e-2 by step 9 and rises to 2.452e-2 on step 10. So the lost
gain is the design saturating rather than the step leaving the linear regime: the ratio bottoms at
0.910 on step 8 and recovers to 0.917 and 0.929, and the map binarises hard over the last step
(fraction_grey 0.972 -> 0.325, mean 0.5921 -> 0.6128, min 0.046 -> 0.000), so step 10 is the first
whose pixels are pinned at both bounds.

Step 11 is the schedule's break rather than a tenth point on the same curve. Beta enters through the
projection of the density into epsilon, not as a penalty, so dropping it to the held 3.2 reshapes the
problem: the step-10 map scores 2.743675 at beta 3.2 against 2.754252 at 4.318. Its gain is
+0.034000, 47.9% below step 10's, and scoring both maps at one beta separates the two causes: the
step-11 map rescored at beta 4.318 (`--from-step 10`, no record write) reaches 2.784879, so the same
map change is worth +0.030627 there against +0.034000 at beta 3.2. The beta drop therefore *added*
0.0034 -- it masks 10.8% of the fall rather than causing any part of it -- and 111% of the drop is
the smaller update (lr 0.03, with |g_rho| 2.452e-2 -> 2.225e-2, whose first-order prediction falls
32.6%); at a fixed beta the fall is 53.1%, not 47.9%. Both maps rank the same way at either beta
(2.754252 -> 2.784879 at 4.318, 2.743675 -> 2.777675 at 3.2), so the climb is not an artefact of the
projection change. What stays comparable inside the step is the ratio, and it breaks the pattern:
0.717 against the 0.910-1.008 band of steps 2-10, so at beta 3.2 the step buys far less than its
first-order prediction.

Scoring the same update at 4.318 moves the ratio to 0.861: the gradient there is |g_rho| 2.337e-2
and sum(g_rho * update) is +0.035583, so the gain of +0.030627 buys 86% of first order rather than
72%. The shortfall is therefore partly a property of the held beta, not only of the map. The
prediction is *lower* at the higher beta even though |g_rho| is 5% larger, because the update is
normalised per pixel by moments recorded at 3.2 and pixels pinned at 0 or 1 cannot move; those two
effects were not separated here, so the 24.9% the prediction loses going up in beta is reported
rather than explained. The run reproduced the map's forward total at 4.318 to six digits
(2.784879), which is the check that this gradient was taken at the recorded beta with the recorded
task list; it took eight solves and wrote nothing, being a throwaway script rather than a driver
mode.

The held steps have no settled ratio, and the reading that the shortfall was converging is withdrawn:
it fell 3.3% on step 14 and then 6.9% on step 15, so the slow-down did not persist. What the held
phase shows so far, as endpoints rather than per-step chains (the table above holds the per-step
values and predictions):

    ratio       0.717 at step 11 -> 0.329 at step 20, down at every held step, 3.3%-25.6% a step
    spread      0.33-0.53, against 0.910-1.008 for the nine rising-beta steps, so not converging
    mechanism   on the anneal steps the gain and the prediction move together (22.8% against
                19.2% on step 24) as beta rises, still reaching less of the map each time: pixels
                moved 22143 -> 4106 and fraction_grey 0.289 -> 0.129, monotone in both, the pixel
                drop now 4.0% a step
    climb       objective 2.777675 -> 2.999150 (beta 3.2 then 5.0), |g_rho| 2.225e-2 -> 4.502e-3
    remaining   the ten held steps are done and so are the anneal's five, 0 steps left

The schedule has fifteen continuation steps (11-25, `EPOCHS` = 25): ten at the held beta 3.2 with
lr 0.03, then five that raise beta 0.4 a step to 5.0 with lr back at 0.05.

The freeform-core continuation (`CONTINUATION_START` = 26, `CONTINUATION_STEPS` = 15) is a new phase
on top of that closed schedule rather than an edit of it: steps 2-25 keep their own beta and lr, and
steps 26-40 hold beta at the anneal's cap 5.0 with lr back at the schedule's original 0.05. The
question it answers is whether a map that has stopped gaining at 0.03 still buys anything at the
fuller step, now that the projection can no longer be steepened. It writes its own record
(`meep/epoch_schedule_continuation_10px.json`, maps beside it) so the 25-step record is untouched,
and continues from `..._step25.npz` with that file's Adam moments, which is what makes step 26 the
chain's next step rather than a restart.

Reproducibility, measured rather than assumed: re-solving a step already in the record reproduces it
to 0.00e+00 on the same machine (x86 laptop, serial build) and to 1.66e-12 on a 16-core aarch64 host
at 8 MPI ranks, so the record can be extended wherever the solves run; two 8-rank scorings of one
saved map agreed to 7e-6, which is the noise floor these comparisons sit on. The two totals of the
first step bracket it taken the other way, which is how the sign was caught: subtracting it gave
0.309926 and 0.282311 on the two line-0 tasks while adding it gives 0.367126 and 0.384892. The
throughput shortfall stays inactive at this map, so it never shaped a step.

Each epoch writes its map next to the record (`<record>_stepNN.npz`, rank 0 only), which is what
makes the per-step scoring above cheap: a probe from any epoch now costs one forward pass (no
adjoint) instead of the whole trajectory back to the checkpoint. Those files carry Adam's moments too, and `--from-map`
continues from one of them with those moments, which is the difference between resuming the
schedule and restarting Adam.

How much the moments are worth is measured, not assumed. Replaying step 5 from the step-4 map with
*zeroed* moments (`--fresh-moments`, record `meep/epoch_schedule_fresh_moments_step05.{log,json}`)
takes a different step from the chain's: final total **2.136648** against **2.127765** (+0.42%),
first-order prediction +0.184141 against +0.178645, and the resulting maps differ by 0.0062 on
average with 17% of pixels more than 0.005 apart and a worst pixel by 0.088 -- more than one step's
0.05, because two updates can point opposite ways. With zero moments Adam's first step is exactly
`lr * sign(g)` (`update_max_abs` 0.0500, 22247 pixels moved), whereas the chain's step is the
momentum-smoothed one. So the moments are part of the state that defines the trajectory: saving the
map alone would let a resumed run be called a continuation when it is not.

The four tasks are independent -- each builds its own simulation from the same density and touches
no shared state -- so they are also a free four-way parallel job: `--jobs 4` solves one task per
process (each single-threaded, since the box is contended) and sums the four chained gradients in
task order. Order matters twice over: the sum is associative but not associative *in floating
point*, and Adam reads that sum per pixel, so summing in the driver in the recorded task order is
what makes a parallel step the same step rather than a nearly identical one. There is nothing to
exchange mid-solve, so this is process-per-task and not domain decomposition; MPI over one of these
6 x 6 um cells measured slower here than the serial build (645 s per solve at 6 ranks, ~24 min at
4, against 488 s forward + 415 s adjoint), because the halo exchange competes with foreign jobs for
the same six cores. One process per task has no such cost.

What `--jobs 4` is worth is measured against the step-25 map, the map the closed schedule ends on:
`--epochs 0 --jobs 4` re-derives all four of its objectives to six digits -- `line0_in0` 0.657505,
`line0_in1` 0.829317, `line1_in0` 0.634504, `line1_in1` 0.877824, total 2.999150 -- which is the
record's step-25 `own_beta` row, so the parallel path is the serial path's numbers rather than close
to them (`meep/parallel_check_line0_in0_10px.log`). The four forward solves took 983-986 s together
against 1359-1512 s one after another at the same map, only a 1.4-1.5x saving rather than 4x: four
single-threaded workers already saturate the six cores that this box's foreign jobs leave, so the
solves slow each other down by roughly the factor the count of processes gains.

Each entry records how many processes solved it (`processes`), because a record can mix them and the
entry is the only place that survives an `--append`: the continuation record holds step 26 solved
serially (one process, the default) and steps 27-40 solved at `--jobs 4`, so without that field a
later reader could not tell which row was solved how, or read the two rows' wall-clock numbers as
comparable. The header's `processes` is the count the run was asked for; each entry's is the count
that actually solved the tasks (no more processes than tasks).

The record's `seconds_total` is the sum of its entries' step times plus any `seconds_scoring`
stored on them: a `--epochs 0` pass takes no step, so the four forward solves it spends scoring
a stored map are kept on the entry whose `own_beta` it fills. `--append` recomputes the sum from
the merged entries on every write, so it covers every run's steps and scoring passes while setup,
printing and anything else outside a step stay out of it.

Two things this is not:

* It is not the notebook's objective. The notebook's total adds an
  `ErosionDilationPenalty(weight=1.0)` and its `objective` field is not the sum of the four
  overlaps either; here the objective is the one `adjoint_probe.make_objective` defines -- the
  phase/gain-invariant overlap minus the throughport shortfall -- summed over the four tasks.
  Those are the numbers `meep/grad_check.py` grades, and the epoch-1 value at 10 px/um is
  0.337549 for `line0_in0` alone.
* `--objective gate` is the one mode that is not scored per task. Its objective is
  `pta.verify.gate_error` on the four tasks' columns assembled into one S-matrix: a line's
  readout sums both input lanes, so the four columns are coupled and the mode can only
  score (`--epochs 0 ...`), not step -- Meep's adjoint differentiates one task's own
  objective, and a step from it would not be the gate's step. Each column is the plain port
  monitor's output divided by the plain incident one, the identical monitor set and division
  `meep/to_core.py` saves a core's S-matrix with, so the gate pass and the chip's circuit
  solve read one set of numbers: the differentiable `EigenmodeCoefficient` pair measures
  20.01/23.56 % on the step-44 map against those monitors' 19.83/23.31 %, and a single
  probe with both sets on one solve per task (`meep/monitor_probe_short_step44.json`) puts
  the whole 0.18/0.25 pp on the monitor extraction. `--inputs` names the
  ``(N, K)`` input vector (the npz `pta verify --inputs` reads), the total is the negated
  sum of the per-line errors like the phase and magnitude objectives, and every task's
  entry keeps its line's error in `gate_error`. Before any solve the driver checks in
  numpy that its four-column assembly reads the same ``E_k`` as a core's transmission
  read directly (`gate_value_identity`), on a synthetic S-matrix -- a map has no S-matrix
  until a solve runs -- so a transposed column is caught without spending the pass. At
  10 px/um one scoring pass is four forward solves (983-986 s at `--jobs 4` in
  `meep/parallel_check_line0_in0_10px.log`), against eight solves a stepped epoch takes.
* It is not a fabricable result. Nothing checks the 140 nm rule or the connectivity of the four
  port landings the way the notebook's `geometry_report` does, and no mask is exported.

Three writes that lost a measurement quietly are refused now, so an `--append` run cannot erase a
pass it did not measure and a plain write cannot replace a record it does not hold:

* an `--append` plan that would recompute a step the record already stores a scoring pass on is
  refused before the first solve, and on `--dry-run` as well, which is where a rerun is decided;
* an `--append` write that would replace a scored step's entry with a stepless one is refused at
  the write, which catches a pass another run stored while this one was solving;
* a write without `--append` over a record that stores a pass is refused at startup too, because a
  plain write replaces the record rather than merging and no step of the run restates the pass.

The ways out are explicit, since a scoring pass is a measurement and not a number to re-derive:
`--epochs 0 --append` scores the stored map again and restates the pass on its step, `--append`
takes steps the record does not hold, a new `--json` path starts a record of its own, and removing
the file says the record is being thrown away.

    micromamba run -n meep python meep/epoch_schedule.py --dry-run          # the schedule, no solves
    micromamba run -n meep python meep/epoch_schedule.py --epochs 2 --resolution 10
    micromamba run -n meep python meep/epoch_schedule.py --epochs 2 --resolution 10 --jobs 4
                                           # one process per task; same step, about a quarter of
                                           # the wall time on this four-task objective
    micromamba run -n meep python meep/epoch_schedule.py --epochs 3 --append --resolution 10 \
        --json meep/epoch_schedule_epoch01_10px.json   # extends the record, keeps steps 2 and 3
    micromamba run -n meep python meep/epoch_schedule.py --epochs 1 \
        --from-map <record>_stepNN.npz     # continue from a saved map with its Adam moments
                                           # (a map saved before the moments were written loads
                                           #  them as zero and says so)
    micromamba run -n meep python meep/epoch_schedule.py --epochs 0 --append \
        --json meep/epoch_schedule_epoch01_10px.json \
        --from-map meep/epoch_schedule_epoch01_10px_step03.npz   # score that map at its own
                                           # beta into epochs[].own_beta; takes no step
    micromamba run -n meep python meep/epoch_schedule.py --epochs 0 --objective gate \
        --inputs verify_inputs.npz --from-map <map> --append --json <record>.json
                                           # score that map's gate (the S-matrix's four
                                           # columns), no step; --inputs is W x's x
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
# `pta.verify` is pure numpy and has to import where the solves run; the Meep
# environment has no yaml, hence the lazy `pta/__init__.py`.
sys.path.insert(0, str(HERE.parent / "src"))

import adjoint_probe as ap  # noqa: E402
import epoch1 as e1  # noqa: E402
import grad_check as gc  # noqa: E402
from pta import verify as pv  # noqa: E402

import meep as mp  # noqa: E402
import meep.adjoint as mpa  # noqa: E402

# The notebook's schedule, verbatim: `beta_for(epoch) = BETA_START * BETA_GROWTH**epoch` for the
# epochs already on disk, then a hold at 3.2 with a gentler step, then an anneal to 5.0.
BETA_START, BETA_GROWTH = 2.0, 1.08
CHECKPOINT_STEP = 10
HOLD_BETA, HOLD_EPOCHS, HOLD_LR = 3.2, 10, 0.03
ANNEAL_STEPS, ANNEAL_STEP, BETA_MAX = 5, 0.4, 5.0
EPOCHS = CHECKPOINT_STEP + HOLD_EPOCHS + ANNEAL_STEPS

# The freeform-core continuation: a *new phase* after the closed schedule, not an edit of it. Steps
# 2-25 keep the beta and lr the functions below already return, so their recorded rows stay the rows
# they were measured as. From step 26 the phase holds the anneal's last beta -- the projection is at
# its cap and the anneal's own gain had fallen to +0.005228 -- and returns to the schedule's original
# step size, which asks whether a saturated map still buys anything at 0.05 rather than 0.03.
CONTINUATION_START = EPOCHS + 1                 # 26, the first step of the new phase
CONTINUATION_STEPS, CONTINUATION_LR = 15, 0.05  # steps 26-40

# tidy3d's Adam, the defaults its optimizer uses; `lr` comes from the schedule.
ADAM_BETA1, ADAM_BETA2, ADAM_EPS = 0.9, 0.999, 1e-8


def beta_for(epoch: int) -> float:
    """Projection steepness at optimizer epoch `epoch` (1-based)."""
    return BETA_START * BETA_GROWTH**epoch


def beta_schedule(step: int) -> float:
    """Projection steepness at continuation step `step` (1-based, absolute)."""
    if step <= CHECKPOINT_STEP:
        return beta_for(step)
    if step <= CHECKPOINT_STEP + HOLD_EPOCHS:
        return HOLD_BETA
    if step >= CONTINUATION_START:
        return BETA_MAX
    return min(HOLD_BETA + ANNEAL_STEP * (step - CHECKPOINT_STEP - HOLD_EPOCHS), BETA_MAX)


def lr_schedule(step: int) -> float:
    """Adam step size: gentler while beta is held, back to 0.05 for the anneal."""
    if step <= CHECKPOINT_STEP:
        return 0.05
    if step <= CHECKPOINT_STEP + HOLD_EPOCHS:
        return HOLD_LR
    if step >= CONTINUATION_START:
        return CONTINUATION_LR
    return 0.05


def epochs_on_disk(checkpoint: Path) -> int:
    """Which epoch `epoch_07.npz` is, so the schedule continues rather than restarting.

    The checkpoint is the only record of where the notebook's run stopped, and every printed line
    carries the number it gives; a name it cannot read raises rather than starting the schedule
    over at step 1, which would silently overwrite the notebook's epoch numbering.
    """
    return int(checkpoint.stem.split("_")[-1])


def solve_task(
    name: str,
    line: int,
    index: int,
    density: np.ndarray,
    resolution: float,
    checkpoint: Path,
    beta: float,
    monitor_width: float,
    maximum_run_time: float,
    gradient: bool,
    mode: str = "overlap",
):
    """One task at one density: its objective, and with `gradient` its chained |g_rho| part.

    The forward solve and the adjoint share one `OptimizationProblem`, so a task that needs its
    gradient costs one extra solve, not two. `chain_gradient` is the same filter^T proj' resample^T
    that `grad_check.py` verified against finite differences at this resolution.

    Top-level and picklable, and every input is an argument rather than driver state, so
    `evaluate` can hand the four of these to a process pool and get the same numbers back.

    In `mode == "gate"` it returns the plain-monitor amplitudes instead of building an
    `OptimizationProblem`: the gate is assembled from the four tasks by `gate_scores` and takes
    no adjoint, so that mode never reads `checkpoint` or `gradient`.
    """
    sim_freq = float(e1.FREQS_MEEP[line])
    if mode == "gate":
        # The gate is a score, not a step, so it can read the same plain port monitors
        # `meep/to_core.py` builds the saved core's S-matrix from. The engine's
        # differentiable `EigenmodeCoefficient` measures the pair (`yee_grid=True`) and
        # reads 20.01/23.56 % on the step-44 map, where the plain monitors read
        # 19.83/23.31 %, the chip's circuit solve. One probe carried both sets in one
        # solve per task (`meep/monitor_probe_short_step44.json`) and put the whole
        # 0.18/0.25 pp on the monitor extraction: the geometry moves <=0.0002 pp.
        projected = e1.project(
            e1.conic_filter(density, e1.FILTER_RADIUS / e1.PIXEL), beta=beta
        )
        weights = e1.resample(projected, resolution)
        # `maximum_run_time` is `--periods` over the fastest line (`main`), so this is
        # the period count the gate pass was asked for, not a re-derived default.
        periods = maximum_run_time * float(e1.FREQS_MEEP.min())
        t0 = time.perf_counter()
        amplitudes, incident = e1.measure(
            line, index, weights, resolution, True, monitor_width, periods=periods
        )
        # Divided exactly as the saved core is (`to_core.py`), so the gate's columns
        # are the core's S-matrix elements: a per-line common factor would cancel in
        # the readout either way, but this is the core's own ratio being read.
        ratio = np.asarray(amplitudes, dtype=complex) / complex(incident)
        seconds = time.perf_counter() - t0
        entry = {
            "objective": 0.0,               # `gate_scores` fills the line's E_k
            "amplitudes": [float(abs(c)) for c in ratio],
            "amplitudes_complex": [[float(c.real), float(c.imag)] for c in ratio],
            "incident": float(abs(incident)),
            "seconds_forward": seconds,
        }
        print(f"    {name}: |a| {np.round(entry['amplitudes'], 4).tolist()} "
              f"(|a_in| {abs(incident):.4f}, {seconds:.0f} s forward, plain "
              f"monitors)", flush=True)
        return name, entry, 0.0, None
    line_out, index_out, sim, grid, weights, dropped = ap.build(
        name, resolution, checkpoint, beta, monitor_width, density
    )
    target = e1.targets()[line][:, index]
    objective = ap.make_objective(target, mode)
    region = ap.make_design_region(grid, weights.shape, resolution)
    ports = ap.make_ports(
        sim, monitor_width,
        input_index=index if mode != "overlap" else None,
    )
    opt = mpa.OptimizationProblem(
        simulation=sim,
        objective_functions=[objective],
        objective_arguments=ports,
        design_regions=[region],
        frequencies=[sim_freq],
        decay_by=1e-30,                         # never met: every solve runs to the cap
        maximum_run_time=maximum_run_time,
    )
    t0 = time.perf_counter()
    opt.prepare_forward_run()
    opt.forward_run()
    results = [m() for m in opt.objective_arguments]
    value = float(np.real(objective(*results)))
    # The phase-aware and magnitude objectives also take the incident port, which
    # is not an output amplitude; the record keeps the two outputs, as on every
    # earlier row.
    outputs = results[: e1.N] if mode != "overlap" else results
    amps = np.array([complex(np.asarray(c).ravel()[0]) for c in outputs])
    seconds = time.perf_counter() - t0
    entry = {
        "objective": value,
        "overlap": float(e1.overlap(target, amps)),
        "amplitudes": [float(abs(c)) for c in amps],
        # The same coefficients with their phase. `|a|` alone cannot rebuild an S-matrix, and a
        # step's map is scored many times but only solved once, so the phase is recorded here
        # rather than re-solved later. Kept beside `amplitudes` (not instead of it) so every
        # earlier row still reads the same way and a row's |a| is checkable against its pair.
        "amplitudes_complex": [[float(c.real), float(c.imag)] for c in amps],
        "seconds_forward": seconds,
    }
    g_rho = None
    if gradient:
        t1 = time.perf_counter()
        opt.adjoint_run()
        opt.calculate_gradient()                # stores `opt.gradient`, returns None
        g_w = np.asarray(opt.gradient, dtype=float).ravel().reshape(weights.shape)
        g_rho = gc.chain_gradient(g_w, density, beta)
        entry["seconds_adjoint"] = time.perf_counter() - t1
    # Printed from inside the task, so a parallel run reports each task as it finishes instead of
    # holding four lines back until the slowest one returns. Children inherit this stdout.
    print(f"    {name}: objective {value:.6f} overlap {entry['overlap']:.6f} "
          f"|a| {np.round(entry['amplitudes'], 4).tolist()} ({seconds:.0f} s forward"
          f"{', %.0f s adjoint' % entry['seconds_adjoint'] if gradient else ''})",
          flush=True)
    return name, entry, value, g_rho


def _solve_task_job(payload):
    """`solve_task` as `ProcessPoolExecutor.map` wants it: one tuple in, one result out."""
    return solve_task(*payload)


def gate_scores(jobs: dict, tasks: list[tuple[str, int, int]], inputs: np.ndarray) -> float:
    """The coupled gate of the four measured tasks: E_k per line, negated and summed.

    The four tasks are the four columns of one S-matrix -- one per comb line and input --
    and a line's readout sums both input lanes, so the gate is one number rather than four
    task scores. Each column holds the plain port monitor's output over the plain incident
    one, the ratio `meep/to_core.py` saves a core with. Every task's own `objective` is its
    line's negated E_k (the same number for both inputs of the line, so the two cancel when
    the total sums the lines once) and
    `gate_error` keeps the error itself. Negated like the phase and magnitude objectives:
    the record's totals ascend and an error descends.
    """
    targets = np.asarray(e1.targets(), dtype=complex)
    k_count = targets.shape[0]
    columns: dict[tuple[str, str], np.ndarray] = {}
    for name, line, index in tasks:
        amplitudes = [complex(*c) for c in jobs[name]["amplitudes_complex"]]
        for out, amplitude in enumerate(amplitudes):
            column = np.zeros(k_count, dtype=complex)
            column[line] = amplitude
            # Keyed exactly as `verify.signal_fields` reads a saved chip S-matrix.
            columns[(f"COMB_SIG_IN_{index}_{line}@0", f"PD_POS_{out}@0")] = column
    errors = pv.gate_objective(columns, targets, inputs)
    for name, line, _index in tasks:
        jobs[name]["gate_error"] = float(errors[line])
        jobs[name]["objective"] = -float(errors[line])
    print("  gate lines: "
          + " / ".join(
              f"line {k} E_k {100 * float(errors[k]):.2f} %" for k in range(k_count)
          )
          + f" | total {-float(np.sum(errors)):+.6f}", flush=True)
    return -float(np.sum(errors))


def evaluate(
    density: np.ndarray,
    tasks: list[tuple[str, int, int]],
    resolution: float,
    checkpoint: Path,
    beta: float,
    monitor_width: float,
    maximum_run_time: float,
    gradient: bool,
    processes: int = 1,
    mode: str = "overlap",
    inputs: np.ndarray | None = None,
):
    """Every task at one density: objectives, and the summed density gradient if asked.

    `processes = 1` is the serial loop, one solve at a time in this process. Above one, the tasks
    go out one per process and their chained gradients are summed in task order -- the same sum,
    the same order, so the total is the number the serial loop produces, and a step taken from it
    is the step the serial chain would have taken. The four tasks are independent (each builds its
    own simulation from the same density), which is what makes this the whole of the parallelism:
    there is nothing to exchange mid-solve, so there is no domain decomposition and no MPI.
    `mode="gate"` scores nothing per task: `gate_scores` assembles the four columns into
    one S-matrix after the solves, and `inputs` is the ``(N, K)`` input vector the gate's
    ``W x`` needs. Its columns come from `epoch1.measure`'s plain port monitors, divided
    by the plain incident one -- the prepared map this driver builds, not the
    `EigenmodeCoefficient` pair -- so a gate pass and `meep/to_core.py`'s saved core read
    the same monitors, and `checkpoint`/`gradient` are not used in that mode.
    """
    payloads = [
        (name, line, index, density, resolution, checkpoint, beta, monitor_width,
         maximum_run_time, gradient, mode)
        for name, line, index in tasks
    ]
    workers = min(processes, len(payloads))
    if workers > 1:
        # Each worker is a single-threaded Meep solve. Without this the four of them would
        # oversubscribe the box twice over: BLAS threads inside each process, on top of processes.
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS"):
            os.environ.setdefault(var, "1")
        print(f"  {len(payloads)} tasks over {workers} processes (one task per process)",
              flush=True)
        # `spawn`, not `fork`: each child imports Meep itself instead of inheriting a parent that
        # has already built simulations, which is the safe side of a library with C globals.
        context = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, mp_context=context
        ) as pool:
            results = list(pool.map(_solve_task_job, payloads))
    else:
        results = [_solve_task_job(payload) for payload in payloads]
    jobs, total = {}, 0.0
    g_rho = np.zeros_like(density) if gradient else None
    for name, entry, value, contribution in results:
        if contribution is not None:
            g_rho += contribution
        jobs[name] = entry
        total += value
    if mode == "gate":
        total = gate_scores(jobs, tasks, inputs)
    return jobs, total, g_rho


def adam_step(density, g_rho, state, lr):
    """One tidy3d-style Adam step, clipped to the density's [0, 1] range.

    tidy3d's optimizers *ascend* the objective, so the update is added, not subtracted. That sign
    is the difference between a rising and a falling trajectory, and at this map it is not subtle:
    subtracting the step dropped every task on the first epoch (line0_in0 0.338465 -> 0.309926,
    line0_in1 0.331589 -> 0.282311), which is how this was caught.
    """
    step = state["step"] + 1
    state["m"] = ADAM_BETA1 * state["m"] + (1 - ADAM_BETA1) * g_rho
    state["v"] = ADAM_BETA2 * state["v"] + (1 - ADAM_BETA2) * g_rho**2
    m_hat = state["m"] / (1 - ADAM_BETA1**step)
    v_hat = state["v"] / (1 - ADAM_BETA2**step)
    update = lr * m_hat / (np.sqrt(v_hat) + ADAM_EPS)
    state["step"] = step
    return np.clip(density + update, 0.0, 1.0), update


def save_map(path: Path, density: np.ndarray, step: int, state: dict) -> None:
    """The map *and* Adam's state, next to the record.

    The moments are what make a later `--from-map` the schedule's next step rather than a fresh
    Adam run: with `m = v = 0` the bias correction cancels to `m_hat / sqrt(v_hat) = sign(g)`, so
    the step becomes a full `lr` in the gradient's direction for every pixel, which is a different
    step from the one the recorded chain would have taken. `adam_step` is the bias-correction
    counter, which is *not* the schedule step (`step`).
    """
    np.savez(path, density=density, step=step, adam_step=state["step"],
             adam_m=state["m"], adam_v=state["v"])


def fit_own_beta(record: dict, step: int, beta: float, total: float, jobs: dict,
                 seconds: float | None = None) -> bool:
    """Put one map's own-beta score on its step, where the turnover table reads it.

    `objective_total` on that entry is the map *before* the step at this step's beta, so the
    difference is the step's gain with the projection held fixed -- the pairing the first-order
    prediction is comparable with. Used both by the loop (which measures the score in the same run)
    and by `--epochs 0` (which scores a stored map), so a backfilled row has the same shape as a
    live one. Returns whether the record had an entry for that step. A `--epochs 0` pass takes no
    step, so its solves have no entry of their own: `seconds` records them on the entry whose
    `own_beta` the pass filled, which is where `write_record` adds them to the total.
    """
    for entry in record["epochs"]:
        if entry["step"] == step:
            entry["own_beta"] = {"beta": beta, "objective_total": total, "jobs": jobs}
            if seconds is not None:
                entry["seconds_scoring"] = seconds
            return True
    return False


def merge_record(disk: dict, ours: dict) -> dict:
    """Fold this run's record into the one on disk now, step by step.

    `--append` reads the record once, before the first solve, and every write used to dump that
    snapshot: a step another run appended while this one was solving (11 min at 10 px/um) was
    deleted by the next write, and the endpoint rolled back with it. Merging at write time keeps it.
    Steps this run recomputed still replace the stored ones -- that is what `--append` promises --
    and the endpoint is whichever copy reached further. That replacement is also what would lose a
    stored scoring pass: a rerun of a plan takes no `--epochs 0` scoring, so its stepless step
    would replace the one the record had scored and the total would be derived smaller by that
    pass (222.07 s on step 25). Nothing is refused here -- the fold is mechanical -- but
    `write_record` refuses that append against the file before calling this, and
    `check_measurement_commit.py` refuses the loss if it reaches the record anyway, by comparing
    with HEAD's copy. The total is not folded here: `write_record` derives it from the merged
    entries' step and scoring seconds.
    """
    merged = dict(disk)
    steps = {entry["step"]: entry for entry in disk.get("epochs", [])}
    for entry in ours.get("epochs", []):
        steps[entry["step"]] = entry
    merged["epochs"] = [steps[s] for s in sorted(steps)]
    if (disk.get("tasks"), disk.get("resolution")) != (ours.get("tasks"), ours.get("resolution")):
        print("  ! the record on disk was written for a different task list or resolution: "
              "the entries merged into it are not comparable", flush=True)
    # The in-loop writes happen before this run has an endpoint, so `ours` has no `final` yet while
    # `disk` may; both missing read as -1 and used to satisfy the comparison, and `ours["final"]`
    # then raised KeyError on the second step of every fresh record.
    if "final" in ours and (ours["final"].get("after_step", -1)
                            >= disk.get("final", {}).get("after_step", -1)):
        merged["final"] = ours["final"]
    # The total is not merged here: `write_record` derives it from the entries that survive this
    # merge and the scoring passes stored on them, so the two copies never need reconciling.
    return merged


def stored_passes(record):
    """The scoring passes `record` stores, by step, with their seconds."""
    return {entry["step"]: float(entry["seconds_scoring"])
            for entry in record.get("epochs", []) if "seconds_scoring" in entry}


def lost_passes(steps, record):
    """The steps in `steps` whose entry in `record` carries a scoring pass this plan would drop.

    The pass is a `--epochs 0` map scoring at the step's own beta, timed and stored on that step's
    entry, and nothing else writes the field: a stepped run's entry has none. So recomputing a
    scored step replaces the pass with nothing, and the total, derived from the entries, is smaller
    by exactly that pass.
    """
    scored = stored_passes(record)
    return [(step, scored[step]) for step in steps if step in scored]


def check_plain_overwrite(path, disk, incoming):
    """Refuse a plain write that would drop a scoring pass `disk` stores and `incoming` does not.

    A non-`--append` write replaces the record instead of merging into it, so a pass the file holds
    on a step the new record has no `seconds_scoring` for is gone from the derived total -- the same
    222.07 s loss as an appended rerun, and no step of the run restates it, since a stepped entry
    never carries the field. A record holding no pass, or one whose passes the write restates, is
    written as before.
    """
    kept = set(stored_passes(incoming))
    lost = sorted((step, seconds) for step, seconds in stored_passes(disk).items()
                  if step not in kept)
    if lost:
        step, seconds = lost[0]
        raise SystemExit(
            "refusing to overwrite %s: it stores a %.6f s scoring pass on step %d, and a plain "
            "write replaces the record instead of merging, so the pass would be gone from the "
            "total; use --append, name a new --json, or remove the file"
            % (path, seconds, step))


def check_append_plan(steps, record, path):
    """Refuse an `--append` plan that would recompute a step the record already scored.

    `write_record` refuses the same replacement, but at the write, which is after every earlier
    step in the plan has been recomputed and saved: a rerun of the 25-step plan rewrote steps 2-24
    and only then stopped at 25, leaving the record half the other run's. The plan is known before
    the first solve, so the check belongs there. A `--dry-run` reaches it as well: a plan preview
    that would drop a pass is refused before the solves it previews are spent.
    """
    lost = lost_passes(steps, record)
    if lost:
        step, seconds = lost[0]
        raise SystemExit(
            "refusing to start: step %d already carries a %.6f s scoring pass in %s, and this plan "
            "recomputes it without one, so the total would be derived that much smaller; re-score "
            "it with --epochs 0 --append, or append steps the record does not hold"
            % (step, seconds, path))


def write_record(path: Path, record: dict, append: bool) -> dict:
    """Write the record, merging with the file's current contents for an `--append` run.

    Returns what was written, so the caller's copy carries another run's steps instead of reverting
    them on its next write. Rank-guarded by the caller, like every other write, which is also what
    keeps the read-modify-write safe to do here.

    An `--append` write is checked against the file before it is merged: a step the record already
    stores with `seconds_scoring` is not replaced by this run's stepless entry for it. The total is
    derived again from the entries, so that replacement would simply be the pass smaller, and the
    pass is a `--epochs 0` map scoring that nothing else records. `SystemExit` is raised before
    anything is written, so the file keeps the pass and the run stops instead of erasing it;
    `check_append_plan` makes the same call on the plan before the first solve, so a plan that
    would lose a pass stops there rather than after the steps before it were rewritten.

    A write without `--append` replaces the record, so it is checked the other way round: a pass the
    file stores that this record does not restate is refused before the write, for the same reason
    -- a stepped run never carries `seconds_scoring`, so overwriting a scored record would simply
    derive the total without that pass.

    The bytes go to a temporary file beside the record and are renamed into place: `write_text`
    truncates first, so a run killed mid-write leaves a record that cannot be parsed at all -- the
    same failure eight interleaved ranks produced (`}}3` past the last field), one process at a time.
    `os.replace` is atomic within a directory, so a reader sees the old record or the new one, never
    half of either. A kill during the temporary write leaves that file behind (named for the pid) and
    the record untouched.
    """
    if path.exists():
        disk = json.loads(path.read_text())
        if append:
            # A step the record already scored is not replaced by this run's stepless entry for it:
            # the total is derived again from the entries and would be that pass smaller, and the
            # pass is a `--epochs 0` map scoring that nothing else records. Refused before anything
            # is written, so the file keeps the pass rather than the loss reaching a commit.
            lost = lost_passes([entry["step"] for entry in record.get("epochs", [])
                                if "seconds_scoring" not in entry], disk)
            if lost:
                step, seconds = lost[0]
                raise SystemExit(
                    "refusing to append step %d without the %.6f s scoring pass the record "
                    "stores on it: the total would be derived that much smaller"
                    % (step, seconds))
            record = merge_record(disk, record)
        else:
            # A plain write replaces the record instead of merging, so a pass on a step this record
            # does not restate leaves the total just as surely.
            check_plain_overwrite(path, disk, record)
    # Derived from the entries that were just written -- each step's `seconds` plus any no-step
    # scoring stored on it -- not carried as a running number: a run's own accumulation cannot see
    # another run's steps, and `max()` on an append dropped every step a later run added (the
    # continuation record would read 26746 s after steps 34-40, against ~48000 s of solves). A
    # `--epochs 0` pass takes no step, so it is stored on the entry whose `own_beta` it filled and
    # counted there instead of being dropped.
    record["seconds_total"] = sum(float(entry.get("seconds", 0.0))
                                  + float(entry.get("seconds_scoring", 0.0))
                                  for entry in record.get("epochs", []))
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record, indent=1, default=float))
    os.replace(tmp, path)
    return record


def density_summary(density: np.ndarray) -> dict:
    """How binarised the map is, which is what the projection is there to do."""
    return {
        "mean": float(density.mean()),
        "fraction_grey": float(np.mean((density > 0.05) & (density < 0.95))),
        "min": float(density.min()),
        "max": float(density.max()),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("two_line_checkpoints_0101/epoch_01.npz"))
    parser.add_argument("--epochs", type=int, default=2,
                        help="Adam steps to take; 0 scores the starting map at its own beta and "
                             "takes no step (which is how one row of the table is re-derived)")
    parser.add_argument("--resolution", type=float, default=10.0)
    parser.add_argument("--monitor-width", type=float, default=2.0)
    parser.add_argument("--periods", type=float, default=e1.PERIODS)
    parser.add_argument("--tasks", default="line0_in0,line0_in1,line1_in0,line1_in1",
                        help="comma-separated tasks; fewer tasks is a cheaper, different objective")
    parser.add_argument("--lr", type=float, default=None,
                        help="override the schedule's Adam step size")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the schedule, run no solve; `--append` still checks the plan "
                             "against the record, so a preview reports a plan that would drop a "
                             "stored scoring pass instead of exiting clean")
    parser.add_argument("--jobs", type=int, default=1,
                        help="tasks to solve at once: above one, each task runs in its own "
                             "single-threaded process and the gradients are summed in task "
                             "order, which is the same step the serial loop takes for a quarter "
                             "of the wall time on this four-task objective")
    parser.add_argument("--objective", choices=("overlap", "phase", "magnitude", "gate"),
                        default="overlap",
                        help="overlap is the phase/gain-invariant overlap the schedule has "
                             "always used; phase is the phase-aware complex-field error up "
                             "to one LO-lock phase per task; magnitude grades only the "
                             "amplitude of every element, with all phases left free -- the "
                             "term the what-if puts the signed gate's error in; gate is "
                             "pta.verify.gate_error on the four tasks' columns assembled "
                             "into one S-matrix -- it can only score (--epochs 0) and needs "
                             "--inputs, because a line's readout sums both input lanes; "
                             "it reads the plain port monitors the saved core is built "
                             "from, not the EigenmodeCoefficient pair")
    parser.add_argument("--inputs", type=Path, default=None,
                        help="npz with an (N, K) 'inputs' array, the same file "
                             "`pta verify --inputs` reads; required by --objective gate, "
                             "which scores W x")
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--from-map", type=Path, default=None,
                        help="start from a map this driver saved (its `*_stepNN.npz`) instead of the "
                             "checkpoint's; Adam's moments are loaded from the same file when it "
                             "carries them, which is what makes the step the chain's next one")
    parser.add_argument("--from-step", type=int, default=None,
                        help="the schedule step --from-map's map is the result of, for a file that "
                             "does not record it")
    parser.add_argument("--fresh-moments", action="store_true",
                        help="zero Adam's moments even when the map file carries them. This is not a "
                             "continuation of the recorded chain; it exists to measure how far a "
                             "fresh-moment restart lands from the real step")
    parser.add_argument("--append", action="store_true",
                        help="merge this run's epochs into an existing --json by step number instead "
                        "of overwriting it. A step that is already there is recomputed and replaced, "
                        "and the difference from the stored total is printed: the solves are "
                        "deterministic, so a nonzero difference here is a real warning. "
                        "`seconds_total` is derived on every write from the entries' step and "
                        "scoring seconds, so it covers the steps another run appended and the "
                        "`--epochs 0` passes that filled their rows, not the last run's own time. "
                        "A plan that would recompute a step the record already scored without a "
                        "scoring pass is refused before the first solve")
    args = parser.parse_args(argv)

    names = [n.strip() for n in args.tasks.split(",") if n.strip()]
    tasks = []
    for name in names:
        line, index = ap.parse_task(name)
        tasks.append((name, line, index))

    start = epochs_on_disk(args.checkpoint)
    density = np.load(args.checkpoint)["density"].astype(float)
    state = {"m": np.zeros_like(density), "v": np.zeros_like(density), "step": 0}
    source = f"checkpoint epoch {start}"
    # Where the moments came from is part of the result: a run resumed with zero moments is a
    # different trajectory from the one the record describes, and the record has to say which.
    moments = "zero, as at the start of the schedule"
    if args.from_map is not None:
        payload = np.load(args.from_map)
        if "density" not in payload.files:
            raise SystemExit(f"{args.from_map} carries no density")
        density = payload["density"].astype(float)
        if args.from_step is not None:
            start = args.from_step
        elif "step" in payload.files:
            start = int(payload["step"])
        else:
            raise SystemExit(f"{args.from_map} does not record its step; pass --from-step")
        source = f"map {args.from_map} (after step {start})"
        carries = {"adam_m", "adam_v", "adam_step"} <= set(payload.files)
        if args.fresh_moments:
            moments = "zero (--fresh-moments: not the recorded chain's next step)"
        elif carries:
            state["m"] = payload["adam_m"].astype(float)
            state["v"] = payload["adam_v"].astype(float)
            state["step"] = int(payload["adam_step"])
            moments = f"loaded from the map (Adam step counter {state['step']})"
        else:
            moments = ("zero: this map predates moment saving, so Adam restarts at "
                       "sign(g) * lr rather than continuing the chain")
    # The number of solves that actually run side by side: one per task, and never more processes
    # than tasks. This is what an entry has to record -- a row solved by four processes is not a
    # row solved by one -- so it is computed once here rather than re-derived per entry.
    processes = min(args.jobs, len(tasks))
    print(f"meep {mp.__version__} | {source} | density {density.shape} "
          f"| resolution {args.resolution:.2f} px/um | {len(tasks)} tasks in {processes} "
          f"process(es) | {args.periods:g} periods per solve | Adam lr from the notebook's "
          f"schedule | objective {args.objective}",
          flush=True)
    print(f"  map: {density_summary(density)}", flush=True)
    print(f"  moments: {moments}", flush=True)

    gate = args.objective == "gate"
    gate_inputs = None
    if gate:
        if args.inputs is None:
            raise SystemExit(
                "--objective gate needs --inputs: the gate is W x, so its input vector has "
                "to be named, and --inputs reads the same npz `pta verify --inputs` does"
            )
        try:
            gate_inputs = np.asarray(np.load(args.inputs)["inputs"], dtype=float)
        except FileNotFoundError as exc:
            raise SystemExit(f"inputs file not found: {args.inputs}") from exc
        except Exception as exc:
            raise SystemExit(f"cannot read inputs {args.inputs}: not a valid npz") from exc
        wanted = (np.asarray(e1.targets()).shape[1], np.asarray(e1.targets()).shape[0])
        if gate_inputs.shape != wanted:
            raise SystemExit(f"inputs must have shape {wanted}, got {gate_inputs.shape}")
        if len(tasks) != wanted[0] * wanted[1]:
            raise SystemExit(
                "--objective gate needs all four tasks: they are the four columns of one "
                "S-matrix, and a line's readout sums both input lanes"
            )
        if args.epochs > 0:
            raise SystemExit(
                "--objective gate can only score (--epochs 0 ...): a line's readout sums "
                "both input columns, so the four tasks are coupled into one objective and "
                "Meep's adjoint differentiates one task's own objective; a step from it "
                "would not be the gate's step. Score a saved map with --epochs 0 "
                "--from-map <map> --inputs <x.npz>"
            )
        # The cost is stated before any solve: the gate is scored from the four forward
        # solves, and it takes no adjoint.
        print(f"  gate: {len(tasks)} forward solves per scoring pass, no adjoint (the gate "
              f"couples the four tasks; a stepped epoch would be 8 solves); plain port "
              f"monitors, the set the saved core is built from", flush=True)
        # Checked in numpy before any solve: the four columns assembled into one S-matrix
        # must read the same E_k as the transmission matrix read directly. The check's
        # S-matrix is synthetic -- `--from-map`'s map has no S-matrix until a solve runs --
        # so it pins the assembly, not the map: the target with its second input column
        # scaled by 1.1 and rotated by 0.3 rad, which a common scale and a per-line phase
        # would leave invisible.
        target_matrix = np.asarray(e1.targets(), dtype=complex)
        perturbation = np.ones_like(target_matrix)
        perturbation[:, :, 1] = 1.1 * np.exp(0.3j)
        errors, difference = pv.gate_value_identity(
            target_matrix * perturbation, target_matrix, gate_inputs
        )
        print(f"  gate identity: four-column assembly vs the transmission read, max "
              f"{difference:.2e} on a synthetic S-matrix; {len(errors)} line(s)", flush=True)

    plan = []
    for step in range(start + 1, start + args.epochs + 1):
        lr = args.lr if args.lr is not None else lr_schedule(step)
        plan.append((step, beta_schedule(step), lr))
    if args.dry_run:
        for step, beta, lr in plan:
            print(f"  step {step:3d}  beta {beta:.3f}  lr {lr:.2f}")
        # The return is below the `--append` check, not here: a preview has to answer the question
        # a solve answers, and `--dry-run --append` used to print the schedule and exit 0 over a
        # plan that would drop a stored scoring pass -- the moment the plan is worth checking.

    record = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": epochs_on_disk(args.checkpoint),
        "resolution": args.resolution,
        "tasks": names,
        "periods": args.periods,
        "objective": {
            "overlap": "adjoint_probe.make_objective, summed over the tasks",
            "phase": ("adjoint_probe.make_objective(mode=phase): phase-aware complex-field "
                      "error with one fitted LO-lock phase per task, summed over the tasks"),
            "magnitude": ("adjoint_probe.make_objective(mode=magnitude): magnitude-only "
                          "complex-field error, all phases free, summed over the tasks"),
            "gate": ("pta.verify.gate_objective: the gate on the four task columns "
                     "assembled into one S-matrix (E_k per line, summed and negated); "
                     "scored only, no step, from the plain port monitors the saved "
                     "core is built from"),
        }[args.objective],
        "objective_mode": args.objective,
        "lr_override": args.lr,
        "processes": processes,
        "phase": ("continuation, beta held at %.1f" % BETA_MAX
                  if start >= EPOCHS else "notebook schedule"),
        # Absolute, so a record names its start map whatever directory it was run from.
        "from_map": str(args.from_map.resolve()) if args.from_map is not None else None,
        "moments": moments,
        "epochs": [],
    }
    if start >= EPOCHS:
        # A zero-step run scores a stored map, and `start + 1-start` would read as a reversed
        # range; name the map's own step instead.
        span = (f"steps {start + 1}-{start + args.epochs}" if args.epochs
                else f"the map after step {start}")
        print(f"  phase: continuation after the closed {EPOCHS}-step schedule -- beta held at "
              f"{BETA_MAX:.1f}, lr {CONTINUATION_LR:.2f}, {span}", flush=True)
    if args.append and args.json is not None and args.json.exists():
        record = json.loads(args.json.read_text())
        record.setdefault("epochs", [])
        print(f"  appending to {args.json}: epochs already recorded "
              f"{[e['step'] for e in record['epochs']]}", flush=True)
        # Checked before the first solve, not at the write that would lose it: every step of a
        # rejected plan would otherwise be recomputed and saved before the plan reached the step
        # whose pass it drops, which is how a rerun of the 25-step plan rewrote steps 2-24 first.
        # Reached by a dry run too, which is where a rerun is decided.
        check_append_plan([step for step, _, _ in plan], record, args.json)
    if args.json is not None and args.json.exists() and not args.append:
        # A plain write replaces the record, so every pass it stores goes with it, and no step of
        # this run restates one. Refused here for the same reason the append plan is: before the
        # solves, and on a dry run too.
        check_plain_overwrite(args.json, json.loads(args.json.read_text()), {"epochs": []})
    if args.dry_run:
        return 0
    # Only the solves need this, so it is computed below the dry run's return: a preview should not
    # require the solver's constants to be readable.
    maximum_run_time = args.periods / float(e1.FREQS_MEEP.min())
    t_start = time.perf_counter()
    for step, beta, lr in plan:
        t0 = time.perf_counter()
        print(f"  epoch {step} (beta {beta:.3f}, lr {lr:.2f}): objective at this epoch's starting "
              f"map, then one Adam step", flush=True)
        jobs, total, g_rho = evaluate(
            density, tasks, args.resolution, args.checkpoint, beta,
            args.monitor_width, maximum_run_time, gradient=True, processes=processes,
            mode=args.objective, inputs=gate_inputs,
        )
        grad_norm = float(np.linalg.norm(g_rho))
        before = density.copy()
        density, update = adam_step(density, g_rho, state, lr)
        moved = np.abs(density - before)
        # What the gradient alone predicts for this step. The next epoch's measured total is the
        # honest test of it; a sign or scale error shows up here before another epoch is spent.
        predicted = float(np.sum(g_rho * update))
        # The map this step produced, at this step's own beta. `total` above is the previous map at
        # the same beta, so the two together are the step's gain with the projection held fixed;
        # without this the record would only hold each map at the *next* epoch's beta, which mixes
        # the beta change into any difference and cannot be read as a turnover.
        own_jobs, own_total, _ = evaluate(
            density, tasks, args.resolution, args.checkpoint, beta,
            args.monitor_width, maximum_run_time, gradient=False, processes=processes,
            mode=args.objective, inputs=gate_inputs,
        )
        entry = {
            "step": step,
            "beta": beta,
            "lr": lr,
            # How this row was solved. `--append` can put rows from runs with different process
            # counts in one record, and the entry is the only place that says which is which.
            "processes": processes,
            "objective_total": total,
            "jobs": jobs,
            # The score of the map this step produced, at this step's own beta. Built into the entry
            # rather than filled in afterwards: `fit_own_beta` searches `record["epochs"]`, and a
            # step that is new has not been appended yet when its entry is built, so filling it in
            # afterwards silently stored nothing for every step a fresh run took.
            "own_beta": {"beta": beta, "objective_total": own_total, "jobs": own_jobs},
            "gradient_norm": grad_norm,
            "first_order_prediction": predicted,
            "update_max_abs": float(np.abs(update).max()),
            "density_change_max": float(moved.max()),
            "density_changed_pixels": int(np.count_nonzero(moved > 1e-6)),
            "density": density_summary(density),
            "seconds": time.perf_counter() - t0,
        }
        previous = [e for e in record["epochs"] if e["step"] == step]
        if previous:
            stored = previous[0]["objective_total"]
            print(f"  epoch {step} was already in the record: recomputed total differs by "
                  f"{abs(stored - total):.2e} from {stored:.6f}", flush=True)
            record["epochs"][record["epochs"].index(previous[0])] = entry
        else:
            record["epochs"].append(entry)
        record["epochs"].sort(key=lambda e: e["step"])
        print(f"  -> total {total:.6f} | |g_rho| {grad_norm:.3e} | step predicts "
              f"{predicted:+.6f} to first order | own beta {beta:.3f}: {own_total:.6f} "
              f"(gain {own_total - total:+.6f}) | density moved "
              f"{entry['density_changed_pixels']} of {density.size} px, max {moved.max():.4f} "
              f"| now {entry['density']} | {entry['seconds']:.0f} s", flush=True)
        if args.json and mp.am_master():
            # Under `mpiexec -n 8` every rank reaches this line; eight writers of the same bytes can
            # still leave a truncated file, so only rank 0 writes. The map itself goes next to the
            # record: with it, a probe from any epoch costs one gradient instead of the trajectory.
            record = write_record(args.json, record, args.append)
            save_map(args.json.with_name(f"{args.json.stem}_step{step:02d}.npz"), density, step, state)
    # The trajectory's endpoint is the last map at its own beta, which the loop has already measured
    # for that step's `own_beta`: same map, same beta, so it is not solved a second time.
    last = plan[-1][0] if plan else start
    if plan:
        final_jobs, final_total = own_jobs, own_total
        print("  final: the last step's own-beta score (same map, same beta)", flush=True)
    else:
        print("  final: objective at the map after the last step", flush=True)
        # A run with no step is a scoring pass: its four forward solves have no entry of their own,
        # so their time is kept on the entry whose `own_beta` the pass fills.
        t_final = time.perf_counter()
        final_jobs, final_total, _ = evaluate(
            density, tasks, args.resolution, args.checkpoint, beta_schedule(last),
            args.monitor_width, maximum_run_time, gradient=False, processes=processes,
            mode=args.objective, inputs=gate_inputs,
        )
        scoring_seconds = time.perf_counter() - t_final
        # `--epochs 0` is how a stored map is scored at its own beta; the score belongs on its step,
        # in the same field a live run writes, or a backfilled record would not be readable by the
        # same subtraction.
        if fit_own_beta(record, last, beta_schedule(last), final_total, final_jobs,
                        seconds=scoring_seconds):
            print(f"  -> own_beta of step {last} ({scoring_seconds:.0f} s scoring pass)",
                  flush=True)
        else:
            print(f"  -> no entry for step {last} in the record: score not stored", flush=True)
    print(f"  -> final total {final_total:.6f}", flush=True)
    recorded_end = record.get("final", {}).get("after_step", -1)
    if last >= recorded_end:
        # `after_step` names which step's map this endpoint is, so a record extended by --append
        # cannot be misread as still describing the previous run's endpoint
        record["final"] = {"after_step": last, "beta": beta_schedule(last),
                           "objective_total": final_total, "jobs": final_jobs,
                           "density": density_summary(density)}
    else:
        print(f"  -> keeping the recorded endpoint after step {recorded_end}: this run scored an "
              f"earlier map, not the end of the chain", flush=True)
    # `seconds_total` is derived from the record's entries in `write_record`, so `--append` covers
    # every run's steps rather than only the time of the run that happened to write last. A probe
    # (`--epochs 0`) writes no step, but its scoring pass is stored on the entry it fills, so its
    # time is in the sum rather than dropped.
    if args.json and mp.am_master():
        # Rank-guarded like the in-loop write: eight ranks writing here at once interleaves the
        # bytes, and the record then cannot be parsed at all (`}}3` in the tail was exactly this).
        record = write_record(args.json, record, args.append)
    print(f"total {time.perf_counter() - t_start:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
