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

Two things this is not:

* It is not the notebook's objective. The notebook's total adds an
  `ErosionDilationPenalty(weight=1.0)` and its `objective` field is not the sum of the four
  overlaps either; here the objective is the one `adjoint_probe.make_objective` defines -- the
  phase/gain-invariant overlap minus the throughport shortfall -- summed over the four tasks.
  Those are the numbers `meep/grad_check.py` grades, and the epoch-1 value at 10 px/um is
  0.337549 for `line0_in0` alone.
* It is not a fabricable result. Nothing checks the 140 nm rule or the connectivity of the four
  port landings the way the notebook's `geometry_report` does, and no mask is exported.

    micromamba run -n meep python meep/epoch_schedule.py --dry-run          # the schedule, no solves
    micromamba run -n meep python meep/epoch_schedule.py --epochs 2 --resolution 10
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
import grad_check as gc  # noqa: E402

import meep as mp  # noqa: E402
import meep.adjoint as mpa  # noqa: E402

# The notebook's schedule, verbatim: `beta_for(epoch) = BETA_START * BETA_GROWTH**epoch` for the
# epochs already on disk, then a hold at 3.2 with a gentler step, then an anneal to 5.0.
BETA_START, BETA_GROWTH = 2.0, 1.08
CHECKPOINT_STEP = 10
HOLD_BETA, HOLD_EPOCHS, HOLD_LR = 3.2, 10, 0.03
ANNEAL_STEPS, ANNEAL_STEP, BETA_MAX = 5, 0.4, 5.0
EPOCHS = CHECKPOINT_STEP + HOLD_EPOCHS + ANNEAL_STEPS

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
    return min(HOLD_BETA + ANNEAL_STEP * (step - CHECKPOINT_STEP - HOLD_EPOCHS), BETA_MAX)


def lr_schedule(step: int) -> float:
    """Adam step size: gentler while beta is held, back to 0.05 for the anneal."""
    if step <= CHECKPOINT_STEP:
        return 0.05
    if step <= CHECKPOINT_STEP + HOLD_EPOCHS:
        return HOLD_LR
    return 0.05


def epochs_on_disk(checkpoint: Path) -> int:
    """Which epoch `epoch_07.npz` is, so the schedule continues rather than restarting.

    The checkpoint is the only record of where the notebook's run stopped, and every printed line
    carries the number it gives; a name it cannot read raises rather than starting the schedule
    over at step 1, which would silently overwrite the notebook's epoch numbering.
    """
    return int(checkpoint.stem.split("_")[-1])


def evaluate(
    density: np.ndarray,
    tasks: list[tuple[str, int, int]],
    resolution: float,
    checkpoint: Path,
    beta: float,
    monitor_width: float,
    maximum_run_time: float,
    gradient: bool,
):
    """Every task at one density: objectives, and the summed density gradient if asked.

    The forward solve and the adjoint share one `OptimizationProblem`, so a task that needs its
    gradient costs one extra solve, not two. `chain_gradient` is the same filter^T proj' resample^T
    that `grad_check.py` verified against finite differences at this resolution.
    """
    freq_of_task = {}
    jobs, total = {}, 0.0
    g_rho = np.zeros_like(density) if gradient else None
    for name, line, index in tasks:
        sim_freq = float(e1.FREQS_MEEP[line])
        freq_of_task[name] = sim_freq
        line_out, index_out, sim, grid, weights, dropped = ap.build(
            name, resolution, checkpoint, beta, monitor_width, density
        )
        target = e1.targets()[line][:, index]
        objective = ap.make_objective(target)
        region = ap.make_design_region(grid, weights.shape, resolution)
        ports = ap.make_ports(sim, monitor_width)
        opt = mpa.OptimizationProblem(
            simulation=sim,
            objective_functions=[objective],
            objective_arguments=ports,
            design_regions=[region],
            frequencies=[sim_freq],
            decay_by=1e-30,                     # never met: every solve runs to the cap
            maximum_run_time=maximum_run_time,
        )
        t0 = time.perf_counter()
        opt.prepare_forward_run()
        opt.forward_run()
        results = [m() for m in opt.objective_arguments]
        value = float(np.real(objective(*results)))
        amps = np.array([complex(np.asarray(c).ravel()[0]) for c in results])
        seconds = time.perf_counter() - t0
        entry = {
            "objective": value,
            "overlap": float(e1.overlap(target, amps)),
            "amplitudes": [float(abs(c)) for c in amps],
            "seconds_forward": seconds,
        }
        if gradient:
            t1 = time.perf_counter()
            opt.adjoint_run()
            opt.calculate_gradient()            # stores `opt.gradient`, returns None
            g_w = np.asarray(opt.gradient, dtype=float).ravel().reshape(weights.shape)
            g_rho += gc.chain_gradient(g_w, density, beta)
            entry["seconds_adjoint"] = time.perf_counter() - t1
        jobs[name] = entry
        total += value
        print(f"    {name}: objective {value:.6f} overlap {entry['overlap']:.6f} "
              f"|a| {np.round(entry['amplitudes'], 4).tolist()} ({seconds:.0f} s forward"
              f"{', %.0f s adjoint' % entry['seconds_adjoint'] if gradient else ''})",
              flush=True)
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


def fit_own_beta(record: dict, step: int, beta: float, total: float, jobs: dict) -> bool:
    """Put one map's own-beta score on its step, where the turnover table reads it.

    `objective_total` on that entry is the map *before* the step at this step's beta, so the
    difference is the step's gain with the projection held fixed -- the pairing the first-order
    prediction is comparable with. Used both by the loop (which measures the score in the same run)
    and by `--epochs 0` (which scores a stored map), so a backfilled row has the same shape as a
    live one. Returns whether the record had an entry for that step.
    """
    for entry in record["epochs"]:
        if entry["step"] == step:
            entry["own_beta"] = {"beta": beta, "objective_total": total, "jobs": jobs}
            return True
    return False


def merge_record(disk: dict, ours: dict) -> dict:
    """Fold this run's record into the one on disk now, step by step.

    `--append` reads the record once, before the first solve, and every write used to dump that
    snapshot: a step another run appended while this one was solving (11 min at 10 px/um) was
    deleted by the next write, and the endpoint rolled back with it. Merging at write time keeps it.
    Steps this run recomputed still replace the stored ones -- that is what `--append` promises --
    and the endpoint is whichever copy reached further.
    """
    merged = dict(disk)
    steps = {entry["step"]: entry for entry in disk.get("epochs", [])}
    for entry in ours.get("epochs", []):
        steps[entry["step"]] = entry
    merged["epochs"] = [steps[s] for s in sorted(steps)]
    if (disk.get("tasks"), disk.get("resolution")) != (ours.get("tasks"), ours.get("resolution")):
        print("  ! the record on disk was written for a different task list or resolution: "
              "the entries merged into it are not comparable", flush=True)
    if ours.get("final", {}).get("after_step", -1) >= disk.get("final", {}).get("after_step", -1):
        merged["final"] = ours["final"]
    # Both copies added their own solve time to whatever they loaded, so the two totals cannot be
    # summed; the larger one undercounts a genuinely concurrent append and never double-counts it.
    merged["seconds_total"] = max(disk.get("seconds_total", 0.0), ours.get("seconds_total", 0.0))
    return merged


def write_record(path: Path, record: dict, append: bool) -> dict:
    """Write the record, merging with the file's current contents for an `--append` run.

    Returns what was written, so the caller's copy carries another run's steps instead of reverting
    them on its next write. Rank-guarded by the caller, like every other write, which is also what
    keeps the read-modify-write safe to do here.

    The bytes go to a temporary file beside the record and are renamed into place: `write_text`
    truncates first, so a run killed mid-write leaves a record that cannot be parsed at all -- the
    same failure eight interleaved ranks produced (`}}3` past the last field), one process at a time.
    `os.replace` is atomic within a directory, so a reader sees the old record or the new one, never
    half of either. A kill during the temporary write leaves that file behind (named for the pid) and
    the record untouched.
    """
    if append and path.exists():
        record = merge_record(json.loads(path.read_text()), record)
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
    parser.add_argument("--dry-run", action="store_true", help="print the schedule, run no solve")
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
                        "`seconds_total` accumulates over the runs that take steps, and each write "
                        "re-reads the file, so a step another run appended meanwhile is kept")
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
    print(f"meep {mp.__version__} | {source} | density {density.shape} "
          f"| resolution {args.resolution:.2f} px/um | {len(tasks)} tasks | "
          f"{args.periods:g} periods per solve | Adam lr from the notebook's schedule",
          flush=True)
    print(f"  map: {density_summary(density)}", flush=True)
    print(f"  moments: {moments}", flush=True)

    plan = []
    for step in range(start + 1, start + args.epochs + 1):
        lr = args.lr if args.lr is not None else lr_schedule(step)
        plan.append((step, beta_schedule(step), lr))
    if args.dry_run:
        for step, beta, lr in plan:
            print(f"  step {step:3d}  beta {beta:.3f}  lr {lr:.2f}")
        return 0

    maximum_run_time = args.periods / float(e1.FREQS_MEEP.min())
    record = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": epochs_on_disk(args.checkpoint),
        "resolution": args.resolution,
        "tasks": names,
        "periods": args.periods,
        "objective": "adjoint_probe.make_objective, summed over the tasks",
        "lr_override": args.lr,
        "from_map": str(args.from_map) if args.from_map is not None else None,
        "moments": moments,
        "epochs": [],
    }
    if args.append and args.json is not None and args.json.exists():
        record = json.loads(args.json.read_text())
        record.setdefault("epochs", [])
        print(f"  appending to {args.json}: epochs already recorded "
              f"{[e['step'] for e in record['epochs']]}", flush=True)
    t_start = time.perf_counter()
    for step, beta, lr in plan:
        t0 = time.perf_counter()
        print(f"  epoch {step} (beta {beta:.3f}, lr {lr:.2f}): objective at this epoch's starting "
              f"map, then one Adam step", flush=True)
        jobs, total, g_rho = evaluate(
            density, tasks, args.resolution, args.checkpoint, beta,
            args.monitor_width, maximum_run_time, gradient=True,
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
            args.monitor_width, maximum_run_time, gradient=False,
        )
        entry = {
            "step": step,
            "beta": beta,
            "lr": lr,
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
        final_jobs, final_total, _ = evaluate(
            density, tasks, args.resolution, args.checkpoint, beta_schedule(last),
            args.monitor_width, maximum_run_time, gradient=False,
        )
        # `--epochs 0` is how a stored map is scored at its own beta; the score belongs on its step,
        # in the same field a live run writes, or a backfilled record would not be readable by the
        # same subtraction.
        if fit_own_beta(record, last, beta_schedule(last), final_total, final_jobs):
            print(f"  -> own_beta of step {last}", flush=True)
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
    if plan:
        # `--append` extends one record over several runs, so this is the time spent solving *for the
        # record*, not the time of the run that happened to write last (a one-step append was
        # replacing 3298.9 s with its own 670 s). A probe (`--epochs 0`) adds nothing, because it
        # scores a stored map rather than taking a step of the trajectory.
        record["seconds_total"] = (record.get("seconds_total", 0.0)
                                   + time.perf_counter() - t_start)
    if args.json and mp.am_master():
        # Rank-guarded like the in-loop write: eight ranks writing here at once interleaves the
        # bytes, and the record then cannot be parsed at all (`}}3` in the tail was exactly this).
        record = write_record(args.json, record, args.append)
    print(f"total {time.perf_counter() - t_start:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
