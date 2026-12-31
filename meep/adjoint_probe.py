"""Time one forward and one adjoint solve of a single task, so the epoch cost stops being an estimate.

`meep/epoch1.py` is forward-only, and the 39-epoch cost I quoted for adding an adjoint rests on
"a backward solve costs about what a forward solve costs". This probe replaces that assumption
with a measurement: it builds one task's simulation exactly as `epoch1.py` does, wraps the two
output ports in `meep.adjoint`'s differentiable `EigenmodeCoefficient`, and times

  * the forward solve, run with the same `decay_by` an adjoint epoch would use,
  * the adjoint solve that produces the gradient of the overlap objective,
  * the material-gradient assembly,

separately, counting timesteps through a `step_funcs` tap so the decay-stopped length can be
compared with the 500 optical periods `epoch1.py` runs.

It is not an epoch driver: no density update, no checkpoint, one task, one solve pair. The
norm printed here is a cost figure, not evidence that the gradient is right; `meep/grad_check.py`
reuses this file's `build`, objective, ports and design region and grades the gradient against
Meep's own central differences and against finite differences along density directions.
`--solid` and the plain port monitors are deliberately left out, because those belong to the
forward-calibration story in `epoch1.py` and `meep/solid_probe.py`. The comparison it prints is
looked up from the committed `meep/*.log` record of the same task on the same grid, so running
`--only line1_in1` compares against `line1_in1`'s numbers and not against `line0_in0`'s.

    export MAMBA_ROOT_PREFIX=~/.mamba
    micromamba install -n meep -c conda-forge autograd      # meep.adjoint imports it
    micromamba run -n meep python meep/adjoint_probe.py --only line0_in0 --resolution 10
"""

from __future__ import annotations

import argparse
import json
import os
import re
import resource
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import epoch1 as e1  # noqa: E402

import meep as mp  # noqa: E402
import meep.adjoint as mpa  # noqa: E402

#: Meep-scale incident amplitude of a unit input (`meep/solid_input.json`, 10.1685). The ports
#: measure alpha in Meep's normalisation, so the throughput floor has to be compared in that
#: scale rather than against tidy3d's alpha_scale alone.
INCIDENT = 10.1685
ALPHA_SCALE, THROUGHPUT_FLOOR, THROUGHPUT_WEIGHT = 0.45, 0.5, 10.0


def peak_rss_mb() -> float:
    """Peak resident set size of this process, MB (ru_maxrss is kB on Linux)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def vm_hwm_mb() -> float | None:
    """VmHWM from /proc, an independent read of the same peak."""
    try:
        with open("/proc/self/status") as handle:
            for line in handle:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return None


def parse_task(name: str) -> tuple[int, int]:
    """'line0_in1' -> (0, 1)."""
    if not name.startswith("line") or "_in" not in name:
        raise SystemExit(f"--only wants a task name like line0_in1, not {name!r}")
    line, index = name[4:].split("_in")
    return int(line), int(index)


_HEADER = re.compile(r"^meep (?P<version>[0-9.]+) \| resolution (?P<resolution>[0-9.]+) px/um")
_RESULT = re.compile(
    r"^  (?P<task>line[0-9]_in[0-9]): .*overlap (?P<overlap>[0-9.]+)\s+\((?P<seconds>[0-9.]+) s\)"
)


def committed_record(task: str, resolution: float, directory: Path | None = None) -> dict | None:
    """The committed forward-only measurement of `task` at `resolution`, if one exists.

    The comparison this probe prints is only meaningful against the same task on the same grid,
    so both are looked up rather than written down: every record is a `meep/*.log` whose header
    states the resolution and whose result line names the task, the overlap and the solve time.
    Solid-region logs are skipped (different geometry, and `epoch1.py --solid` is a calibration
    run), and so is any log whose header does not state a resolution.

    Records from `res14_*.log` were 6 MPI ranks on the server and `smoke_res10*.log` were single
    core on this laptop, so the returned `file` is reported with the comparison: at 71 nm a
    single-core pair is being compared against a 6-rank solve.
    """
    directory = HERE if directory is None else Path(directory)
    for log in sorted(directory.glob("*.log")):
        grid, solid, seen_header = None, False, False
        for line in log.read_text(errors="replace").splitlines():
            header = _HEADER.match(line)
            if header and not seen_header:
                seen_header, grid = True, float(header["resolution"])
                solid = "solid design region" in line
                continue
            match = _RESULT.match(line)
            if not (match and grid is not None):
                continue
            if match["task"] != task or solid or abs(grid - resolution) > 1e-6:
                continue
            return {
                "file": log.name,
                "resolution": grid,
                "seconds": float(match["seconds"]),
                "overlap": float(match["overlap"]),
            }
    return None


def build(task: str, resolution: float, checkpoint: Path, beta: float, monitor_width: float,
          density: np.ndarray | None = None):
    """The same simulation `epoch1.py` measures, minus the plain port monitors.

    `density` overrides the checkpoint's map, which is what `meep/epoch_schedule.py` needs in order
    to rebuild the structure at a density it is stepping rather than at the one on disk.
    """
    line, index = parse_task(task)
    if density is None:
        density = np.load(checkpoint)["density"]
    projected = e1.project(e1.conic_filter(density, e1.FILTER_RADIUS / e1.PIXEL), beta=beta)
    if os.environ.get("PTA_BINARY_FORWARD") == "1":
        weights = e1.resample_built_mask(projected, resolution)
    elif os.environ.get("PTA_AREA_RESAMPLE") == "1":
        weights = e1.resample_area(projected, resolution)
    else:
        weights = e1.resample(projected, resolution)
    sim, _plain = e1.build_simulation(line, index, weights, resolution, False, monitor_width)
    # build_simulation already registered the two plain port monitors; the differentiable
    # EigenmodeCoefficient below registers its own on the same planes, so drop the duplicates
    # or the forward timing would carry two sets of DFT monitors.
    dropped = len(getattr(sim, "dft_objects", []))
    if hasattr(sim, "dft_objects"):
        sim.dft_objects = []
    grid = [g.material for g in sim.geometry if isinstance(g.material, mp.MaterialGrid)]
    if len(grid) != 1:
        raise SystemExit(f"expected one MaterialGrid in the geometry, found {len(grid)}")
    return line, index, sim, grid[0], weights, dropped


def make_design_region(grid, weights_shape, resolution: float):
    """The design region over the MaterialGrid, sized from the grid rather than from T_SIN.

    `build_simulation` sizes the Block from `nz / resolution`, and `nz = round(T_SIN * resolution)`
    is only exactly 0.3 um when the resolution is a multiple of 10/3 (10 px/um gives nz = 3).
    Deriving the region from the same integers keeps the adjoint's design volume and the material
    block on the same cells at every resolution; at 10 px/um this is 6 x 6 x 0.3 either way.
    """
    nx, ny, nz = weights_shape
    return mpa.DesignRegion(
        design_parameters=grid,
        center=mp.Vector3(0.0, 0.0, 0.0),
        size=mp.Vector3(nx / resolution, ny / resolution, nz / resolution),
    )


def make_ports(sim, monitor_width: float, input_index: int | None = None):
    """The two output ports as differentiable `EigenmodeCoefficient`s.

    With `input_index`, the incident amplitude on that input's stub is a third port,
    on the same plane and with the same width `epoch1.py --input-monitor` uses. The
    phase-aware objective divides the outputs by it, exactly as `meep/to_core.py`
    divides to form the S-matrix; the input stub is upstream of the design region,
    so this port carries the source's phase and has no density gradient of its own.
    """
    ports = [
        mpa.EigenmodeCoefficient(
            sim,
            mp.Volume(
                center=mp.Vector3(e1.DESIGN_LX / 2 + 1.0, e1.port_y(out), 0.0),
                size=mp.Vector3(0.0, monitor_width, e1.T_SIN + 1.5),
            ),
            mode=1,
            forward=True,
        )
        for out in range(e1.N)
    ]
    if input_index is not None:
        ports.append(
            mpa.EigenmodeCoefficient(
                sim,
                mp.Volume(
                    center=mp.Vector3(-e1.DESIGN_LX / 2 - 0.7, e1.port_y(input_index), 0.0),
                    size=mp.Vector3(0.0, monitor_width, e1.T_SIN + 1.5),
                ),
                mode=1,
                forward=True,
            )
        )
    return ports


def make_objective(target: np.ndarray, mode: str = "overlap"):
    """The epoch-1 objective: phase/gain-invariant overlap minus a throughput shortfall.

    Module level so `meep/grad_check.py` finite-differences this exact function instead of a copy
    that could drift away from it.

    `mode="phase"` is the phase-aware objective: a complex-field error against the
    target, up to one fitted global phase per task. That fitted phase is the LO lock's
    degree of freedom, so the objective still does not demand an absolute phase it
    cannot know, but unlike the overlap it does grade the magnitude of every element
    (the overlap normalises `|a|` away). The target is `epoch1.targets()`'s complex
    row at this task, so its relative phases and its amplitudes -- not just its power
    pattern -- are what the design is graded against.

    `mode="magnitude"` is the magnitude-target objective: the same complex-field
    error, but only of every element's magnitude, with all phases left free. The one
    phase-aware epoch measured worse than the overlap (19.83/23.31 % against
    18.56/21.46 %), and the what-if split puts the signed gate's error in the
    magnitudes: target magnitudes with the measured phases read 2.30/2.09 %, target
    phases with the measured magnitudes 22.98/24.40 %. The overlap normalises `|a|`
    away and so cannot see that, and the phase objective fits one global phase but
    still demands every relative phase. This one grades only `|S_ij|/alpha`, which
    the LO-locked pilot gain calibrates up to one common scale.
    """
    target_norm2 = float(np.sum(np.abs(target) ** 2))

    if mode == "overlap":
        def objective(c0, c1):
            import autograd.numpy as anp

            measured = anp.stack([anp.sum(c0), anp.sum(c1)])
            inner = anp.sum(anp.conj(target) * measured)
            norm2 = anp.sum(anp.abs(measured) ** 2)
            overlap = anp.abs(inner) ** 2 / (target_norm2 * norm2 + 1e-30)
            unit = anp.sqrt(norm2) / INCIDENT
            shortfall = anp.maximum(0.0, THROUGHPUT_FLOOR * ALPHA_SCALE * float(np.sqrt(target_norm2)) - unit)
            return overlap - THROUGHPUT_WEIGHT * shortfall**2 / (ALPHA_SCALE**2 * target_norm2 + 1e-30)

        return objective
    if mode == "magnitude":
        def objective(c0, c1, incident):
            import autograd.numpy as anp

            # The same ratio as the phase objective, so `|a|` is on the S-matrix scale.
            measured = anp.stack([anp.sum(c0), anp.sum(c1)]) / anp.sum(incident)
            # |z| without abs(): sqrt(|z|^2 + eps) is smooth through a dark output,
            # where abs() has no derivative and would hand back a NaN gradient.
            magnitude = anp.sqrt(anp.real(measured * anp.conj(measured)) + 1e-24)
            error = anp.sum((magnitude - np.abs(target)) ** 2) / target_norm2
            return -error

        return objective
    if mode != "phase":
        raise SystemExit(
            f"unknown objective mode {mode!r}: use 'overlap', 'phase' or 'magnitude'"
        )

    def objective(c0, c1, incident):
        import autograd.numpy as anp

        # The S-matrix element is the output amplitude over the measured input one,
        # exactly the ratio `to_core.py` forms; the source phase cancels in it.
        measured = anp.stack([anp.sum(c0), anp.sum(c1)]) / anp.sum(incident)
        inner = anp.sum(anp.conj(target) * measured)
        # min over the one global phase of ||a - e^{i phi} t||^2 -- the LO lock's
        # degree of freedom -- without dividing |a| away as the overlap does.
        error = anp.sum(anp.abs(measured) ** 2) + target_norm2 - 2.0 * anp.abs(inner)
        return -error / target_norm2

    return objective


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default="line0_in0", help="task to time, e.g. line0_in0")
    parser.add_argument("--resolution", type=float, default=10.0, help="pixels per um, 100 nm cells")
    parser.add_argument("--beta", type=float, default=2.16, help="epoch-1 projection steepness")
    parser.add_argument("--checkpoint", type=Path, default=Path("two_line_checkpoints_0101/epoch_01.npz"))
    parser.add_argument("--decay-by", type=float, default=1e-11, help="adjoint module default")
    parser.add_argument("--monitor-width", type=float, default=2.0)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    line, index, sim, grid, weights, dropped = build(
        args.only, args.resolution, args.checkpoint, args.beta, args.monitor_width
    )
    freq = float(e1.FREQS_MEEP[line])
    period = 1.0 / freq                       # one optical period in Meep time units (= lambda)
    fixed_periods = e1.PERIODS                # what epoch1.py runs: 500 periods
    target = e1.targets()[line][:, index]
    region = make_design_region(grid, weights.shape, args.resolution)
    ports = make_ports(sim, args.monitor_width)
    objective = make_objective(target)

    phase = {"name": None}
    steps = {"forward": 0, "adjoint": 0}

    def count(_sim):
        if phase["name"] in steps:
            steps[phase["name"]] += 1

    opt = mpa.OptimizationProblem(
        simulation=sim,
        objective_functions=[objective],
        objective_arguments=ports,
        design_regions=[region],
        frequencies=[freq],
        decay_by=args.decay_by,
        step_funcs=[count],
    )

    print(f"meep {mp.__version__} | task {args.only} | resolution {args.resolution:.2f} px/um "
          f"| weights {weights.shape} ({grid.num_params} design params) | decay_by {args.decay_by:g}")
    print(f"  dropped {dropped} plain port monitor(s); EigenmodeCoefficient supplies its own")

    t0 = time.perf_counter()
    opt.prepare_forward_run()
    t_build = time.perf_counter() - t0

    phase["name"] = "forward"
    t0 = time.perf_counter()
    opt.forward_run()
    t_forward = time.perf_counter() - t0
    phase["name"] = None

    phase["name"] = "adjoint"
    t0 = time.perf_counter()
    opt.adjoint_run()
    t_adjoint = time.perf_counter() - t0
    phase["name"] = None

    t0 = time.perf_counter()
    gradient = opt.calculate_gradient()
    if gradient is None:
        gradient = getattr(opt, "gradient", None)
    t_gradient = time.perf_counter() - t0

    gradient = np.asarray(gradient, dtype=float) if gradient is not None else None
    # `sim.timestep()` is the step *index*, not the step size: at resolution 10 (Courant 0.5 in
    # 3D) the first pass of this probe read 5248.0 and reported 16 million periods. The step size
    # is time / index, and Meep's own progress line agrees (step 4914 at time 245.7 -> 0.05).
    last_index = max(1, int(sim.timestep()))
    dt = float(sim.meep_time()) / last_index
    pair = t_forward + t_adjoint
    results = opt.results_list or []
    amplitudes = [complex(np.asarray(c).ravel()[0]) for c in results]
    measured = np.array(amplitudes)
    ports_overlap = float(
        abs(np.sum(np.conj(target) * measured)) ** 2
        / (target_norm2 * np.sum(np.abs(measured) ** 2))
    ) if measured.size else None
    record = {
        "committed_record": committed_record(args.only, args.resolution),
        "task": args.only,
        "resolution": args.resolution,
        "weights_shape": list(weights.shape),
        "design_params": int(grid.num_params),
        "decay_by": args.decay_by,
        "fixed_periods": fixed_periods,
        "period_time": period,
        "timestep": dt,
        "build_seconds": t_build,
        "forward_seconds": t_forward,
        "adjoint_seconds": t_adjoint,
        "gradient_seconds": t_gradient,
        "total_seconds": t_build + t_forward + t_adjoint + t_gradient,
        "pair_seconds": pair,
        "forward_steps": steps["forward"],
        "adjoint_steps": steps["adjoint"],
        "forward_periods": steps["forward"] * dt / period,
        "adjoint_periods": steps["adjoint"] * dt / period,
        "peak_rss_mb": peak_rss_mb(),
        "vm_hwm_mb": vm_hwm_mb(),
        "amplitudes": [abs(c) for c in amplitudes],
        "overlap": ports_overlap,
        "grad_norm": float(np.linalg.norm(gradient)) if gradient is not None else None,
        "grad_shape": list(gradient.shape) if gradient is not None else None,
    }

    print(f"  dt {dt:g} | forward {t_forward:.1f} s, {steps['forward']} steps = "
          f"{record['forward_periods']:.1f} periods ({steps['forward'] * dt:.1f} Meep time), "
          f"{t_forward / max(steps['forward'], 1):.4f} s/step")
    print(f"  adjoint {t_adjoint:.1f} s, {steps['adjoint']} steps = "
          f"{record['adjoint_periods']:.1f} periods, "
          f"{t_adjoint / max(steps['adjoint'], 1):.4f} s/step")
    print(f"  decay stopped {'before' if record['forward_periods'] < fixed_periods else 'at/after'} "
          f"{fixed_periods:.0f} periods: {record['forward_periods'] / fixed_periods:.2f}x the fixed run")
    comparison = record["committed_record"]
    print(f"  |a| {np.round(record['amplitudes'], 4).tolist()} | overlap {record['overlap']:.4f}"
          + (f" vs committed {comparison['overlap']:.4f} ({comparison['file']})"
             if comparison else " | no committed forward record for this task and grid"))
    print(f"  gradient {t_gradient:.1f} s, shape {record['grad_shape']}, "
          f"norm {record['grad_norm']}")
    print(f"  fixed 500 periods = {fixed_periods:.0f} periods = {fixed_periods * period:.1f} Meep time")
    print(f"  peak RSS {record['peak_rss_mb']:.0f} MB (ru_maxrss), VmHWM {record['vm_hwm_mb']:.0f} MB")
    if comparison:
        fixed = comparison["seconds"]
        print(f"  pair {pair:.1f} s vs 2 x {args.only}'s committed forward {fixed:.1f} s "
              f"({comparison['file']}) = {2 * fixed:.1f} s: {pair / (2 * fixed):.2f}x")
    else:
        print(f"  pair {pair:.1f} s; no committed forward record for {args.only} at "
              f"{args.resolution:.2f} px/um, so no comparison is claimed")
    if args.json:
        args.json.write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
