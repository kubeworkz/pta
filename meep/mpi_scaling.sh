#!/usr/bin/env bash
# MPI scaling of this port: one filled-solid forward solve at 100 nm, repeated at 1, 2, 4 and 6
# ranks. The command is identical each time and only the rank count changes, so the wall times
# divide into a speedup curve. It also checks the thing that matters more than the speedup: that
# the physics does not depend on how the cell is split.
#
# Measured here on 8 cores of an AMD EPYC-Rome (15.6 GB RAM), pymeep 1.35.1 from the conda-forge
# `mpi_mpich` build, `--solid --only line0_in0 --resolution 10`:
#
#   ranks   wall     speedup   splitting
#   1       261.1 s  1.00x     -
#   2       142.4 s  1.83x     into 2 chunks by voxels
#   4        73.1 s  3.57x     into 4 chunks by voxels
#   6        69.3 s  3.77x     into 6 chunks by voxels
#
# The same 6-rank run took 139.5 s once while an unrelated cc1plus was compiling on the box, so
# treat a single slow row as load rather than scaling failure; the 69.3 s row is the quiet re-run.
# A serial (nompi) build of the same job takes 374.2 s on the laptop, so the 1-rank row here also
# says this host's core is ~1.43x the laptop's.
#
# Measured again on a 16-core aarch64 host (ARM, pymeep 1.35.1 `mpi_mpich`, 30 GB RAM), same command
# and same amplitudes to all printed digits, so rank invariance holds on that board too:
#
#   ranks   wall     speedup
#   1       251.1 s  1.00x
#   2       140.3 s  1.79x
#   4        78.8 s  3.19x
#   8        55.9 s  4.49x
#
# That host ran the schedule itself (`epoch_schedule.py --epochs 1 --resolution 10`, 12 solves
# including the endpoint) in 12 min at 8 ranks, against 100 min serial on the laptop, with every
# solve 53-57 s and the recorded totals reproduced to 6 decimals (step-2 total differing by
# 1.66e-12). This is where the 10 px/um epochs are cheap enough to extend by the handful.
#
# Rank-count invariance, the finding that makes the ranking usable at all: every rank count
# returned the same amplitudes to all printed digits,
#
#   |a| [7.4512, 2.8257]  ratio 0.3792  overlap 0.3144
#
# i.e. Meep's domain decomposition by voxels is exact for these mode monitors, so a rank count is
# a pure cost knob here and two runs at different `-n` are directly comparable. This script
# re-checks that rather than trusting it: it diffs the printed amplitude line across ranks and
# exits non-zero if they disagree.
#
# Needs the MPI build of pymeep (`micromamba create -n meep -c conda-forge pymeep=*=mpi*`), which
# brings its own `mpiexec`. Ranks here are MPI processes without shared memory between them; more
# ranks than cores only adds oversubscription, so 6 on 8 cores is where the curve flattens.
#
# Run it from anywhere: the repository root comes from this file's own location, the micromamba
# environment from $HOME (override with MICROMAMBA / MAMBA_ROOT_PREFIX), and the ranks with RANKS.
set -u
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/.mamba}"
export MPLBACKEND=Agg
# one BLAS/OpenMP thread per rank, or the ranks oversubscribe the cores they were given
export OMP_NUM_THREADS=1
MM="${MICROMAMBA:-$HOME/.local/bin/micromamba}"

if [ ! -x "$MM" ]; then
  echo "micromamba not found at $MM; see the install recipe in meep/epoch1.py" >&2
  exit 1
fi
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1

if ! "$MM" run -n meep python -c "import meep" >/dev/null 2>&1; then
  echo "the meep env is not usable under MAMBA_ROOT_PREFIX=$MAMBA_ROOT_PREFIX" >&2
  exit 1
fi
# a serial build has no mpiexec to launch, and `python -c "import meep"` succeeds without it
if ! "$MM" run -n meep mpiexec --version >/dev/null 2>&1; then
  echo "no mpiexec in the meep env; this needs the MPI build of pymeep (pymeep=*=mpi*)" >&2
  exit 1
fi

# SECONDS instead of /usr/bin/time: that binary is absent on Git Bash and busybox, and a missing
# timer must never stand in for a solve. Only the wall time is lost.
field() {                         # $1 log, $2 the task line, timing stripped for comparison
  grep -E "^  $2:" "$1" | head -1 | sed 's/  ([0-9.]* s)$//'
}

ref=""
failed=0
for ranks in ${RANKS:-1 2 4 6}; do
  log="meep/mpi_scale_${ranks}.log"
  start=$SECONDS
  nice -n 10 "$MM" run -n meep mpiexec -n "$ranks" python meep/epoch1.py \
    --resolution 10 --solid --only line0_in0 --budget 3600 > "$log" 2>&1
  rc=$?
  elapsed=$((SECONDS - start))
  if [ "$rc" -ne 0 ]; then
    echo "ranks ${ranks}: exit ${rc} after ${elapsed} s, see ${log}" >&2
    failed=$rc
    break
  fi
  echo "ranks ${ranks}: ${elapsed} s wall, $(grep -o 'into [0-9]* chunks by voxels' "$log" | head -1)"
  grep -E "^  line0_in0:" "$log" | head -1

  line=$(field "$log" line0_in0)
  if [ -z "$ref" ]; then
    ref="$line"
  elif [ "$line" != "$ref" ]; then
    echo "ranks ${ranks} disagrees with the 1-rank result:" >&2
    echo "  1 rank: ${ref}" >&2
    echo "  ${ranks}: ${line}" >&2
    failed=1
    break
  fi
done

if [ "$failed" -ne 0 ]; then
  echo "scaling run failed; meep/mpi_scaling.done not written" >&2
  exit "$failed"
fi
echo "rank-count invariant: ${ref}" > meep/mpi_scaling.done
echo done