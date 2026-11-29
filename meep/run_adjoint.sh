#!/usr/bin/env bash
# Run meep/adjoint_probe.py for one or more tasks, one after another, recording each.
#
# Each task writes meep/adjoint_probe_<task>.log and .json, so the four solve pairs that the
# per-epoch adjoint cost rests on are all regenerated the same way:
#
#     bash meep/run_adjoint.sh                       # all four tasks
#     bash meep/run_adjoint.sh line0_in1 line1_in0   # just these
#
# The solves are serial on purpose: the probe reports wall time, and two probes at once would
# measure each other's load. MAMBA_ROOT_PREFIX and the env name are overridable for a host where
# the mamba root is not under $HOME.
set -u

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname "$here")"
cd "$root" || exit 1

export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/.mamba}"
MEEP_ENV="${MEEP_ENV:-meep}"
RESOLUTION="${RESOLUTION:-10}"
tasks="${*:-line0_in0 line0_in1 line1_in0 line1_in1}"

# Preflight, so a missing mamba or env fails once with a clear message instead of per task.
if ! command -v micromamba >/dev/null 2>&1; then
    echo "micromamba is not on PATH; install it as meep/epoch1.py's docstring describes" >&2
    exit 1
fi
if ! micromamba run -n "$MEEP_ENV" python -c "import meep, meep.adjoint" 2>/dev/null; then
    echo "env '$MEEP_ENV' cannot 'import meep.adjoint'; install autograd:" >&2
    echo "  micromamba install -n $MEEP_ENV -c conda-forge autograd" >&2
    exit 1
fi

: > meep/adjoint_probe_run.log
status=0
for t in $tasks; do
    echo "=== $t ==="
    micromamba run -n "$MEEP_ENV" python meep/adjoint_probe.py \
        --only "$t" --resolution "$RESOLUTION" \
        --json "meep/adjoint_probe_$t.json" > "meep/adjoint_probe_$t.log" 2>&1
    rc=$?
    echo "$t exit $rc" >> meep/adjoint_probe_run.log
    if [ "$rc" -ne 0 ]; then
        echo "  $t failed with exit $rc, see meep/adjoint_probe_$t.log" >&2
        status="$rc"
    else
        grep -E "dt |pair |vs committed" "meep/adjoint_probe_$t.log" | sed 's/^/  /'
    fi
done

if [ "$status" -eq 0 ]; then
    echo "all tasks recorded; see meep/adjoint_probe_run.log"
fi
exit "$status"
