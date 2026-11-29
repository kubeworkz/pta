#!/usr/bin/env bash
# Run meep/grad_check.py for one task, recording the log and JSON next to the other records.
#
#     bash meep/run_grad_check.sh                  # line0_in0 at 6 px/um, the defaults
#     bash meep/run_grad_check.sh line1_in0 8 4 1  # task, resolution, FD samples, directions
#     AVERAGING=1 bash meep/run_grad_check.sh      # subpixel averaging on, its own record
#     LOCAL_PIXELS="0 2" NAME_SUFFIX=local bash meep/run_grad_check.sh line0_in0 10 0 1
#                                                  # add few-pixel block directions
#
# The decay threshold defaults to 1e-7 here rather than the probe's 1e-11: at 6 px/um the PML is
# 3.6 cells thick and a perturbed weight occasionally leaves a tail that never reaches 1e-11, so
# one solve can outlast the whole check. 1e-7 with the 2000 Meep-time cap (arg 6) keeps every solve
# bounded, and the log keeps both numbers. args 5 and 6 override them.
#
# Kept as a script rather than an inline command because the WSL launch path strips the nested
# quotes of a one-liner. Everything runs from the repository root, serially, like run_adjoint.sh.
set -u

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname "$here")"
cd "$root" || exit 1

export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/.mamba}"
MEEP_ENV="${MEEP_ENV:-meep}"
task="${1:-line0_in0}"
resolution="${2:-6}"
gradients="${3:-6}"
directions="${4:-2}"
decay="${5:-1e-7}"
maxtime="${6:-2000}"
# space-separated list: `EPS_LIST="0.003 0.001 0.0003" bash meep/run_grad_check.sh line0_in0 6 0 1`
# sweeps the density step; num-gradients 0 skips the per-weight stage
eps_list="${EPS_LIST:-0.003}"
# 500 periods, like epoch1's forward runs: every solve then stops at the same simulated time. Without
# this the decay stopping rule makes two evaluations of the same weights differ by ~5e-3.
fixed_periods="${FIXED_PERIODS:-500}"
# `epoch1.build_simulation` builds the MaterialGrid with subpixel averaging off, which is the
# default here; AVERAGING=1 turns it back on to reproduce the older record. The record name carries
# the resolution and the setting (`grad_check_<task>_<res>px[_avg]`) so records cannot overwrite
# each other across resolutions.
# `LOCAL_PIXELS="0 2"` adds block directions of that many density pixels each half-width; they
# answer a different question from the random directions, so give them a different record name via
# `NAME_SUFFIX=local` instead of overwriting the full-field record at the same resolution.
local_pixels="${LOCAL_PIXELS:-}"
suffix=""
extra=()
if [ "${AVERAGING:-0}" != 0 ]; then
    suffix="_avg"
    extra+=(--averaging)
fi
if [ -n "$local_pixels" ]; then
    # shellcheck disable=SC2206
    extra+=(--local-pixels $local_pixels)
fi
name="grad_check_${task}_$(printf '%g' "$resolution")px${suffix}${NAME_SUFFIX:+_$NAME_SUFFIX}"

if ! micromamba run -n "$MEEP_ENV" python -c "import meep, meep.adjoint" 2>/dev/null; then
    echo "env '$MEEP_ENV' cannot 'import meep.adjoint'; install autograd:" >&2
    echo "  micromamba install -n $MEEP_ENV -c conda-forge autograd" >&2
    exit 1
fi

# unbuffered: a 10 px/um run takes ~50 minutes and block-buffered stdout made the log lag the
# solver by tens of minutes, which reads exactly like a hung run
export PYTHONUNBUFFERED=1
micromamba run -n "$MEEP_ENV" python meep/grad_check.py \
    --only "$task" --resolution "$resolution" \
    --num-gradients "$gradients" --directions "$directions" \
    --decay-by "$decay" --maximum-run-time "$maxtime" \
    --eps $eps_list --fixed-periods "$fixed_periods" \
    --weight-eps "${WEIGHT_EPS:-0}" "${extra[@]}" \
    --json "meep/$name.json" > "meep/$name.log" 2>&1
rc=$?
echo "$name exit $rc"
if [ "$rc" -eq 0 ]; then
    grep -E "adjoints|analytic|eps map|meep FD|control|direction" "meep/$name.log" | sed 's/^/  /'
fi
exit "$rc"
