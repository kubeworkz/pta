#!/bin/bash
# Follow-up 30 px/um 31-lane Meep runner with an explicit period count.
# Usage: ./run_r30_periods_np16.sh <periods> <out_dir> [input ...]
# Default inputs: 11 23 12 16 19
set -uo pipefail
S="$HOME/.mamba/envs/meep_single"
cd "$HOME/pta" || exit 1
. "$HOME/pta/periods_runner_common.sh" || exit 1
run_periods_queue 30 monitors_r30 "$@"
