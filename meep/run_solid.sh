#!/usr/bin/env bash
# Straight-through reference: design region filled solid, input 0, both comb lines, 100 nm grid.
# The notebook's STRAIGHT_AMP rows are 0.7445/0.2571 (1550 nm) and 0.7437/0.2579 (1555 nm).
#
# Run it from anywhere: the repository root comes from this file's own location, and the
# micromamba environment from $HOME (override with MICROMAMBA / MAMBA_ROOT_PREFIX), so a checkout
# under another home directory works unchanged.
set -u
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/.mamba}"
export MPLBACKEND=Agg
MM="${MICROMAMBA:-$HOME/.local/bin/micromamba}"
if [ ! -x "$MM" ]; then
  echo "micromamba not found at $MM; see the install recipe in meep/epoch1.py" >&2
  exit 1
fi
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1

for task in line0_in0 line1_in0; do
  log="meep/solid_${task}.log"
  /usr/bin/time -f "%e s wall, %M kB max RSS" \
    "$MM" run -n meep python meep/epoch1.py --resolution 10 --solid --only "$task" \
    --budget 3600 --json "meep/solid_${task}.json" > "$log" 2>&1
  echo "${task} exit $?"
done
echo done > meep/solid.done