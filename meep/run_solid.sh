#!/usr/bin/env bash
# Straight-through reference: design region filled solid, input 0, both comb lines, 100 nm grid.
# The notebook's STRAIGHT_AMP rows are 0.7445/0.2571 (1550 nm) and 0.7437/0.2579 (1555 nm).
set -u
export MAMBA_ROOT_PREFIX=/home/kubew/.mamba
export MPLBACKEND=Agg
MM=/home/kubew/.local/bin/micromamba
cd /mnt/c/Users/kubew/pta

for task in line0_in0 line1_in0; do
  log="meep/solid_${task}.log"
  /usr/bin/time -f "%e s wall, %M kB max RSS" \
    "$MM" run -n meep python meep/epoch1.py --resolution 10 --solid --only "$task" \
    --budget 3600 --json "meep/solid_${task}.json" > "$log" 2>&1
  echo "${task} exit $?"
done
echo done > meep/solid.done