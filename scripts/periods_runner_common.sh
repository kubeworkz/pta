#!/bin/bash
# Shared runner for follow-up 31-lane Meep period studies on EC2.
# Sourced by run_r30_periods_np16.sh and run_r40_periods_np16.sh.

run_periods_queue() {
  local res="$1" old_folder="$2"
  shift 2
  local periods out i
  local -a inputs

  if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <periods> <out_dir> [input ...]" >&2
    return 2
  fi
  periods="$1"
  out="$2"
  shift 2

  if ! [[ "$periods" =~ ^[0-9]+([.][0-9]+)?$ ]] || \
     ! awk -v p="$periods" 'BEGIN { exit !(p > 0) }'; then
    echo "periods must be a positive number: $periods" >&2
    return 2
  fi

  if [ "$#" -gt 0 ]; then
    inputs=("$@")
  else
    inputs=(11 23 12 16 19)
  fi
  for i in "${inputs[@]}"; do
    if ! [[ "$i" =~ ^[0-9]+$ ]] || [ "$i" -lt 0 ] || [ "$i" -gt 30 ]; then
      echo "invalid input index: $i" >&2
      return 2
    fi
  done

  local out_real old_real
  out_real=$(realpath -m "$out")
  old_real=$(realpath -m "$HOME/pta/artifacts/meep_31lane/$old_folder")
  if [ "$out_real" = "$old_real" ]; then
    echo "refusing to write to the old $old_folder folder; use a separate output folder" >&2
    return 2
  fi
  local existing
  existing=$(compgen -G "$out/verify_in*.npz" || true)
  if [ -n "$existing" ]; then
    echo "refusing to write to $out: it already contains verify_in*.npz files" >&2
    return 2
  fi
  if ! mkdir -p "$out"; then
    echo "cannot create output folder: $out" >&2
    return 1
  fi

  local log="$out/queue.log"
  (
    while true; do
      ts=$(date -u +%FT%TZ)
      total=$(awk '/MemTotal/{print $2}' /proc/meminfo)
      avail=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
      py=$(ps -eo rss,comm,args | awk '$2 ~ /^python/ && /scripts\/verify_meep_31lane\.py/ {s+=$1; n++; if($1>m)m=$1} END{printf "%d %d %d", s/1024, n, m/1024}')
      echo "$ts total_MB=$total avail_MB=$avail py_sum_MB=${py}" >> "$out/mem.log"
      sleep 30
    done
  ) &
  local mon=$!
  trap "kill $mon 2>/dev/null" EXIT

  {
    echo "START follow-up $res px/um periods=$periods out=$out inputs=${inputs[*]} $(date -u +%FT%TZ)"
    for i in "${inputs[@]}"; do
      echo "START input $i periods=$periods $(date -u +%FT%TZ)"
      "$S/bin/mpirun" -np 16 "$S/bin/python" scripts/verify_meep_31lane.py \
        --resolution "$res" --input "$i" --periods "$periods" --out "$out" --run
      local rc=$?
      echo "END input $i rc=$rc periods=$periods $(date -u +%FT%TZ)"
      if [ "$rc" -ne 0 ]; then
        echo "FAILED input $i rc=$rc periods=$periods $(date -u +%FT%TZ)"
        exit "$rc"
      fi
    done
    echo "ALL DONE periods=$periods $(date -u +%FT%TZ)"
  } >> "$log" 2>&1
}
