#!/bin/bash
# Run one Meep WDM mux ring trial on EC2 and log memory use every 30 s.
# Usage: ./run_meep_mux_ring_ec2.sh [resolution] [lifetimes] [out_dir] [band_nm] [nfreq] [fit_window_nm]
set -uo pipefail
S="$HOME/.mamba/envs/meep_single"
cd "$HOME/pta"
RES="${1:-16}"
LIFE="${2:-10}"
OUT="${3:-artifacts/meep_mux/full_r16}"
BAND="${4:-2}"
NFREQ="${5:-401}"
FIT="${6:-1}"
mkdir -p "$OUT"
rm -f "$OUT/mem.log"
(
  while true; do
    ts=$(date -u +%FT%TZ)
    total=$(awk '/MemTotal/{print $2}' /proc/meminfo)
    avail=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
    py=$(ps -eo rss,comm,args | awk '$2 ~ /^python/ && /scripts\/run_meep_mux_ring\.py/ {s+=$1; n++; if($1>m)m=$1} END{printf "%d %d %d", s/1024, n, m/1024}')
    echo "$ts total_MB=$total avail_MB=$avail py_sum_MB=${py}" >> "$OUT/mem.log"
    sleep 30
  done
) &
MON=$!
trap 'kill $MON 2>/dev/null' EXIT
echo "START ring 0 res=$RES lifetimes=$LIFE band=+/-${BAND}nm nfreq=$NFREQ fit=+/-${FIT}nm $(date -u +%FT%TZ)"
"$S/bin/mpirun" -np 16 "$S/bin/python" scripts/run_meep_mux_ring.py \
  --ring 0 --resolution "$RES" --lifetimes "$LIFE" --band-nm "$BAND" \
  --nfreq "$NFREQ" --fit-window-nm "$FIT" --out "$OUT" --run
rc=$?
echo "END rc=$rc $(date -u +%FT%TZ)"
exit "$rc"
