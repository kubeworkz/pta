#!/usr/bin/env bash
set -u
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(cd -- "$SCRIPT_DIR/.." && pwd)"
MUX="$BASE/artifacts/meep_mux"
MEEP_ENV="$HOME/.mamba/envs/meep_single"
MPIRUN="$MEEP_ENV/bin/mpirun"
PYTHON="$MEEP_ENV/bin/python"
QUEUE_LOG="$MUX/queue_ring1_ring2.log"
LOCK="$MUX/queue_ring1_ring2.lock"
RING0_REPORT="$MUX/ring0_r16_band2_fit1/ring0_meep_trial.json"

exec 9>"$LOCK"
if ! flock -n 9; then
  echo "Queue already running at $(date -u +%FT%TZ); new instance exiting" >> "$QUEUE_LOG"
  exit 0
fi

echo "$$" > "$MUX/queue_ring1_ring2.pid"
echo "Queue started at $(date -u +%FT%TZ), boot_id=$(cat /proc/sys/kernel/random/boot_id)" >> "$QUEUE_LOG"

run_ring() {
  local ring="$1"
  local out="$MUX/ring${ring}_r16_band2_fit1"
  local log="$out/run.log"
  local report="$out/ring${ring}_meep_trial.json"
  local rc
  if [ -f "$report" ]; then
    echo "Ring $ring already complete; skipping at $(date -u +%FT%TZ)" >> "$QUEUE_LOG"
    return 0
  fi
  if [ -f "$log" ]; then
    mv "$log" "$log.interrupted_$(date -u +%Y%m%dT%H%M%SZ)"
    echo "Saved previous ring $ring log before restart" >> "$QUEUE_LOG"
  fi
  echo "Ring $ring started at $(date -u +%FT%TZ)" >> "$QUEUE_LOG"
  cd "$BASE" || return 1
  "$MPIRUN" -np 16 "$PYTHON" scripts/run_meep_mux_ring.py \
    --ring "$ring" --resolution 16 --lifetimes 10 \
    --band-nm 2 --nfreq 401 --fit-window-nm 1.0 \
    --out "artifacts/meep_mux/ring${ring}_r16_band2_fit1" --run > "$log" 2>&1
  rc=$?
  if [ -f "$report" ]; then
    echo "Ring $ring finished at $(date -u +%FT%TZ), exit code $rc, report present" >> "$QUEUE_LOG"
  else
    echo "Ring $ring finished at $(date -u +%FT%TZ), exit code $rc, report missing" >> "$QUEUE_LOG"
  fi
  return "$rc"
}

ring0_running() {
  pgrep -f "scripts/run_meep_mux_ring.py --ring 0 " >/dev/null 2>&1
}

if [ ! -f "$RING0_REPORT" ] && ring0_running; then
  echo "Ring0 is running; waiting at $(date -u +%FT%TZ)" >> "$QUEUE_LOG"
fi

while [ ! -f "$RING0_REPORT" ]; do
  if ring0_running; then
    sleep 30 9>&-
  else
    echo "Ring0 report missing and no ring0 process at $(date -u +%FT%TZ); restarting ring0 from beginning" >> "$QUEUE_LOG"
    run_ring 0 || true
    if [ ! -f "$RING0_REPORT" ]; then
      echo "Ring0 restart ended without report at $(date -u +%FT%TZ); retrying after 60s" >> "$QUEUE_LOG"
      sleep 60 9>&-
    fi
  fi
done
echo "Ring0 report found at $(date -u +%FT%TZ)" >> "$QUEUE_LOG"

run_ring 1 || true
run_ring 2 || true
echo "Queue finished at $(date -u +%FT%TZ)" >> "$QUEUE_LOG"
