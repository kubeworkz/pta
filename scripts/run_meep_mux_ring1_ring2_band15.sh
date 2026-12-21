#!/usr/bin/env bash
# Manual wider-band ring 1 and ring 2 rerun. Run after the ring 1/2 queue finishes.
set -u
set -o pipefail
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(cd -- "$SCRIPT_DIR/.." && pwd)"
MUX="$BASE/artifacts/meep_mux"
MEEP_ENV="$HOME/.mamba/envs/meep_single"
MPIRUN="$MEEP_ENV/bin/mpirun"
PYTHON="$MEEP_ENV/bin/python"

if pgrep -f "queue_ring1_ring2.sh" >/dev/null 2>&1; then
  echo "Queue is still running. Wait for it to finish before this rerun." >&2
  exit 1
fi
if pgrep -f "scripts/run_meep_mux_ring.py" >/dev/null 2>&1; then
  echo "A mux ring trial is still running. Wait for it to finish before this rerun." >&2
  exit 1
fi

cd "$BASE" || exit 1

run_ring() {
  local ring="$1"
  local out_rel="artifacts/meep_mux/ring${ring}_r16_band15_fit12"
  local out="$MUX/ring${ring}_r16_band15_fit12"
  local report="$out/ring${ring}_meep_trial.json"
  local rc
  if [ -f "$report" ]; then
    echo "Ring $ring rerun report already exists: $report"
    echo "Move it if you need another rerun."
    return 0
  fi
  mkdir -p "$out"
  echo "Start ring $ring wide rerun at $(date -u +%FT%TZ), log: $out/run.log"
  "$MPIRUN" -np 16 "$PYTHON" scripts/run_meep_mux_ring.py \
    --ring "$ring" --resolution 16 --lifetimes 10 \
    --band-nm 15 --nfreq 3001 --fit-window-nm 12.0 \
    --out "$out_rel" --run 2>&1 | tee "$out/run.log"
  rc=${PIPESTATUS[0]}
  echo "End ring $ring wide rerun at $(date -u +%FT%TZ), exit code $rc"
  if [ -f "$report" ]; then
    echo "Report: $report"
  else
    echo "Report missing: $report"
  fi
  return "$rc"
}

rc=0
run_ring 1 || rc=1
run_ring 2 || rc=1
exit "$rc"
