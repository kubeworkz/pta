#!/usr/bin/env bash
# Manual wider-band ring 0 rerun. Run after the ring 1/2 queue finishes.
set -u
set -o pipefail
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(cd -- "$SCRIPT_DIR/.." && pwd)"
MUX="$BASE/artifacts/meep_mux"
MEEP_ENV="$HOME/.mamba/envs/meep_single"
MPIRUN="$MEEP_ENV/bin/mpirun"
PYTHON="$MEEP_ENV/bin/python"
OUT_REL="artifacts/meep_mux/ring0_r16_band15_fit12"
OUT="$MUX/ring0_r16_band15_fit12"
REPORT="$OUT/ring0_meep_trial.json"

if pgrep -f "queue_ring1_ring2.sh" >/dev/null 2>&1; then
  echo "Queue is still running. Wait for it to finish before this rerun." >&2
  exit 1
fi
if pgrep -f "scripts/run_meep_mux_ring.py" >/dev/null 2>&1; then
  echo "A mux ring trial is still running. Wait for it to finish before this rerun." >&2
  exit 1
fi
if [ -f "$REPORT" ]; then
  echo "Ring 0 rerun report already exists: $REPORT" >&2
  echo "Move it or change OUT_REL if you need another rerun." >&2
  exit 1
fi

cd "$BASE" || exit 1
mkdir -p "$OUT"
echo "Start ring 0 wide rerun at $(date -u +%FT%TZ), log: $OUT/run.log"
"$MPIRUN" -np 16 "$PYTHON" scripts/run_meep_mux_ring.py \
  --ring 0 --resolution 16 --lifetimes 10 \
  --band-nm 15 --nfreq 3001 --fit-window-nm 12.0 \
  --out "$OUT_REL" --run 2>&1 | tee "$OUT/run.log"
rc=${PIPESTATUS[0]}
echo "End ring 0 wide rerun at $(date -u +%FT%TZ), exit code $rc"
if [ -f "$REPORT" ]; then
  echo "Report: $REPORT"
else
  echo "Report missing: $REPORT"
fi
exit "$rc"
