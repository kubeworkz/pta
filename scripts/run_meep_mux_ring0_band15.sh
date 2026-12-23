#!/usr/bin/env bash
# Manual wider-band ring 0 rerun. Run after the ring 1/2 queue finishes.
set -u
set -o pipefail
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(cd -- "$SCRIPT_DIR/.." && pwd)"
MUX="$BASE/artifacts/meep_mux"
QUEUE_LOCK="$MUX/queue_ring1_ring2.lock"
MEEP_ENV="$HOME/.mamba/envs/meep_single"
MPIRUN="$MEEP_ENV/bin/mpirun"
PYTHON="$MEEP_ENV/bin/python"

BAND_NM="15"
FIT_WINDOW_NM="12"
OUT_ARG=""

usage() {
  cat <<'EOF'
Usage: run_meep_mux_ring0_band15.sh [options]
  --band-nm N          monitor half-width in nm (default: 15)
  --fit-window-nm N    fit half-width in nm (default: 12; must be <= band)
  --out DIR            output folder (default: artifacts/meep_mux/ring0_r16_band15_fit12)
  -h, --help           show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --band-nm)
      [ $# -ge 2 ] || { echo "--band-nm needs a value" >&2; exit 2; }
      BAND_NM="$2"
      shift 2
      ;;
    --band-nm=*)
      BAND_NM="${1#*=}"
      shift
      ;;
    --fit-window-nm)
      [ $# -ge 2 ] || { echo "--fit-window-nm needs a value" >&2; exit 2; }
      FIT_WINDOW_NM="$2"
      shift 2
      ;;
    --fit-window-nm=*)
      FIT_WINDOW_NM="${1#*=}"
      shift
      ;;
    --out)
      [ $# -ge 2 ] || { echo "--out needs a value" >&2; exit 2; }
      OUT_ARG="$2"
      shift 2
      ;;
    --out=*)
      OUT_ARG="${1#*=}"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if ! awk -v b="$BAND_NM" -v f="$FIT_WINDOW_NM" 'BEGIN { exit !(b > 0 && f > 0 && f <= b) }'; then
  echo "--band-nm and --fit-window-nm must be positive, and fit window must not exceed band." >&2
  exit 2
fi

printf -v BAND_TAG '%g' "$BAND_NM"
printf -v FIT_TAG '%g' "$FIT_WINDOW_NM"
if [ -z "$OUT_ARG" ]; then
  OUT_ARG="artifacts/meep_mux/ring0_r16_band${BAND_TAG}_fit${FIT_TAG}"
fi
OUT_REL="${OUT_ARG//\{ring\}/0}"
OUT_REL="${OUT_REL%/}"
case "$OUT_REL" in
  /*) OUT="$OUT_REL" ;;
  *) OUT="$BASE/$OUT_REL" ;;
esac
REPORT="$OUT/ring0_meep_trial.json"

queue_running() {
  [ -f "$QUEUE_LOCK" ] || return 1
  ! flock -n "$QUEUE_LOCK" true >/dev/null 2>&1
}

trial_running() {
  local pid exe args
  for pid in /proc/[0-9]*; do
    pid="${pid#/proc/}"
    [ "$pid" = "$$" ] && continue
    exe="$(readlink "/proc/$pid/exe" 2>/dev/null)" || continue
    args="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null)" || continue
    case "$args" in
      *scripts/run_meep_mux_ring.py*)
        case "$exe" in
          */python*|*/mpirun*) return 0 ;;
        esac
        ;;
    esac
  done
  return 1
}

if queue_running; then
  echo "Queue is still running. Wait for it to finish before this rerun." >&2
  exit 1
fi
if trial_running; then
  echo "A mux ring trial is still running. Wait for it to finish before this rerun." >&2
  exit 1
fi
if [ -f "$REPORT" ]; then
  echo "Ring 0 rerun report already exists: $REPORT" >&2
  echo "Move it or pass --out with a new folder if you need another rerun." >&2
  exit 1
fi

cd "$BASE" || exit 1
mkdir -p "$OUT"
echo "Start ring 0 wide rerun at $(date -u +%FT%TZ), log: $OUT/run.log"
echo "Settings: band +/-${BAND_NM} nm, fit +/-${FIT_WINDOW_NM} nm, nfreq 3001"
"$MPIRUN" -np 16 "$PYTHON" scripts/run_meep_mux_ring.py \
  --ring 0 --resolution 16 --lifetimes 10 \
  --band-nm "$BAND_NM" --nfreq 3001 --fit-window-nm "$FIT_WINDOW_NM" \
  --out "$OUT_REL" --run 2>&1 | tee "$OUT/run.log"
rc=${PIPESTATUS[0]}
echo "End ring 0 wide rerun at $(date -u +%FT%TZ), exit code $rc"
if [ -f "$REPORT" ]; then
  echo "Report: $REPORT"
else
  echo "Report missing: $REPORT"
fi
exit "$rc"
