#!/usr/bin/env bash
# Manual wider-band ring 1 and ring 2 rerun. Run after the ring 1/2 queue finishes.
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
SELECTED_RING=""

usage() {
  cat <<'EOF'
Usage: run_meep_mux_ring1_ring2_band15.sh [options]
  --ring N             run only ring N (1 or 2; default: both rings)
  --band-nm N          monitor half-width in nm (default: 15)
  --fit-window-nm N    fit half-width in nm (default: 12; must be <= band)
  --out PATH           output root folder, or template with {ring}
                       (default: artifacts/meep_mux/ring{ring}_r16_band15_fit12)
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
    --ring)
      [ $# -ge 2 ] || { echo "--ring needs a value" >&2; exit 2; }
      SELECTED_RING="$2"
      shift 2
      ;;
    --ring=*)
      SELECTED_RING="${1#*=}"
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

if [ -n "$SELECTED_RING" ] && [ "$SELECTED_RING" != "1" ] && [ "$SELECTED_RING" != "2" ]; then
  echo "--ring must be 1 or 2." >&2
  exit 2
fi
if ! awk -v b="$BAND_NM" -v f="$FIT_WINDOW_NM" 'BEGIN { exit !(b > 0 && f > 0 && f <= b) }'; then
  echo "--band-nm and --fit-window-nm must be positive, and fit window must not exceed band." >&2
  exit 2
fi

printf -v BAND_TAG '%g' "$BAND_NM"
printf -v FIT_TAG '%g' "$FIT_WINDOW_NM"
if [ -z "$OUT_ARG" ]; then
  OUT_ARG="artifacts/meep_mux/ring{ring}_r16_band${BAND_TAG}_fit${FIT_TAG}"
fi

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
      *scripts/run_meep_mux_ring.py*|*run_meep_mux_ring\.py*)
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

cd "$BASE" || exit 1

run_ring() {
  local ring="$1"
  local out_rel
  if [[ "$OUT_ARG" == *"{ring}"* ]]; then
    out_rel="${OUT_ARG//\{ring\}/$ring}"
  else
    out_rel="${OUT_ARG%/}/ring${ring}"
  fi
  out_rel="${out_rel%/}"
  local out
  case "$out_rel" in
    /*) out="$out_rel" ;;
    *) out="$BASE/$out_rel" ;;
  esac
  local report="$out/ring${ring}_meep_trial.json"
  local rc
  if [ -f "$report" ]; then
    echo "Ring $ring rerun report already exists: $report"
    echo "Move it or pass --out with a new folder if you need another rerun."
    return 0
  fi
  mkdir -p "$out"
  echo "Start ring $ring wide rerun at $(date -u +%FT%TZ), log: $out/run.log"
  echo "Settings: band +/-${BAND_NM} nm, fit +/-${FIT_WINDOW_NM} nm, nfreq 3001"
  "$MPIRUN" -np 16 "$PYTHON" scripts/run_meep_mux_ring.py \
    --ring "$ring" --resolution 16 --lifetimes 10 \
    --band-nm "$BAND_NM" --nfreq 3001 --fit-window-nm "$FIT_WINDOW_NM" \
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
if [ -n "$SELECTED_RING" ]; then
  run_ring "$SELECTED_RING" || rc=1
else
  run_ring 1 || rc=1
  run_ring 2 || rc=1
fi
exit "$rc"
