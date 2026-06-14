#!/usr/bin/env bash
# deglitch_reprocess.sh — build + execute the deglitch RE-PROCESSING notebook (notebook 13).
#
#   For the glitch-affected events (notebook 12's glitch_reprocess_targets.csv) this:
#     despike gathered waveforms -> re-pick (PhaseNet+) -> re-locate (HYPOINVERSE + HypoSVI)
#     -> re-focal-mechanism (SKHASH), all BEFORE vs AFTER, with the 3 before/after figures per event.
#
#   Heavy compute is cached under runs/kma_batch/despike/ (relocations.csv, mech_before/after.csv) by
#   kma_absolute_location.reprocess; the notebook reads the caches. Use --force to recompute from scratch
#   (re-runs PhaseNet+ picking + HypoSVI for all 30 events + both SKHASH runs — tens of minutes).
#
# USAGE
#   ./deglitch_reprocess.sh [--force] [--no-exec]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fail(){ echo "✗ $*" >&2; exit 1; }
ok(){ echo "  ✓ $*"; }
hdr(){ echo; echo "▸ $*"; }
usage(){ sed -n '2,14p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
[[ "${1:-}" == "-h" || "${1:-}" == "--help" ]] && usage 0
FORCE=0
PASS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --force) FORCE=1; shift ;;
        --no-exec) PASS+=("$1"); shift ;;
        -h|--help) usage 0 ;;
        *) fail "unknown option: $1" ;;
    esac
done

hdr "preflight"
[[ -f "$HERE/.env" ]] && { set -a; . "$HERE/.env"; set +a; }
POCKETQUAKE_DIR="${POCKETQUAKE_DIR:-/home/msseo/works/15.PocketQuake}"
[[ -f "$POCKETQUAKE_DIR/.env" ]] && { set -a; . "$POCKETQUAKE_DIR/.env"; set +a; }
PY="${POCKETQUAKE_PYTHON:-/home/msseo/miniforge3/envs/pq-gpu/bin/python}"
[[ -x "$PY" ]] || PY="$(command -v python3 || command -v python)"
ok "python: $PY"
[[ -f "$HERE/runs/kma_batch/glitch_reprocess_targets.csv" ]] \
    || fail "glitch_reprocess_targets.csv not found — run ./deglitch_catalog.sh first (notebook 12)"
ok "targets present"
SKHASH_DIR="${SKHASH_DIR:-}"
[[ -n "$SKHASH_DIR" && -f "$SKHASH_DIR/SKHASH.py" ]] \
    || fail "SKHASH not found — set SKHASH_DIR in PocketQuake's .env (needs SKHASH.py)"
ok "SKHASH: $SKHASH_DIR"
"$PY" -c "import obspy, scipy, numpy, pandas, matplotlib, nbformat, torch" 2>/dev/null \
    || fail "missing deps in $PY (need obspy, scipy, numpy, pandas, matplotlib, nbformat, torch)"
ok "deps importable"

if [[ "$FORCE" == "1" ]]; then
    hdr "precomputing caches (--force: re-pick + re-locate + 2×SKHASH for all targets)"
    cd "$HERE"
    PYTHONPATH="$HERE:${PYTHONPATH:-}" CUDA_VISIBLE_DEVICES="" "$PY" -u run_reprocess.py --force \
        2>&1 | tee "$HERE/reprocess_run.log"
fi

hdr "building + executing notebook (log: $HERE/deglitch_reprocess.log)"
cd "$HERE"
PYTHONPATH="$HERE:${PYTHONPATH:-}" CUDA_VISIBLE_DEVICES="" \
    "$PY" -u -m kma_absolute_location.build_deglitch_reprocess_nb "${PASS[@]}" \
    2>&1 | tee "$HERE/deglitch_reprocess.log"

hdr "done — open:"
echo "  jupyter lab $HERE/notebooks/13_deglitch_reprocess.ipynb"
