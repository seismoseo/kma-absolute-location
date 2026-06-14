#!/usr/bin/env bash
# focal_mechanisms.sh — build + execute the focal-mechanism notebook.
#
#   SKHASH double-couple inversion from the PhaseNet+ first-motion polarities (+ SNR-gated S/P
#   ratios) over all located events, using the HypoSVI hypocentres. Selects the well-constrained
#   mechanisms (SKHASH A/B OR superb azimuthal coverage — the shallow-event rescue) and plots them as
#   beachballs on the peninsula. Builds notebooks/10_focal_mechanisms.ipynb (headless, pq-gpu).
#
#   The heavy SKHASH run caches to runs/kma_batch/focal_mechanisms.csv; delete it to re-invert.
#
# USAGE
#   ./focal_mechanisms.sh [--no-exec]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fail(){ echo "✗ $*" >&2; exit 1; }
ok(){ echo "  ✓ $*"; }
hdr(){ echo; echo "▸ $*"; }
usage(){ sed -n '2,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
[[ "${1:-}" == "-h" || "${1:-}" == "--help" ]] && usage 0
PASS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --out) PASS+=("$1" "$2"); shift 2 ;;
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
[[ -f "$HERE/runs/kma_batch/results_final.csv" ]] || fail "results_final.csv not found — run locate_catalog.sh first"
ok "results present"
[[ -n "${SKHASH_DIR:-}" && -f "$SKHASH_DIR/SKHASH.py" ]] \
    || fail "SKHASH not found — set SKHASH_DIR=/path/to/SKHASH/SKHASH in $POCKETQUAKE_DIR/.env (must contain SKHASH.py)"
ok "SKHASH: $SKHASH_DIR"
"$PY" -c "import obspy, pandas, numpy, matplotlib, pygmt, nbformat" 2>/dev/null \
    || fail "missing deps in $PY (need obspy, pandas, numpy, matplotlib, pygmt, nbformat)"
ok "obspy + pygmt + nbformat importable"

hdr "building + executing notebook (log: $HERE/focal_mechanisms.log)"
cd "$HERE"
PYTHONPATH="$HERE:${PYTHONPATH:-}" SKHASH_DIR="${SKHASH_DIR:-}" \
    "$PY" -u -m kma_absolute_location.build_focalmech_nb "${PASS[@]}" \
    2>&1 | tee "$HERE/focal_mechanisms.log"

hdr "done — open:"
echo "  jupyter lab $HERE/notebooks/10_focal_mechanisms.ipynb"
