#!/usr/bin/env bash
# deglitch_catalog.sh — build + execute the catalogue-wide glitch-detection notebook.
#
#   Scans every located event for instrumental glitches (coda-prominence detector,
#   kma_absolute_location.despike), validates detection precision (flagged = unambiguous glitches),
#   and isolates the events whose P/S pick sits on a glitch (the re-processing target). Builds
#   notebooks/12_deglitch_catalog.ipynb; caches runs/kma_batch/glitch_scan.csv (~8 min first run).
#
# USAGE
#   ./deglitch_catalog.sh [--no-exec]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fail(){ echo "✗ $*" >&2; exit 1; }
ok(){ echo "  ✓ $*"; }
hdr(){ echo; echo "▸ $*"; }
usage(){ sed -n '2,11p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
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
"$PY" -c "import obspy, scipy, numpy, pandas, matplotlib, nbformat" 2>/dev/null \
    || fail "missing deps in $PY (need obspy, scipy, numpy, pandas, matplotlib, nbformat)"
ok "deps importable"

hdr "building + executing notebook (log: $HERE/deglitch_catalog.log)"
cd "$HERE"
PYTHONPATH="$HERE:${PYTHONPATH:-}" \
    "$PY" -u -m kma_absolute_location.build_deglitch_nb "${PASS[@]}" \
    2>&1 | tee "$HERE/deglitch_catalog.log"

hdr "done — open:"
echo "  jupyter lab $HERE/notebooks/12_deglitch_catalog.ipynb"
