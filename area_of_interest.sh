#!/usr/bin/env bash
# area_of_interest.sh — build + execute the area-of-interest showcase notebook.
#
#   Showcases kma_absolute_location.aoi.enlarge_aoi: zoom into a lon/lat box and compare
#   KMA / HYPOINVERSE / HypoSVI with 95% horizontal error ellipses (ERH) and depth error bars (ERZ).
#   Builds notebooks/07_area_of_interest.ipynb. Runs headless under the pq-gpu env.
#
# USAGE
#   ./area_of_interest.sh [--catalog CSV] [--no-exec]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fail(){ echo "✗ $*" >&2; exit 1; }
ok(){ echo "  ✓ $*"; }
hdr(){ echo; echo "▸ $*"; }
usage(){ sed -n '2,10p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
[[ "${1:-}" == "-h" || "${1:-}" == "--help" ]] && usage 0

CATALOG="/home/msseo/works/07.SeismoStats/catalog/kma_entire_catalog_260316.csv"
PASS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --catalog) CATALOG="$2"; PASS+=(--catalog "$2"); shift 2 ;;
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
[[ -f "$CATALOG" ]] || fail "catalog not found: $CATALOG"
"$PY" -c "import pygmt, pandas, numpy, nbformat, matplotlib, obspy" 2>/dev/null \
    || fail "missing deps in $PY (need pygmt, pandas, numpy, nbformat, matplotlib, obspy)"
ok "deps importable"

hdr "building + executing notebook (log: $HERE/area_of_interest.log)"
cd "$HERE"
PYTHONPATH="$HERE:${PYTHONPATH:-}" \
    "$PY" -u -m kma_absolute_location.build_aoi_nb "${PASS[@]}" \
    2>&1 | tee "$HERE/area_of_interest.log"

hdr "done — open:"
echo "  jupyter lab $HERE/notebooks/07_area_of_interest.ipynb"
