#!/usr/bin/env bash
# depth_structure.sh — build + execute the depth-structure notebook (binned maps + cross-sections).
#
#   Reads the completed Phase B results + per-event HypoSVI covariance and builds
#   notebooks/06_depth_structure.ipynb: depth-binned event maps (6 bins x KMA/HINV/SVI) and
#   overlapping +/-0.25 deg depth cross-sections along 0.5 deg lat/lon lines with 95% depth error
#   bars. PyGMT for maps, matplotlib for sections. Runs headless under the pq-gpu env.
#
# USAGE
#   ./depth_structure.sh [--catalog CSV] [--start 2010-01-01] [--end 2024-12-31]
#                        [--velmodel kim1983] [--no-exec]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fail(){ echo "✗ $*" >&2; exit 1; }
ok(){ echo "  ✓ $*"; }
hdr(){ echo; echo "▸ $*"; }
usage(){ sed -n '2,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
[[ "${1:-}" == "-h" || "${1:-}" == "--help" ]] && usage 0

CATALOG="/home/msseo/works/07.SeismoStats/catalog/kma_entire_catalog_260316.csv"
PASS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --catalog) CATALOG="$2"; PASS+=(--catalog "$2"); shift 2 ;;
        --start|--end|--velmodel|--out) PASS+=("$1" "$2"); shift 2 ;;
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
ok "results: $HERE/runs/kma_batch/results_final.csv"
[[ -f "$CATALOG" ]] || fail "catalog not found: $CATALOG"
ok "catalog: $CATALOG"
"$PY" -c "import pygmt, pandas, numpy, nbformat, matplotlib, obspy" 2>/dev/null \
    || fail "missing deps in $PY (need pygmt, pandas, numpy, nbformat, matplotlib, obspy)"
ok "pygmt + matplotlib + nbformat importable"

hdr "building + executing notebook (log: $HERE/depth_structure.log)"
cd "$HERE"
PYTHONPATH="$HERE:${PYTHONPATH:-}" \
    "$PY" -u -m kma_absolute_location.build_depth_sections_nb "${PASS[@]}" \
    2>&1 | tee "$HERE/depth_structure.log"

hdr "done — open:"
echo "  jupyter lab $HERE/notebooks/06_depth_structure.ipynb"
