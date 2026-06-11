#!/usr/bin/env bash
# summarize_catalog.sh — build + execute the results-summary notebook for the KMA absolute relocation.
#
#   Reads the completed Phase B results (runs/kma_batch/results_final.csv + results_good.csv) and the
#   per-event covariance on disk, and builds notebooks/05_kma_catalog_summary.ipynb (5 figures:
#   depth maps for all / well-determined events, depth histograms, yearly counts, exact-size error
#   ellipses). Spatial maps use PyGMT; statistics use matplotlib. Runs headless under the pq-gpu env.
#
# USAGE
#   ./summarize_catalog.sh [--catalog CSV] [--start 2010-01-01] [--end 2024-12-31]
#                          [--velmodel kim1983] [--no-exec]
#
# EXAMPLE
#   ./summarize_catalog.sh
#   ./summarize_catalog.sh --catalog /home/msseo/works/07.SeismoStats/catalog/kma_entire_catalog_260316.csv
#
# Depends on a PocketQuake checkout only for the pq-gpu interpreter (POCKETQUAKE_PYTHON); see .env.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

fail(){ echo "✗ $*" >&2; exit 1; }
ok(){ echo "  ✓ $*"; }
hdr(){ echo; echo "▸ $*"; }
usage(){ sed -n '2,18p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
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
[[ -f "$CATALOG" ]] || fail "catalog not found: $CATALOG (needed for blank-depth detection)"
ok "catalog: $CATALOG"
"$PY" -c "import pygmt, pandas, numpy, nbformat, matplotlib" 2>/dev/null \
    || fail "missing deps in $PY (need pygmt, pandas, numpy, nbformat, matplotlib)"
ok "pygmt + matplotlib + nbformat importable"
command -v jupyter >/dev/null 2>&1 || "$PY" -c "import jupyter_core" 2>/dev/null \
    || fail "jupyter not available for headless execution"
ok "jupyter available"

hdr "building + executing notebook (log: $HERE/summary.log)"
cd "$HERE"
PYTHONPATH="$HERE:${PYTHONPATH:-}" \
    "$PY" -u -m kma_absolute_location.build_summary_nb "${PASS[@]}" \
    2>&1 | tee "$HERE/summary.log"

hdr "done — open:"
echo "  jupyter lab $HERE/notebooks/05_kma_catalog_summary.ipynb"
