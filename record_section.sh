#!/usr/bin/env bash
# record_section.sh — build + execute the record-section example notebook.
#
#   Showcases kma_absolute_location.recordsection.plot_record_section: a hypocentral-distance-sorted
#   waveform record section with the existing P/S picks (loads existing files; no re-picking), shown
#   for a shallow mining-induced event. Builds notebooks/09_record_section.ipynb (headless, pq-gpu).
#
# USAGE
#   ./record_section.sh [--no-exec]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fail(){ echo "✗ $*" >&2; exit 1; }
ok(){ echo "  ✓ $*"; }
hdr(){ echo; echo "▸ $*"; }
usage(){ sed -n '2,10p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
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
"$PY" -c "import obspy, pandas, numpy, matplotlib, nbformat" 2>/dev/null \
    || fail "missing deps in $PY (need obspy, pandas, numpy, matplotlib, nbformat)"
ok "obspy + matplotlib + nbformat importable"

hdr "building + executing notebook (log: $HERE/record_section.log)"
cd "$HERE"
PYTHONPATH="$HERE:${PYTHONPATH:-}" \
    "$PY" -u -m kma_absolute_location.build_recordsection_nb "${PASS[@]}" \
    2>&1 | tee "$HERE/record_section.log"

hdr "done — open:"
echo "  jupyter lab $HERE/notebooks/09_record_section.ipynb"
