#!/usr/bin/env bash
# cluster_seismicity.sh — build + execute the HDBSCAN clustering notebook.
#
#   Clusters the re-determined HypoSVI catalogue (3-D UTM metres, sklearn HDBSCAN, pure EOM) and
#   verifies the Gwangyang sequence is extracted. Builds notebooks/08_hdbscan_clusters.ipynb.
#   Runs headless under the pq-gpu env. Tune MIN_CLUSTER/MIN_SAMPLES/EPSILON_KM at the notebook top.
#
# USAGE
#   ./cluster_seismicity.sh [--no-exec]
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
"$PY" -c "import sklearn.cluster, pyproj, pygmt, pandas, numpy, nbformat, matplotlib; assert hasattr(sklearn.cluster,'HDBSCAN')" 2>/dev/null \
    || fail "missing deps in $PY (need sklearn>=1.3 HDBSCAN, pyproj, pygmt, matplotlib, nbformat)"
ok "sklearn HDBSCAN + pyproj + pygmt importable"

hdr "building + executing notebook (log: $HERE/cluster_seismicity.log)"
cd "$HERE"
PYTHONPATH="$HERE:${PYTHONPATH:-}" \
    "$PY" -u -m kma_absolute_location.build_clusters_nb "${PASS[@]}" \
    2>&1 | tee "$HERE/cluster_seismicity.log"

hdr "done — open:"
echo "  jupyter lab $HERE/notebooks/08_hdbscan_clusters.ipynb"
