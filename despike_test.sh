#!/usr/bin/env bash
# despike_test.sh — build + execute the despiking / PhaseNet+ re-pick test notebook.
#
#   For event 20120810122513, station GKP1: shows the instrumental glitch (~0.4 s, 12-Mcount spike
#   ~0.7 s before the real P), removes it with the coda-prominence despiker
#   (kma_absolute_location.despike), and re-runs PhaseNet+ on raw vs despiked to show the P pick move
#   onto the real arrival (later, higher-prob, polarity flipped, amplitude corrected ~400x). Also
#   validates the despiker is a no-op on clean traces. Builds notebooks/11_despike_test.ipynb.
#
#   PhaseNet+ runs on CPU (reproducible). Needs EQNET_DIR / EQNET_WEIGHTS (from PocketQuake .env).
#
# USAGE
#   ./despike_test.sh [--no-exec]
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
[[ -n "${EQNET_DIR:-}" && -d "$EQNET_DIR" ]] \
    || fail "EQNET_DIR not set/found — PhaseNet+ re-picking needs the EQNet checkout (PocketQuake .env)"
ok "EQNET_DIR: $EQNET_DIR"
[[ -d "$HERE/runs/kma_batch/runs/20120810122513/waveforms_100km" ]] \
    || fail "test-event waveforms not found (runs/kma_batch/runs/20120810122513/...)"
ok "test-event waveforms present"
"$PY" -c "import obspy, scipy, numpy, pandas, matplotlib, nbformat, torch" 2>/dev/null \
    || fail "missing deps in $PY (need obspy, scipy, numpy, pandas, matplotlib, nbformat, torch)"
ok "deps importable (incl. torch for PhaseNet+)"

hdr "building + executing notebook (log: $HERE/despike_test.log)"
cd "$HERE"
PYTHONPATH="$HERE:${PYTHONPATH:-}" EQNET_DIR="${EQNET_DIR:-}" EQNET_WEIGHTS="${EQNET_WEIGHTS:-}" \
    "$PY" -u -m kma_absolute_location.build_despike_test_nb "${PASS[@]}" \
    2>&1 | tee "$HERE/despike_test.log"

hdr "done — open:"
echo "  jupyter lab $HERE/notebooks/11_despike_test.ipynb"
