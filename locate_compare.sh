#!/usr/bin/env bash
# locate_compare.sh — Phase A: absolute-location methods test on ONE cluster.
#
#   HYPOINVERSE vs HypoSVI vs KMA, both locators on the SAME PhaseNet+ picks, stopping at
#   the absolute-location stage (no HypoDD relocation). Builds notebooks/04_loc_compare_<slug>.ipynb.
#
# USAGE
#   ./locate_compare.sh CATALOG SLUG [--velmodel kim1983] [--picker phasenet_plus]
#                       [--epi LAT,LON] [--bounds LAT0,LAT1,LON0,LON1]
#                       [--skip-download] [--stage A1|A2|A3|A4|all] [--no-exec]
#
# EXAMPLE (Gwangyang methods test, GPU HypoSVI)
#   ./locate_compare.sh \
#       /home/msseo/works/10.Earthquake_cycle_project/Gwangyang_sequence/event_catalog/event_catalog.csv \
#       gwangyang_stp --velmodel kim1983
#
# Depends on a PocketQuake checkout (POCKETQUAKE_DIR; see .env / .env.example). STP credentials,
# EQNET_DIR, EIKONET_DIR, HYPOSVI_DIR are read from PocketQuake's own .env. HypoSVI runs on the GPU.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

fail(){ echo "✗ $*" >&2; exit 1; }
ok(){ echo "  ✓ $*"; }
hdr(){ echo; echo "▸ $*"; }
usage(){ sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
[[ $# -lt 2 || "${1:-}" == "-h" || "${1:-}" == "--help" ]] && usage 0
CATALOG="$1"; SLUG="$2"; shift 2
VELMODEL="kim1983"; PICKER="phasenet_plus"; PASSTHRU=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --velmodel) VELMODEL="$2"; PASSTHRU+=(--velmodel "$2"); shift 2 ;;
        --picker)   PICKER="$2";   PASSTHRU+=(--picker "$2");   shift 2 ;;
        --epi|--bounds|--stage) PASSTHRU+=("$1" "$2"); shift 2 ;;
        --skip-download|--no-exec) PASSTHRU+=("$1"); shift ;;
        -h|--help) usage 0 ;;
        *) fail "unknown option: $1" ;;
    esac
done

hdr "preflight"
# resolve PocketQuake (project .env may set POCKETQUAKE_DIR)
[[ -f "$HERE/.env" ]] && { set -a; . "$HERE/.env"; set +a; }
POCKETQUAKE_DIR="${POCKETQUAKE_DIR:-/home/msseo/works/15.PocketQuake}"
[[ -d "$POCKETQUAKE_DIR" ]] || fail "POCKETQUAKE_DIR not found: $POCKETQUAKE_DIR (set it in $HERE/.env)"
EQDIR="$POCKETQUAKE_DIR/external/korea-cluster-relocation"
[[ -d "$EQDIR" ]] || fail "korea-cluster-relocation missing under $POCKETQUAKE_DIR"
ok "PocketQuake: $POCKETQUAKE_DIR"
# credentials + tool paths come from PocketQuake's own .env
[[ -f "$POCKETQUAKE_DIR/.env" ]] && { set -a; . "$POCKETQUAKE_DIR/.env"; set +a; }
PY="${POCKETQUAKE_PYTHON:-/home/msseo/miniforge3/envs/pq-gpu/bin/python}"
[[ -x "$PY" ]] || PY="$(command -v python3 || command -v python)"

[[ -f "$CATALOG" ]] || fail "catalog not found: $CATALOG"
hdrline=$(head -1 "$CATALOG")
for c in Year Month Day Hour Minute Second Latitude Longitude Magnitude Depth; do
    [[ "$hdrline" == *"$c"* ]] || fail "catalog header missing '$c'"
done
ok "catalog: $CATALOG"
for c in gwangyang kimcheon jangsung gyeongju changnyeong chungju sangju; do
    [[ "$SLUG" == "$c" ]] && fail "slug '$SLUG' collides with an existing PocketQuake cluster"
done
ok "slug: $SLUG"
[[ -n "${STP_USER:-}" && -n "${STP_PASS:-}" ]] || fail "STP_USER/STP_PASS missing (in $POCKETQUAKE_DIR/.env)"
ok "STP credentials loaded ($STP_USER)"
if [[ "$PICKER" == "phasenet_plus" ]]; then
    [[ -n "${EQNET_DIR:-}" && -d "${EQNET_DIR:-/x}" ]] || fail "EQNET_DIR unset/missing (needed for --picker phasenet_plus)"
    ok "EQNet (PhaseNet+): $EQNET_DIR"
fi
BUNDLED_META="$EQDIR/pipeline/velocity_models/eikonet_${VELMODEL}/${VELMODEL}_p/eikonet_meta.json"
[[ -f "$BUNDLED_META" ]] || fail "no bundled EikoNet for '$VELMODEL' — fetch: (cd $EQDIR && $PY -m pipeline.core.fetch_eikonet --velmodel $VELMODEL)"
ok "HypoSVI EikoNet ($VELMODEL): bundled weights present"
PYTHONPATH="${EIKONET_DIR:-}:${HYPOSVI_DIR:-}:${PYTHONPATH:-}" "$PY" -c "import EikoNet.model, HypoSVI.location" 2>/dev/null \
    || fail "HypoSVI/EikoNet clones not importable — set EIKONET_DIR and HYPOSVI_DIR in $POCKETQUAKE_DIR/.env"
ok "HypoSVI + EikoNet code importable"
ok "python: $PY"
"$PY" -c "import torch; print('  ✓ GPU usable:', torch.cuda.is_available() and (torch.zeros(4, device='cuda:0')+1).sum().item()==4.0)" 2>/dev/null \
    || echo "  · note: GPU smoke check skipped (HypoSVI auto-falls back to CPU)"

hdr "launching Phase A (log: $HERE/${SLUG}_loc_compare.log)"
cd "$HERE"
PYTHONPATH="$HERE:$POCKETQUAKE_DIR:$EQDIR:${EIKONET_DIR:-}:${HYPOSVI_DIR:-}:${PYTHONPATH:-}" \
    "$PY" -u -m kma_absolute_location.locate_compare "$CATALOG" "$SLUG" "${PASSTHRU[@]}" \
    2>&1 | tee "$HERE/${SLUG}_loc_compare.log"

hdr "done — open:"
echo "  jupyter lab $HERE/notebooks/04_loc_compare_${SLUG}.ipynb"
