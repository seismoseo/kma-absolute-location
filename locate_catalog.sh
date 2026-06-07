#!/usr/bin/env bash
# locate_catalog.sh — Phase B: absolute relocation of a whole KMA catalog (HYPOINVERSE + HypoSVI).
#
#   Per-event: STP download -> PhaseNet+ pick -> HYPOINVERSE + HypoSVI (GPU). One row per event in
#   results.csv. No relative relocation; no station gate (filter poorly-located events a posteriori).
#
# USAGE
#   ./locate_catalog.sh CATALOG [--start 2010-01-01] [--end 2024-12-31] [--velmodel kim1983]
#                       [--output-root DIR] [--radius-km 100] [--from-index K] [--limit N]
#                       [--events ID,ID]
#
# EXAMPLE (full 2010-2024 run; chunk across processes via --from-index/--limit for throughput)
#   ./locate_catalog.sh /home/msseo/works/07.SeismoStats/catalog/kma_entire_catalog_260316.csv \
#       --start 2010-01-01 --end 2024-12-31 --velmodel kim1983
#
# Resumable: results.csv records every terminal event, so re-running (or running disjoint
# --from-index ranges in parallel) never repeats work. Runs in the FOREGROUND under the pq-gpu env.
# Depends on a PocketQuake checkout (POCKETQUAKE_DIR; see .env / .env.example).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

fail(){ echo "✗ $*" >&2; exit 1; }
ok(){ echo "  ✓ $*"; }
hdr(){ echo; echo "▸ $*"; }
usage(){ sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
[[ $# -lt 1 || "${1:-}" == "-h" || "${1:-}" == "--help" ]] && usage 0
CATALOG="$1"; shift
VELMODEL="kim1983"; PASS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --velmodel) VELMODEL="$2"; PASS+=(--velmodel "$2"); shift 2 ;;
        --start|--end|--output-root|--radius-km|--box-deg|--from-index|--limit|--events)
            PASS+=("$1" "$2"); shift 2 ;;
        -h|--help) usage 0 ;;
        *) fail "unknown option: $1" ;;
    esac
done

hdr "preflight"
[[ -f "$HERE/.env" ]] && { set -a; . "$HERE/.env"; set +a; }
POCKETQUAKE_DIR="${POCKETQUAKE_DIR:-/home/msseo/works/15.PocketQuake}"
[[ -d "$POCKETQUAKE_DIR" ]] || fail "POCKETQUAKE_DIR not found: $POCKETQUAKE_DIR (set it in $HERE/.env)"
EQDIR="$POCKETQUAKE_DIR/external/korea-cluster-relocation"
[[ -d "$EQDIR" ]] || fail "korea-cluster-relocation missing under $POCKETQUAKE_DIR"
ok "PocketQuake: $POCKETQUAKE_DIR"
[[ -f "$POCKETQUAKE_DIR/.env" ]] && { set -a; . "$POCKETQUAKE_DIR/.env"; set +a; }
PY="${POCKETQUAKE_PYTHON:-/home/msseo/miniforge3/envs/pq-gpu/bin/python}"
[[ -x "$PY" ]] || PY="$(command -v python3 || command -v python)"

[[ -f "$CATALOG" ]] || fail "catalog not found: $CATALOG"
ok "catalog: $CATALOG"
[[ -n "${STP_USER:-}" && -n "${STP_PASS:-}" ]] || fail "STP_USER/STP_PASS missing (in $POCKETQUAKE_DIR/.env)"
ok "STP credentials loaded ($STP_USER)"
[[ -n "${EQNET_DIR:-}" && -d "${EQNET_DIR:-/x}" ]] || fail "EQNET_DIR unset/missing (PhaseNet+ picker)"
ok "EQNet (PhaseNet+): $EQNET_DIR"
BUNDLED_META="$EQDIR/pipeline/velocity_models/eikonet_${VELMODEL}/${VELMODEL}_p/eikonet_meta.json"
[[ -f "$BUNDLED_META" ]] || fail "no bundled EikoNet for '$VELMODEL' — fetch: (cd $EQDIR && $PY -m pipeline.core.fetch_eikonet --velmodel $VELMODEL)"
ok "HypoSVI EikoNet ($VELMODEL): bundled weights present"
PYTHONPATH="${EIKONET_DIR:-}:${HYPOSVI_DIR:-}:${PYTHONPATH:-}" "$PY" -c "import EikoNet.model, HypoSVI.location" 2>/dev/null \
    || fail "HypoSVI/EikoNet clones not importable — set EIKONET_DIR and HYPOSVI_DIR in $POCKETQUAKE_DIR/.env"
ok "HypoSVI + EikoNet code importable"
ok "python: $PY"

hdr "launching Phase B (foreground; log: $HERE/kma_batch.log)"
cd "$HERE"
PYTHONPATH="$HERE:$POCKETQUAKE_DIR:$EQDIR:${EIKONET_DIR:-}:${HYPOSVI_DIR:-}:${PYTHONPATH:-}" \
    "$PY" -u -m kma_absolute_location.catalog_batch "$CATALOG" "${PASS[@]}" \
    2>&1 | tee -a "$HERE/kma_batch.log"
