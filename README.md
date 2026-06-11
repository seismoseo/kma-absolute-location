# kma_absolute_location

Re-determine **absolute** hypocentres for KMA-catalogue earthquakes by independently re-picking and
re-locating each event with two absolute locators — **HYPOINVERSE** (Fortran `hyp1.40`) and
**HypoSVI** (Python + EikoNet, GPU) — and comparing both against the KMA catalogue. Absolute
location only; no relative/HypoDD relocation.

This is a thin project layered on **[PocketQuake](../15.PocketQuake)**: it reuses PocketQuake's STP
waveform download + orchestration and the bundled `korea-cluster-relocation` pipeline (PhaseNet+
picking, HYPOINVERSE, HypoSVI). It does not vendor them — set `POCKETQUAKE_DIR` and they are put on
`sys.path` at import time.

## Two commands

| phase | command | what it does |
|---|---|---|
| **A — methods test** | `./locate_compare.sh CATALOG SLUG` | one cluster: STP→PhaseNet+→HYPOINVERSE+HypoSVI on the same picks; builds `notebooks/04_loc_compare_<slug>.ipynb` (3-way comparison with 95% covariance ellipses) |
| **B — full catalogue** | `./locate_catalog.sh CATALOG --start 2010-01-01 --end 2024-12-31` | every event: per-event STP→pick→locate; one row per event in `runs/kma_batch/results.csv` |
| **Summary** (after B) | `./summarize_catalog.sh` | builds `notebooks/05_kma_catalog_summary.ipynb` — 5 figures (depth maps for all / well-determined events, depth histograms, yearly counts, exact-size oriented 95% error ellipses) from the results + on-disk covariance |
| **Depth structure** (after B) | `./depth_structure.sh` | builds `notebooks/06_depth_structure.ipynb` — depth-binned event maps (6 bins × KMA/HINV/SVI) and ±0.25° depth cross-sections along 0.5° lat/lon lines with 95% depth error bars |

## Setup

1. A working **PocketQuake** checkout (with its `korea-cluster-relocation` submodule and the `pq-gpu`
   conda env). Its `.env` must hold `STP_USER`/`STP_PASS`/`STP_PERL_SCRIPT`, `EQNET_DIR`,
   `EIKONET_DIR`, `HYPOSVI_DIR`, and `POCKETQUAKE_PYTHON`.
2. In this project: `cp .env.example .env` and set `POCKETQUAKE_DIR` to that checkout. (Credentials
   and tool paths are read from PocketQuake's own `.env` — not duplicated here.)
3. `hyp1.40` on PATH; bundled EikoNet weights for the velocity model
   (`$POCKETQUAKE_DIR/external/korea-cluster-relocation/pipeline/velocity_models/eikonet_<vm>/`).

## Quick start

```bash
cp .env.example .env          # set POCKETQUAKE_DIR

# Phase A — Gwangyang methods test (GPU HypoSVI)
./locate_compare.sh \
    /home/msseo/works/10.Earthquake_cycle_project/Gwangyang_sequence/event_catalog/event_catalog.csv \
    gwangyang_stp --velmodel kim1983
# -> jupyter lab notebooks/04_loc_compare_gwangyang_stp.ipynb

# Phase B — full catalogue 2010-2024 (foreground; chunk with --from-index/--limit for throughput)
./locate_catalog.sh /home/msseo/works/07.SeismoStats/catalog/kma_entire_catalog_260316.csv \
    --start 2010-01-01 --end 2024-12-31 --velmodel kim1983
# -> runs/kma_batch/results.csv  (resumable)
```

## Notes

- **KMA catalogue time is KST** — the loader converts to UTC (`origin = time − 9 h`) and keys events
  by UTC `event_id`.
- **Missing depth → 10 km** trial depth (some events have no published depth — very shallow or
  unreliable); the locators re-determine depth, and the count of defaulted events is logged.
- **No station gate**: every event the solvers can attempt is located; filter poorly-located events
  *a posteriori* on `results.csv` (e.g. `hinv_rms`, `hinv_erh`, `hinv_gap`, `status=="located"`).
- **Uncertainties** are compared at 95%: HYPOINVERSE from the `.prt` covariance (its ERH/ERZ are
  1-σ → ×2.448 for the 95% joint ellipse), HypoSVI from its SVGD posterior covariance. Both drawn as
  oriented ellipses in every plane.
- HypoSVI runs on GPU (`pq-gpu`, cu128/Blackwell sm_120); it is stochastic (~100–200 m run-to-run).

See [docs/absolute_relocation.md](docs/absolute_relocation.md) for the full procedure.

## Layout

```
kma_absolute_location/
  __init__.py            # resolves POCKETQUAKE_DIR, puts pocketquake + eq-cycle pipeline on sys.path
  hyp_prt.py             # HYPOINVERSE .prt covariance parser + 95% error ellipse
  build_loc_compare_nb.py# 3-way (HYPOINVERSE/HypoSVI/KMA) comparison-notebook builder
  locate_compare.py      # Phase A driver (A1 download → A2 HYPOINVERSE → A3 HypoSVI → A4 notebook)
  catalog_batch.py       # Phase B per-event batch driver (KST-aware, resumable)
locate_compare.sh        # Phase A wrapper (preflight + PocketQuake .env)
locate_catalog.sh        # Phase B wrapper (foreground)
notebooks/               # generated comparison notebooks
runs/                    # per-event outputs + results.csv (gitignored)
docs/absolute_relocation.md
```

The HypoSVI throughput refactor + posterior-covariance export (`make_locator` / `locate_batch` /
`posterior_cov`) live upstream in `korea-cluster-relocation/pipeline/core/hyposvi_backend.py`.
