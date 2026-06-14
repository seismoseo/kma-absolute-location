# kma_absolute_location — Project Overview

## Goal

Re-determine **absolute** hypocentres (and their uncertainties) for KMA-catalogue earthquakes by
independently re-picking and re-locating each event with two absolute locators and comparing both
against the KMA operational catalogue:

- **HYPOINVERSE** — Fortran `hyp1.40`, formal least-squares.
- **HypoSVI** — Python + EikoNet (Stein variational inference), GPU; Bayesian posterior.

**Absolute location only — no relative/HypoDD relocation.** Scope: 2010–2024 (extendable).

This is a thin project **layered on [PocketQuake](../15.PocketQuake)**: it reuses PocketQuake's STP
waveform download + orchestration and the bundled `korea-cluster-relocation` pipeline (PhaseNet+
picking, HYPOINVERSE, HypoSVI). It does **not** vendor them — `kma_absolute_location/__init__.py`
resolves `POCKETQUAKE_DIR` and puts `pocketquake` + the eq-cycle `pipeline` on `sys.path`.

---

## Two commands (reproducible)

| phase | command | output |
|---|---|---|
| **A — methods test** (one cluster) | `./locate_compare.sh CATALOG SLUG [--velmodel kim1983]` | `notebooks/04_loc_compare_<slug>.ipynb` (3-way HYPOINVERSE/HypoSVI/KMA, 95% ellipses) |
| **B — full catalogue** (per-event) | `./locate_catalog.sh CATALOG --start 2010-01-01 --end 2024-12-31` | `runs/kma_batch/results.csv` (one row/event, resumable) |
| **Summary** (after B) | `./summarize_catalog.sh` | `notebooks/05_kma_catalog_summary.ipynb` (6 figs: depth maps all/well-determined, depth histograms, yearly counts, exact-size error ellipses, 95% horizontal+depth uncertainty histograms) |
| **Depth structure** (after B) | `./depth_structure.sh` | `notebooks/06_depth_structure.ipynb` (depth-binned maps 6 bins × KMA/HINV/SVI, and ±0.25° depth cross-sections along 0.5° lat/lon lines with 95% depth error bars) |
| **Area of interest** (after B) | `./area_of_interest.sh` (or `from kma_absolute_location.aoi import enlarge_aoi`) | `notebooks/07_area_of_interest.ipynb` — zoom into any lon/lat box: KMA/HINV/SVI epicentres with 95% horizontal ellipses (ERH) + depth sections with 95% depth bars (ERZ) |
| **HDBSCAN clusters** (after B) | `./cluster_seismicity.sh` (or `from kma_absolute_location.clustering import run_hdbscan`) | `notebooks/08_hdbscan_clusters.ipynb` — HDBSCAN on the HypoSVI catalogue (3-D UTM, pure EOM, weak-member trim); verifies the Gwangyang cluster (6, PASS). PCA fault geometry deferred to post-HypoDD |
| **Record section** (after B) | `./record_section.sh` (or `from kma_absolute_location.recordsection import plot_record_section`) | `notebooks/09_record_section.ipynb` — hypocentral-distance record section with existing P/S picks (SAC `a`/`t0`), loads existing files only; example on a shallow mining event |
| **Focal mechanisms** (after B) | `./focal_mechanisms.sh` (or `from kma_absolute_location.focal_mechanism import run_focal_mechanisms`) | `notebooks/10_focal_mechanisms.ipynb` — SKHASH double-couple inversion from PhaseNet+ polarities (+ SNR-gated S/P ratios) over all located events; selects A/B **+ a takeoff-gap-agnostic re-grade** (B-grade fit criteria incl. polarity misfit) + beachball map; caches `runs/kma_batch/focal_mechanisms.csv` |
| **Despiking test** (after B) | `./despike_test.sh` (or `from kma_absolute_location.despike import despike_trace`) | `notebooks/11_despike_test.ipynb` — despiker (prominence + band-limit gate) on the GKP1 glitch (event 20120810122513): waveform + PhaseNet+ probability traces/picks before vs after, identity on clean data, generality on real arrivals |
| **Deglitch scan** (after B) | `./deglitch_catalog.sh` | `notebooks/12_deglitch_catalog.ipynb` — scans every located event with the prominence + **band-limit gate** detector (transparent calibration: glitches vs near-field arrivals), isolates the **`pick_on_glitch` events (4: GKP1 + 3 CPR)** → `glitch_reprocess_targets.csv`; caches `glitch_scan.csv` |
| **Deglitch re-process** (after deglitch scan) | `./deglitch_reprocess.sh` `[--force]` (or `from kma_absolute_location.reprocess import relocate_targets, focal_before_after`) | `notebooks/13_deglitch_reprocess.ipynb` — for those events: despike → re-pick → re-locate (HINV + HypoSVI) → re-FM (SKHASH), **before vs after**, 3 figures/event; caches `runs/kma_batch/despike/{relocations,mech_before,mech_after}.csv` |

Both run under the **`pq-gpu`** conda env (called by absolute path — no `conda activate` needed) and
stop at the absolute-location stage; HypoSVI uses the GPU.

---

## File structure

```
kma_absolute_location/
  __init__.py            # resolves POCKETQUAKE_DIR -> puts pocketquake + eq-cycle pipeline on sys.path
  hyp_prt.py             # HYPOINVERSE .prt covariance parser + 95% error-ellipse helper
  build_loc_compare_nb.py# 3-way (HYPOINVERSE/HypoSVI/KMA) comparison-notebook builder
  locate_compare.py      # Phase A driver: A1 download -> A2 HYPOINVERSE -> A3 HypoSVI -> A4 notebook
  catalog_batch.py       # Phase B per-event batch driver (KST-aware, resumable, a-posteriori QC)
  build_summary_nb.py    # Summary-notebook builder (5 figs; harvests per-event .prt/.svicov covariance)
  build_depth_sections_nb.py # Depth-structure builder (binned maps grid + lat/lon cross-sections)
  aoi.py                 # enlarge_aoi(): reusable zoom-into-a-box tool (ERH ellipses + ERZ depth bars)
  build_aoi_nb.py        # Area-of-interest showcase-notebook builder
  clustering.py          # HDBSCAN tool (to_utm/get_xyz/run_hdbscan/get_fault_geometry/cluster_table), ported from Ridgecrest
  build_clusters_nb.py   # HDBSCAN clustering-notebook builder (+ Gwangyang verification)
  recordsection.py       # plot_record_section(event_id): hypocentral-distance record section + P/S picks (loads existing files)
  build_recordsection_nb.py # Record-section example-notebook builder
  focal_mechanism.py     # SKHASH driver: aggregate located events -> run_focal_mechanisms/select_mechanisms/plot_event_beachball
  build_focalmech_nb.py  # Focal-mechanism notebook builder (quality breakdown, shallow rescue, beachball map)
locate_compare.sh        # Phase A wrapper (preflight + PocketQuake .env)
locate_catalog.sh        # Phase B wrapper (FOREGROUND, tee log)
summarize_catalog.sh     # Summary wrapper (build + headless-execute 05_kma_catalog_summary.ipynb)
depth_structure.sh       # Depth-structure wrapper (build + headless-execute 06_depth_structure.ipynb)
area_of_interest.sh      # Area-of-interest wrapper (build + headless-execute 07_area_of_interest.ipynb)
cluster_seismicity.sh    # HDBSCAN wrapper (build + headless-execute 08_hdbscan_clusters.ipynb)
record_section.sh        # Record-section wrapper (build + headless-execute 09_record_section.ipynb)
focal_mechanisms.sh      # Focal-mechanism wrapper (SKHASH preflight; build + headless-execute 10_focal_mechanisms.ipynb)
notebooks/               # generated comparison + summary notebooks (committed as results); figs_summary/*.png
runs/                    # per-event trees + results.csv (gitignored)
docs/absolute_relocation.md
.env                     # POCKETQUAKE_DIR (gitignored; see .env.example)
```

The HypoSVI throughput refactor + posterior-covariance export (`make_locator`, `locate_batch`,
`set_region_box`, `posterior_cov`) live **upstream** in
`$POCKETQUAKE_DIR/external/korea-cluster-relocation/pipeline/core/hyposvi_backend.py` — committed
there, not in this project.

---

## How a location is determined

- **Picks** are read from SAC `a` (P) / `t0` (S) headers, written by PhaseNet+ — so BOTH locators
  use the SAME picks. HYPOINVERSE then down-weights/rejects far phases internally, so `hinv_num` may
  be a few less than `svi_num`.
- **HYPOINVERSE**: COP3 phase file + station file + a layered `.crh` model (kim1983/kim2011) →
  `<Region>.sum` (H71) + `<Region>.prt` (covariance). Parsed by `pipeline.core.sumio.read_sum`.
- **HypoSVI**: a pre-trained **EikoNet** travel-time network (one P + one S checkpoint per velocity
  model) + SVGD over 150 particles → a posterior cloud. Writes a HYPOINVERSE-format `.sum` plus a
  `<Region>.svicov.csv` posterior-covariance sidecar.

### Uncertainty conventions (so the two are comparable — both 95%)
- HYPOINVERSE `.sum` **ERH/ERZ are 1-σ** (~68%). The comparison uses the full **`.prt` covariance**
  and draws the **95% joint** ellipse (axes = `√χ²₂,₀.₉₅ = 2.448 × 1-σ`); depth = `1.96 × σ_z`.
  (Established in the Ulsan-fault `05_error_ellipses` study; parser = `hyp_prt.py`.)
- HypoSVI uncertainty = its stored **`Covariance`** (3×3, projected km — the matrix its ERH/ERZ
  derive from). Drawn as an oriented 95% joint ellipse in every plane.

---

## Key facts & gotchas (each was a real trap)

- **KMA catalogue `time` is KST, NOT UTC.** Verified: the catalogue lists the Gwangyang M2.2 at
  2021-08-28 07:03, whose true UTC origin (from the HYPOINVERSE solution) is 2021-08-27 22:03 — 9 h
  earlier. The loader converts `origin = KST − 9 h` and keys events by UTC `event_id`
  (`YYYYmmddHHMMSS`). Getting this wrong downloads a 9-h-wrong window for every event.
- **Missing depth → 10 km** trial depth. Many pre-2015 events have no published depth (genuinely
  very shallow, or KMA judged it too unreliable). `DEFAULT_DEPTH_KM = 10.0` in `catalog_batch.py`;
  count is logged at load (e.g. 905/12410 over 2010–2024). It is only a STARTING depth — both
  locators re-determine depth — but a wrong seed can bias under-constrained events.
- **HypoSVI posterior covariance for ellipses** = HypoSVI's stored `Covariance`, **NOT** `np.cov` of
  `SVGD_points`: after locating, HypoSVI re-projects the particles back to lon/lat **degrees** (mixed
  units with depth-km), so their sample covariance is meaningless. `posterior_cov()` reads
  `loc['Covariance']`.
- **HypoSVI is stochastic** (SVGD): ~100–200 m run-to-run, no fixed seed. For a bit-reproducible
  production catalogue, seed torch in `make_locator` (not yet done).
- **No station gate.** Every event the solvers can attempt is located (HYPOINVERSE `MIN=4` arrivals;
  HypoSVI ≥2 obs). Filter poorly-located events **a posteriori** on `results.csv`.
- A **HypoSVI failure must not discard the HYPOINVERSE result** — `catalog_batch` catches stage-2
  errors separately and degrades to `hinv_only` (fixed after the first production run exposed it).
- **`hyp1.40` must be on PATH** (it's a binary, not in the conda env): `/home/msseo/bin/hyp1.40`.
- **Focal mechanisms — SKHASH grades shallow events to D by `takeoff_gap`, not real quality.** The
  A/B/C/D gate is hardcoded in `SKHASH.py` (`takeoff_gap > 60° OR azimuthal_gap > 90° OR num_p_pol < 8
  → D`). Shallow events have all rays leaving at similar steep takeoff angles → large takeoff gap →
  forced D *even with perfect azimuthal coverage* — but D ALSO covers genuinely poorly-fit mechanisms,
  so a naive azimuth-only rescue admits bad ones. `select_mechanisms` therefore **re-grades**: keep
  **A/B**, plus events meeting SKHASH's own B-grade *fit* criteria (`prob_mech≥60`, plane-uncert ≤35°,
  **`polarity_misfit ≤20`** = the `mfrac` fit term, `sta_distribution_ratio≥40`) + `azimuthal_gap≤90`
  + `num_p_pol≥8`, relaxing **only** `takeoff_gap` (`ignore_takeoff_gap`). Crucial that `polarity_misfit`
  is in there: a very shallow event's grazing rays sample only the focal-sphere equator → high misfit
  (genuinely bad) AND high takeoff_gap — the misfit gate rejects it while keeping well-fit
  geometry-limited events. `max_pgap` (control-file, ≤90) *rejects* an event entirely — keep it at 90 so
  candidates are still inverted (graded D, present) and the re-grade can recover the well-fit ones.
- **Focal-mechanism gotchas:** `prob_mech` is a **percent** (0–100), not 0–1; SKHASH writes **one row
  per candidate** so multi-solution events repeat — `run_focal_mechanisms` keeps the max-`prob_mech`
  preferred row + an `n_solutions`/`mult_solution_flag`; `dang` (grid spacing, default 2° here) and
  `nmc` are SKHASH control-file params not exposed by PocketQuake's own driver; S/P ratios are SNR-
  gated (`sp_min_snr`, pre-P noise window); station coords come from the SAC headers (`stel` is metres,
  the unit SKHASH wants). The heavy run caches to `runs/kma_batch/focal_mechanisms.csv`.
- **Focal-mechanism MEMORY: cap SKHASH `num_cpus`.** SKHASH replicates its trial-mechanism grid in
  every `multiprocessing.Pool` worker, and `dang=2°` makes that grid ~16× the 5° default (~13.5 GB/
  process here). So peak RSS ≈ `num_cpus × 13.5 GB` — `num_cpus = nproc−2` (62) would need ~840 GB →
  OOM. `run_focal_mechanisms` caps `num_cpus = min(8, nproc−2)` (≈114 GB peak, measured; ~80 min for
  11.7k events). The separate I/O thread pool (`workers`, input building) is lightweight — keep it
  high. Lower `num_cpus` to ~4 (~60 GB) on a busy shared box.
- **Summary fig 5 covariance is HARVESTED from disk, never recomputed.** `build_summary_nb.py`
  reads each located event's existing `Ev<id>.prt` (HYPOINVERSE) and `Ev<id>.svicov.csv` (HypoSVI)
  under `runs/kma_batch/runs/<id>/…/kim1983/`, caches them to `runs/kma_batch/covariance_summary.csv`
  (~11.7k file parses, one-time slow), and draws oriented 95% ellipses. **No HypoSVI/STP re-run** —
  GPU stays idle. Ellipses are drawn at **exact true km scale** (PyGMT `style="E"`, azimuth =
  `90 − angle_CCW_from_East`, axes `2·semi_*`), so well-constrained events are sub-pixel by design.
- **Summary KMA depth excludes originally-blank events.** The 10-km-seeded events (`kma_dep`
  pile-up) are dropped from KMA depth histograms/colouring; re-derive the blank-depth set from the
  raw catalog with the same KST−9h `event_id` key (674/11,677 located over 2010–2024).
- **HDBSCAN clustering (`clustering.py`, ported from `12.Ridgecrest/scripts/06_clustering.py`):**
  `sklearn.cluster.HDBSCAN` (standalone `hdbscan` NOT installed) on **3-D UTM metres** (svi_lon/lat →
  EPSG:32652 easting/northing, depth×1000), no standardisation/time. Default `min_cluster_size=3,
  min_samples=3`, **pure EOM** (`cluster_selection_epsilon=0`). `min_cluster_size` sets only the
  *minimum* size — it never splits big clusters; but **pure EOM does fragment a large dense sequence**
  (Gyeongju 2016 → 363 sub-clusters), which is fine here (Gyeongju/Pohang are well-studied, not the
  focus). Raise `EPSILON_KM` (≈1 km → Gyeongju 98% in one cluster) only if a large sequence matters.
  Gwangyang is **6 events** in 2010–2024, so `min_cluster_size ≤ 6` to extract it — it lands cleanly
  in one cluster (PASS), the nearby 2012 shallow event in a separate cluster (depth dimension works).
- **A lone far point can ride along as a weak cluster member.** HDBSCAN never splits a *single*
  detaching point into its own cluster (a singleton < `min_cluster_size` isn't a cluster), so it stays
  attached with a low **membership probability** (`HDBSCAN.probabilities_`). Trim it via `min_prob`
  (default 0.10 in the notebook): e.g. a far 2023 event sat in the Gwangyang cluster at prob 0.05
  (vs 0.38–1.0 for the real 6) → `min_prob` moves it to noise, giving the tight 6.
- **PCA fault geometry (`get_fault_geometry`) is NOT used on the absolute catalogue** — a fitted plane
  is only meaningful after a relative/HypoDD relocation. The function is kept for that later use;
  `cluster_table` reports size/centroid/depth/mag/time only.
- **PyGMT `cmap="categorical"` renders black** for `fill=<int labels>` in this GMT build — for a
  few-cluster zoom, plot each cluster with an explicit `fill=` colour instead (see the Gwangyang zoom).
- **Depth error bars: HypoSVI `svi_erz` is NOT σ_z — use `1.96·√(svi cov_zz)`.** Verified empirically:
  `hinv_erz ≈ √(prt cov_zz) = σ_z` (so HINV depth-95 = `1.96·hinv_erz`), but `svi_erz ≈ 1.64·σ_z`
  (a different KDE half-width). The depth-structure notebook harvests `svi cov_zz` from the
  `.svicov.csv` sidecars (cache `runs/kma_batch/svi_depth_sigma.csv`) and uses `1.96·√cov_zz` — the
  same convention as the comparison/summary notebooks. KMA has no depth uncertainty.
- **PyGMT map frame must match the map — lay maps out with `shift_origin`, NOT `fig.subplot`.**
  A subplot cell forces a height that rarely equals GMT's own `-JM` map height, so the basemap frame
  is drawn at the cell while the coast/data fill the (shorter) projection → a white band inside the
  frame. The summary draws three side-by-side maps with `fig.shift_origin(xshift=…)` (each its own
  natural height ⇒ frame == map), in order `(0,2,1)` so the centre panel stays current and
  `colorbar(position="JBC…")` centres under the whole row. All event circles use ONE fixed size
  (`CIRC`, no magnitude scaling) across every map; every `fig.show()` uses `width=3000`.

---

## results.csv schema (Phase B)

`event_id, status, kma_{lat,lon,dep,mag}, hinv_{lat,lon,dep,erh,erz,rms,gap,num,qual},
svi_{...}, dH_hinv_kma_km, dZ_hinv_kma_km, dH_hinv_svi_km, dZ_hinv_svi_km`

`status`: `located` (both) · `hinv_only` · `svi_only` · `no_location` · `no_stations`
(North-Korea/offshore, no stn within radius — benign) · `stage1_error` · `error`. All terminal
(skipped on resume).

**A-posteriori quality filter** (do this on results.csv, not up front):
```python
good = df[(df.status=="located") & (df.hinv_num>=6) & (df.hinv_gap<=180)
          & (df.hinv_rms<=0.5) & (df.hinv_erh<=2.0)]
```

---

## Throughput / resume

- STP download dominates wall-clock: ~**13 s/event** ⇒ full 2010–2024 (~12,400 events) ≈ **1.5–2 days**
  single-stream. The EikoNet loads **once** (shared `make_locator`); the STP roster is fetched once.
- **Resumable**: `results.csv` records every terminal event; re-run the same command to continue.
  **Chunk across processes** over disjoint ranges to speed up (watch STP concurrency limits):
  `./locate_catalog.sh CATALOG --from-index 0 --limit 4000 &` (+ 4000/8000/...). All share one
  results.csv.
- Re-run specific events with `--events <UTC_id,...>` (downloads are cached, so re-runs are fast).

---

## Configuration / environment

- **`.env`** (this project): `POCKETQUAKE_DIR=/home/msseo/works/15.PocketQuake`.
- Credentials + tool paths come from **PocketQuake's own `.env`** (sourced by the wrappers):
  `STP_USER/STP_PASS/STP_PERL_SCRIPT`, `EQNET_DIR` (PhaseNet+), `EIKONET_DIR`, `HYPOSVI_DIR`,
  `POCKETQUAKE_PYTHON` (the `pq-gpu` interpreter).
- Velocity models with bundled EikoNet weights: **kim1983** (default), **kim2011**.

---

## Status

- [x] Phase A (locate_compare) — verified on Gwangyang (6 events): HINV↔HypoSVI agree ~150 m / ~650 m;
      both within ~0.7–1.4 km of KMA; GPU `cuda:0`; comparison notebook with oriented 95% ellipses.
- [x] Phase B (catalog_batch) — verified per-event; KST + 10 km-depth handling; resumable; `hinv_only`
      degrade on HypoSVI failure.
- [x] Split into this standalone repo (depends on PocketQuake); initial commit.
- [x] **Full 2010–2024 production run COMPLETE** — 12,410 events (`runs/kma_batch/results.csv`):
      located 11,677 · no_stations 525 · no_location 110 · svi_only 57 · hinv_only 41 · error 0.
      HINV↔HypoSVI agree 0.26 km / 0.42 km (median horiz/depth); both ~0.92 km from KMA.
      A-posteriori well-constrained (num≥6, gap≤180, rms≤0.5, erh≤2.0): 8,930/11,677 (76%).
      Deliverables: `results_final.csv` (deduped, all), `results_good.csv` (well-constrained subset).
- [x] Recovered the 153 pre-fix blank `error` rows (re-run with `--events`, cached downloads):
      they resolved to no_stations 102 / no_location 35 / hinv_only 8 / svi_only 4 / located 4 —
      the old code had mislabeled benign no-station/no-pick events as `error`. **0 errors remain.**
- [ ] (optional) fixed torch seed for bit-reproducibility; extend period beyond 2024.
