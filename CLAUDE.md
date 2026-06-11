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
locate_compare.sh        # Phase A wrapper (preflight + PocketQuake .env)
locate_catalog.sh        # Phase B wrapper (FOREGROUND, tee log)
summarize_catalog.sh     # Summary wrapper (build + headless-execute 05_kma_catalog_summary.ipynb)
depth_structure.sh       # Depth-structure wrapper (build + headless-execute 06_depth_structure.ipynb)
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
- **Summary fig 5 covariance is HARVESTED from disk, never recomputed.** `build_summary_nb.py`
  reads each located event's existing `Ev<id>.prt` (HYPOINVERSE) and `Ev<id>.svicov.csv` (HypoSVI)
  under `runs/kma_batch/runs/<id>/…/kim1983/`, caches them to `runs/kma_batch/covariance_summary.csv`
  (~11.7k file parses, one-time slow), and draws oriented 95% ellipses. **No HypoSVI/STP re-run** —
  GPU stays idle. Ellipses are drawn at **exact true km scale** (PyGMT `style="E"`, azimuth =
  `90 − angle_CCW_from_East`, axes `2·semi_*`), so well-constrained events are sub-pixel by design.
- **Summary KMA depth excludes originally-blank events.** The 10-km-seeded events (`kma_dep`
  pile-up) are dropped from KMA depth histograms/colouring; re-derive the blank-depth set from the
  raw catalog with the same KST−9h `event_id` key (674/11,677 located over 2010–2024).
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
