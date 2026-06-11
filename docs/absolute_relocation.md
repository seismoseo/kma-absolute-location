# Absolute relocation of KMA events — HYPOINVERSE vs HypoSVI (vs KMA)

Re-determine **absolute** hypocentres (and their uncertainties) for KMA-catalogue events by
independently re-picking and re-locating each event with two absolute locators — **HYPOINVERSE**
(Fortran `hyp1.40`) and **HypoSVI** (Python + EikoNet, GPU) — and comparing both against the KMA
catalogue. This is *absolute location only* — no relative/HypoDD relocation.

The whole workflow is two committed, reproducible commands:

| phase | command | what it does |
|---|---|---|
| **A — methods test** | `./locate_compare.sh CATALOG SLUG` | one cluster, STP→PhaseNet+→HYPOINVERSE+HypoSVI, builds a 3-way comparison notebook |
| **B — full catalogue** | `./locate_catalog.sh CATALOG` | every event 2010–2024, per-event STP→pick→locate, one row per event in `results.csv` |

Both reuse the PocketQuake pipeline stages and stop at the absolute-location stage; HypoSVI runs
on the GPU. Reproducible from this doc alone given the prerequisites below.

## Prerequisites (one-time)

1. **Conda env with GPU PyTorch** — the `pq-gpu` env (cu128, builds for Blackwell sm_120):
   ```
   export POCKETQUAKE_PYTHON=/home/msseo/miniforge3/envs/pq-gpu/bin/python
   $POCKETQUAKE_PYTHON -c "import torch; print(torch.cuda.is_available())"   # -> True
   ```
   The wrappers default `POCKETQUAKE_PYTHON` to this env. HypoSVI auto-detects the GPU
   (`hyposvi_device="auto"`); it falls back to CPU with a one-line note if CUDA is unusable.
2. **`.env`** (repo root) with, at minimum:
   `STP_USER`, `STP_PASS`, `STP_PERL_SCRIPT` (waveform download);
   `EQNET_DIR` (PhaseNet+ picker); `EIKONET_DIR`, `HYPOSVI_DIR` (HypoSVI/EikoNet clones).
3. **Binaries on PATH**: `hyp1.40` (HYPOINVERSE). (ncsn2pha/ph2dt/hypoDD are only needed for the
   relative-relocation path, which this workflow does not use.)
4. **Bundled EikoNet weights** for the velocity model (kim1983 and kim2011 ship in the repo):
   `external/korea-cluster-relocation/pipeline/velocity_models/eikonet_<vm>/`. If missing:
   `(cd external/korea-cluster-relocation && $POCKETQUAKE_PYTHON -m pipeline.core.fetch_eikonet --velmodel kim1983)`.

## Phase A — methods test (one cluster)

```
./locate_compare.sh \
    /home/msseo/works/10.Earthquake_cycle_project/Gwangyang_sequence/event_catalog/event_catalog.csv \
    gwangyang_stp --velmodel kim1983
```
Catalog header must be KST `Year,Month,Day,Hour,Minute,Second,Latitude,Longitude,Magnitude,Depth`.
The slug must not collide with an existing cluster. Steps (each independently invocable via
`--stage A1|A2|A3|A4`):

- **A1** scaffold + STP-download waveforms (`orchestrate ... --skip-pipeline`).
- **A2** gather → PhaseNet+ pick → HYPOINVERSE, stopping at the `hypoinverse` stage →
  `runs/<slug>/1.HypoInv/<vm>/<Region>.sum`.
- **A3** HypoSVI on the SAME picks (symlinked waveforms) → `runs/<slug>/hyposvi_run/1.HypoInv/<vm>/<Region>.sum`
  plus a `<Region>.svicov.csv` posterior-covariance sidecar.
- **A4** build + execute `notebooks/04_loc_compare_<slug>.ipynb` (in this project).

**Output / what to look at:** open the notebook `notebooks/04_loc_compare_<slug>.ipynb`:
- §1 — map (E–N) + two depth sections with **95% joint covariance ellipses** for each locator
  (oriented, drawn from the full covariance), KMA as bare markers.
- §2 — per-event location differences (m): HINV–SVI, HINV–KMA, SVI–KMA.
- §3 — uncertainty table (95% horizontal semi-major + depth, RMS/GAP/NUM).

The Phase-B summary notebook (`05_kma_catalog_summary.ipynb`) additionally shows **95%
location-uncertainty histograms** (§6) — horizontal semi-major and depth half-width — for
HYPOINVERSE vs HypoSVI, from the harvested covariance (`covariance_summary.csv`, now incl. `cov_zz`).

**Uncertainty conventions (so the two locators are comparable):**
- HYPOINVERSE `.sum` **ERH/ERZ are 1-sigma** (~68% per coordinate). The notebook uses the full
  **`.prt` covariance** and draws the **95% joint** ellipse (axes = `sqrt(chi2.ppf(0.95,2)) =
  2.448 x 1-sigma`); depth bars use `1.96 x sigma_z`. (Parser: `kma_absolute_location/hyp_prt.py`,
  built on the Ulsan-fault `05_error_ellipses` study.)
- HypoSVI's uncertainty is the SVGD **posterior** covariance, stored by HypoSVI as `Covariance`
  (3×3, projected km — the matrix its ERH/ERZ derive from). The backend exports all 6 terms to
  `<Region>.svicov.csv` so the notebook draws an oriented posterior ellipse at the same 95% joint
  scale. (Do **not** use `SVGD_points` for covariance — HypoSVI re-projects those to lon/lat
  degrees after locating, mixing units.)

Reference result (Gwangyang, 6 events, kim1983): HINV↔SVI agree ~150 m horizontal / ~650 m depth;
both within ~700 m–1.4 km of KMA; HYPOINVERSE 95% horizontal ≈ 0.45 km (formal) vs HypoSVI ≈ 2.3 km
(posterior). GPU confirmed (`[hyposvi] device: cuda:0`).

## Phase B — full catalogue (2010–2024)

```
./locate_catalog.sh /home/msseo/works/07.SeismoStats/catalog/kma_entire_catalog_260316.csv \
    --start 2010-01-01 --end 2024-12-31 --velmodel kim1983
```
- The KMA catalogue `time` is **KST**; the loader converts to UTC (`origin = KST − 9 h`) and keys
  events by their UTC `event_id` (`YYYYmmddHHMMSS`).
- **Missing depth → 10 km** trial depth. Some catalogue events have no published depth (genuinely
  very shallow, or a depth KMA judged too unreliable to report); those are seeded at 10 km. It is
  only a STARTING depth — HYPOINVERSE and HypoSVI both re-determine depth — but a wrong seed can
  still bias under-constrained events, so the count of defaulted events is logged at load time.
- Each event is located independently: STP-download its stations within `--radius-km` (default 100),
  gather → PhaseNet+ pick → HYPOINVERSE, then HypoSVI on the same picks (the EikoNet loads **once**
  and is reused across all events). Per-event trees live under
  `<output-root>/ev/<event_id>` (inputs) and `<output-root>/runs/<event_id>` (outputs); the STP
  station roster is fetched **once** and shared.
- **No station gate.** Every event the solvers can attempt is located (HYPOINVERSE needs ≥4
  arrivals; HypoSVI needs ≥2 obs). Quality is recorded, not enforced.

**Output:** `<output-root>/results.csv` (default `runs/kma_batch/results.csv`), one row per event:
`event_id, status, kma_{lat,lon,dep,mag}, hinv_{lat,lon,dep,erh,erz,rms,gap,num,qual},
svi_{...}, dH/dZ_hinv_kma_km, dH/dZ_hinv_svi_km`. `status ∈ {located, hinv_only, svi_only,
no_location, error}`.

**A-posteriori quality filtering** (do this on `results.csv`, not up front). Example: keep
well-located events with small formal error, good RMS, and reasonable azimuthal gap:
```python
import pandas as pd
df = pd.read_csv("results.csv")
good = df[(df.status=="located") & (df.hinv_num>=6) & (df.hinv_gap<=180)
          & (df.hinv_rms<=0.5) & (df.hinv_erh<=2.0)]
```

**Throughput & resume.** STP download dominates wall-clock. `results.csv` records every terminal
event, so the run is resumable and can be **chunked across processes** over disjoint index ranges:
```
./locate_catalog.sh CATALOG --from-index 0     --limit 2000 &
./locate_catalog.sh CATALOG --from-index 2000  --limit 2000 &
# ... (each writes the SAME results.csv; already-done events are skipped)
```
Re-run a specific event with `--events <UTC_id>`.

## Summary notebook (after Phase B)

```
./summarize_catalog.sh
```
Builds and headlessly executes `notebooks/05_kma_catalog_summary.ipynb` — the results capstone,
comparing KMA / HYPOINVERSE / HypoSVI over the completed run. Five figures:

1. **PyGMT** 3-panel peninsula map (KMA | HYPOINVERSE | HypoSVI), epicentres coloured by depth — **all located**.
2. The same, restricted to the **well-determined** subset (`results_good.csv`).
3. **Focal-depth histograms** (matplotlib) by method.
4. **Yearly** counts of located events (matplotlib), with the KMA-catalogue total for context.
5. **PyGMT** 3-panel map with **exact-size oriented 95% error ellipses** per method.

Conventions: spatial maps use PyGMT, statistics use matplotlib (Helvetica, sentence-case).

- **KMA depth**: events whose KMA depth was originally blank (seeded at 10 km during the run) are
  **excluded** from KMA depth statistics/colouring; the count is reported. HYPOINVERSE/HypoSVI depths
  are re-determined and kept in full.
- **Error ellipses (fig 5)**: covariance is **harvested from disk** — each located event's existing
  `Ev<id>.prt` (HYPOINVERSE formal) and `Ev<id>.svicov.csv` (HypoSVI posterior) — cached once to
  `runs/kma_batch/covariance_summary.csv`. **Nothing is re-located** (no HypoSVI/STP/GPU). Ellipses are
  drawn at **exact true km scale** (no zoom/exaggeration), so well-constrained events are sub-pixel
  by design and only genuinely uncertain ones are visibly large.

## Depth-structure notebook (after Phase B)

```
./depth_structure.sh
```
Builds and executes `notebooks/06_depth_structure.ipynb` — the depth structure of the re-determined
seismicity, comparing KMA / HYPOINVERSE / HypoSVI, each for all-located and well-determined events:

- **Depth-binned event maps** (PyGMT) — a grid of 6 depth bins (`<5 … 25–30 km`) × 3 methods.
  KMA originally-blank (10-km-seeded) depths are excluded. (Result: KMA places ~no events <5 km,
  whereas HYPOINVERSE/HypoSVI recover ~1,100–1,400 shallow events.)
- **Depth cross-sections** (matplotlib) — overlapping ±0.25° swaths along every 0.5° latitude and
  longitude line (membership by the HYPOINVERSE epicentre), each method overlaid with **95% depth
  error bars**.

Depth-95 half-widths: HYPOINVERSE `1.96·erz`; HypoSVI `1.96·√(cov_zz)` harvested from the
`.svicov.csv` sidecars (cache `runs/kma_batch/svi_depth_sigma.csv`) — **not** `svi_erz`, which is a
differently-scaled KDE half-width (≈1.64σ); KMA has no uncertainty. Sparse sections (< 15 events)
are skipped and logged.

## Files

- `kma_absolute_location/locate_compare.py` / `locate_compare.sh` — Phase A driver + wrapper.
- `kma_absolute_location/build_loc_compare_nb.py` — 3-way comparison notebook builder.
- `kma_absolute_location/hyp_prt.py` — HYPOINVERSE `.prt` covariance parser + 95% ellipse helper.
- `kma_absolute_location/catalog_batch.py` / `locate_catalog.sh` — Phase B per-event batch driver + wrapper.
- `kma_absolute_location/build_summary_nb.py` / `summarize_catalog.sh` — summary-notebook builder + wrapper.
- `kma_absolute_location/build_depth_sections_nb.py` / `depth_structure.sh` — depth-structure builder + wrapper.
- `$POCKETQUAKE_DIR/external/korea-cluster-relocation/pipeline/core/hyposvi_backend.py` —
  `make_locator` / `locate_batch` (load EikoNet once, per-event SVGD box) + posterior-covariance
  export. (Lives upstream in korea-cluster-relocation; committed there, not in this project.)
